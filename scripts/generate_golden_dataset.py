#!/usr/bin/env python3
"""
Golden Dataset 自动生成器

从已上传的文档中随机采样 chunk，用 LLM 生成问答对，
保存为 scripts/golden_dataset.json 供离线评估使用。

用法:
  python scripts/generate_golden_dataset.py
  python scripts/generate_golden_dataset.py --n 30 --output scripts/golden_dataset.json
"""
import argparse
import asyncio
import json
import os
import random
import re
import sys
from pathlib import Path

# 允许从项目根目录运行
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from app.core.llm_client import LLMClient
    from app.core.vector_store import VectorStore
except ImportError as e:
    sys.exit(f"导入失败: {e}\n请在项目根目录运行本脚本，并确认已安装依赖。")


GENERATE_PROMPT = """你是专业的 QA 数据集标注专家。根据以下文档片段生成一个高质量问答对。

文档内容：
{content}

要求：
1. 问题必须能从上述文档内容中找到明确答案
2. 答案要准确、完整，严格来自文档，不要编造
3. 问题要有实际意义，不能是"文档说了什么"这类元问题
4. 以 JSON 格式返回：{{"question": "...", "ground_truth": "..."}}
5. 只返回 JSON，不要其他任何内容"""


def extract_json(text: str) -> dict | None:
    """从 LLM 输出中提取 JSON 对象。"""
    match = re.search(
        r'\{[^{}]*"question"[^{}]*"ground_truth"[^{}]*\}',
        text,
        re.DOTALL,
    )
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            return None
    return None


def parse_args():
    p = argparse.ArgumentParser(description="生成 Golden Dataset")
    p.add_argument("--n", type=int, default=20, help="目标问答对数量（默认 20）")
    p.add_argument(
        "--output",
        default="scripts/golden_dataset.json",
        help="输出路径（默认 scripts/golden_dataset.json）",
    )
    p.add_argument("--min-len", type=int, default=80, help="chunk 最小字符数（默认 80）")
    p.add_argument("--seed", type=int, default=42, help="随机种子（默认 42）")
    return p.parse_args()


async def main():
    args = parse_args()
    random.seed(args.seed)

    # ── 初始化向量库 ──────────────────────────────────────────────────────────
    print("初始化向量库...")
    try:
        vs = VectorStore()
        total = vs.count()
    except Exception as e:
        sys.exit(f"向量库初始化失败: {e}\n请确认 CHROMA_PERSIST_DIR 路径正确，且已上传文档。")

    if total == 0:
        sys.exit("向量库为空，请先通过 POST /api/documents/upload 上传 PDF 文档。")

    print(f"向量库现有 {total} 个 chunk")

    # ── 采样 chunk ────────────────────────────────────────────────────────────
    all_docs = vs.collection.get(include=["documents", "metadatas"])
    texts = all_docs["documents"]
    metas = all_docs["metadatas"]

    # 过滤太短的 chunk（child chunk 较短，跳过）
    valid = [
        (t, m) for t, m in zip(texts, metas)
        if len(t) >= args.min_len and m.get("chunk_type") != "child"
    ]

    if not valid:
        # fallback：不过滤 chunk_type
        valid = [(t, m) for t, m in zip(texts, metas) if len(t) >= args.min_len]

    if not valid:
        sys.exit(f"没有长度 >= {args.min_len} 的 chunk，请降低 --min-len 或上传更多文档。")

    # 多采一倍以补偿生成失败的情况
    sample_n = min(args.n * 2, len(valid))
    sampled = random.sample(valid, sample_n)
    print(f"采样 {sample_n} 个 chunk，目标生成 {args.n} 条问答对\n")

    # ── 初始化 LLM ────────────────────────────────────────────────────────────
    try:
        llm = LLMClient()
    except ValueError as e:
        sys.exit(f"LLM 初始化失败: {e}")

    # ── 逐条生成 ──────────────────────────────────────────────────────────────
    qa_pairs = []
    for i, (content, meta) in enumerate(sampled):
        if len(qa_pairs) >= args.n:
            break

        source = meta.get("source", "unknown")
        print(f"[{i+1:2d}/{sample_n}] 来源: {source[:35]:<35} | ", end="", flush=True)

        try:
            resp = await llm.complete(
                system="你是专业的 QA 数据集标注专家，只返回 JSON 格式。",
                user=GENERATE_PROMPT.format(content=content[:900]),
                max_tokens=400,
                temperature=0.3,
            )
            qa = extract_json(resp)
            if (
                qa
                and len(qa.get("question", "")) > 5
                and len(qa.get("ground_truth", "")) > 10
            ):
                qa_pairs.append(
                    {
                        "question": qa["question"],
                        "ground_truth": qa["ground_truth"],
                    }
                )
                print(f"✓  {qa['question'][:45]}...")
            else:
                print("✗  解析失败，跳过")
        except Exception as e:
            print(f"✗  {e}")

    if not qa_pairs:
        sys.exit("未能生成任何问答对，请检查 LLM 配置（OPENAI_API_KEY 等）。")

    # ── 保存 ──────────────────────────────────────────────────────────────────
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(qa_pairs, f, ensure_ascii=False, indent=2)

    print(f"\n✓  生成完成：{len(qa_pairs)} 条问答对 → {out}")
    print(f"\n下一步，启动服务后运行评估：")
    print(f"  uvicorn app.main:app --reload --port 8000")
    print(f"  python scripts/evaluate.py --dataset {out}")


if __name__ == "__main__":
    asyncio.run(main())
