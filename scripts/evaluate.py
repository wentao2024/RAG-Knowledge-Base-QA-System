#!/usr/bin/env python3
"""
RAG 离线评估脚本

从 golden dataset 批量评估，输出质量报告 + README 可用 Markdown 表格。

用法:
  python scripts/evaluate.py
  python scripts/evaluate.py --dataset scripts/golden_dataset.json --base-url http://localhost:8000
"""
import argparse
import asyncio
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

try:
    import httpx
except ImportError:
    sys.exit("缺少依赖: pip install httpx")

METRICS = [
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "overall_score",
]


def parse_args():
    p = argparse.ArgumentParser(description="RAG 离线评估")
    p.add_argument(
        "--dataset",
        default="scripts/golden_dataset.json",
        help="Golden dataset 路径（默认 scripts/golden_dataset.json）",
    )
    p.add_argument(
        "--base-url",
        default="http://localhost:8000",
        help="API 地址（默认 http://localhost:8000）",
    )
    p.add_argument("--top-k", type=int, default=5, help="检索 top-k（默认 5）")
    p.add_argument(
        "--output",
        default=None,
        help="CSV 输出路径（默认 scripts/eval_results_<时间戳>.csv）",
    )
    return p.parse_args()


async def _chat(client: httpx.AsyncClient, base_url: str, question: str, top_k: int) -> dict:
    resp = await client.post(
        f"{base_url}/api/chat",
        json={
            "query": question,
            "session_id": f"eval_{abs(hash(question)) % 99999}",
            "enable_rewrite": True,
            "top_k": top_k,
        },
    )
    resp.raise_for_status()
    return resp.json()


async def _evaluate(
    client: httpx.AsyncClient,
    base_url: str,
    question: str,
    answer: str,
    contexts: list,
    ground_truth: str = None,
) -> dict:
    payload = {"query": question, "answer": answer, "contexts": contexts}
    if ground_truth:
        payload["ground_truth"] = ground_truth
    resp = await client.post(f"{base_url}/api/eval", json=payload)
    resp.raise_for_status()
    return resp.json()


async def run(dataset_path: str, base_url: str, top_k: int, output_path: str):
    # ── 加载数据集 ──────────────────────────────────────────────────────────────
    path = Path(dataset_path)
    if not path.exists():
        sys.exit(
            f"找不到文件: {dataset_path}\n"
            "请先运行: python scripts/generate_golden_dataset.py"
        )
    with open(path, encoding="utf-8") as f:
        dataset = json.load(f)

    print(f"Golden Dataset: {len(dataset)} 条 | API: {base_url} | top_k: {top_k}")
    print("-" * 65)

    results = []
    async with httpx.AsyncClient(timeout=120) as client:

        # 服务健康检查
        try:
            hc = await client.get(f"{base_url}/api/health")
            hc.raise_for_status()
        except Exception as e:
            sys.exit(
                f"服务不可达: {e}\n"
                "请先启动: uvicorn app.main:app --reload --port 8000"
            )

        for i, item in enumerate(dataset):
            question = item["question"]
            ground_truth = item.get("ground_truth")
            print(f"[{i+1:2d}/{len(dataset)}] {question[:58]}...")

            try:
                chat_data = await _chat(client, base_url, question, top_k)
                answer = chat_data["answer"]
                contexts = [s["content"] for s in chat_data.get("sources", [])]
                latency_ms = chat_data.get("latency_ms", 0)

                scores = await _evaluate(
                    client, base_url, question, answer, contexts, ground_truth
                )

                row = {
                    "question": question,
                    "answer": answer[:150].replace("\n", " "),
                    "latency_ms": round(latency_ms, 1),
                    **{m: scores.get(m) for m in METRICS},
                }
                results.append(row)
                print(
                    f"         overall={row['overall_score']:.3f}  "
                    f"faith={row['faithfulness']:.3f}  "
                    f"latency={latency_ms:.0f}ms"
                )

            except Exception as e:
                print(f"         ERROR: {e}")
                results.append({"question": question, "error": str(e)})

    # ── 汇总 ────────────────────────────────────────────────────────────────────
    valid = [r for r in results if "error" not in r]
    if not valid:
        print("\n没有有效结果，请检查服务日志。")
        return

    print("\n" + "=" * 65)
    print("评估结果汇总")
    print("=" * 65)
    avg = {}
    for m in METRICS:
        vals = [r[m] for r in valid if r.get(m) is not None]
        if vals:
            avg[m] = sum(vals) / len(vals)
            print(f"  {m:<26} {avg[m]:.4f}  (n={len(vals)})")
    avg_latency = sum(r.get("latency_ms", 0) for r in valid) / len(valid)
    print(f"  {'avg_latency_ms':<26} {avg_latency:.1f} ms")
    print(f"  {'evaluated':<26} {len(valid)}/{len(dataset)}")

    # ── README Markdown ─────────────────────────────────────────────────────────
    print("\n\n📋  复制以下内容到 README：\n")
    print("| 评估指标 | 得分 |")
    print("|----------|------|")
    label_map = {
        "faithfulness": "Faithfulness（忠实度）",
        "answer_relevancy": "Answer Relevancy（答案相关性）",
        "context_precision": "Context Precision（上下文精确率）",
        "context_recall": "Context Recall（上下文召回率）",
        "overall_score": "Overall Score（综合分）",
    }
    for m, label in label_map.items():
        if m in avg:
            print(f"| {label} | **{avg[m]:.4f}** |")
    print(f"| Avg Latency | **{avg_latency:.0f} ms** |")
    print(f"| Dataset Size | {len(valid)} 条 |")

    # ── 保存 CSV ────────────────────────────────────────────────────────────────
    if not output_path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = f"scripts/eval_results_{ts}.csv"

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["question", "answer", "latency_ms"] + METRICS + ["error"]
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    print(f"\n详细结果已保存: {output_path}")


if __name__ == "__main__":
    args = parse_args()
    asyncio.run(run(args.dataset, args.base_url, args.top_k, args.output))
