# 从 142 秒冷启动到 20 秒：我是如何把一个 RAG 系统优化成生产级 AI Agent 的

## 项目背景

过去几个月，我实现了一个完整的 RAG（Retrieval-Augmented Generation）知识库问答系统。

系统主要包含：

- Hybrid Retrieval（BM25 + Vector Search + RRF 融合排名）
- Query Rewriting（查询改写）
- Multi-turn Memory（多轮对话记忆）
- Reranker（交叉编码器精排）
- Streaming Output（流式输出）
- Evaluation Loop（评估闭环）

技术栈：FastAPI · ChromaDB · BM25 · Sentence Transformers · OpenAI · Docker

最初系统已经能够完成基本问答，但在真实使用过程中暴露出大量问题：

- 冷启动超过 2 分钟
- 闲聊问题仍然执行完整检索链路
- BM25 经常召回失败
- Reranker 成为主要性能瓶颈
- 用户需要等待很久才能看到回复

于是我开始了一轮系统性的性能优化。

---

## 第一阶段：先解决正确性问题

性能优化之前，首先要保证系统能正确工作。

### 问题：Reranker 阈值过高

初始阈值 `score_threshold = 0.3`，在跨语言 bug 修复后分数恢复正常（0.8+），但该值的设定本身也过于保守：

```
召回成功 → Rerank 过滤 → Empty Context → 退回纯 LLM 回答
```

**解决方案**：将阈值从 `0.3` 调整为 `0.15`，保留真正相关内容，过滤极低分噪声。

---

## 第二阶段：减少无意义检索

### 问题

系统最初的逻辑非常简单——任何问题都走完整检索链路：

```
任何问题 → Recall → Rerank → LLM
```

即使用户只是问"你好"或"你是谁"，也会触发完整 RAG Pipeline，闲聊问题平均耗时约 15 秒。

### 解决方案：Intent Classification

新增 QueryAnalyzer 模块，在检索前判断意图：

```
User Query
    ↓
Intent Analyzer（LLM 判断）
    ↓
Chat ──────────→ 直接 LLM 回答
Knowledge ─────→ Recall + Rerank + LLM
```

**效果**：

```
闲聊响应时间：15s → 3s（下降约 80%）
```

这是整个项目收益最高的一次优化。

---

## 第三阶段：减少 LLM 调用次数

### 问题

预处理阶段存在两次串行 LLM 调用：

```
Intent Classifier（第 1 次 LLM）
    ↓
Query Rewriter（第 2 次 LLM）
    ↓
Retrieval
```

每条请求需要等待两轮模型推理，预处理阶段延迟超过 3 秒。

### 解决方案：合并 Prompt

将意图分类和查询改写合并为一次 LLM 调用，输出结构化 JSON：

```json
{
  "intent": "rag",
  "rewritten": "境内资金的定义、来源及用途是什么？"
}
```

```
2 次串行 LLM → 1 次 LLM
```

**收益**：减少 Token 消耗、API 成本和网络往返时间。

---

## 第四阶段：利用异步并发

### 问题

多个独立 IO 任务串行执行：

```
Load History → Load Memory → LLM Analysis
```

大量时间浪费在等待 IO 返回。

### 解决方案：asyncio.gather 并行化

将独立任务同时执行：

```python
(history, memories, user_summary), analysis = await asyncio.gather(
    asyncio.gather(
        get_history(session_id),
        memory_store.retrieve(user_id, query),
        get_user_summary(user_id),
    ),
    analyzer.analyze(query),
)
```

History 加载、Memory 检索、LLM 意图分析三路并行，总耗时取最长路径而非求和。

---

## 第五阶段：优化用户感知延迟

### 问题

用户必须等待完整回答生成完毕才能看到任何内容。即使模型已经在逐字生成，界面依然空白。

### 解决方案：SSE 流式输出

引入 Server-Sent Events，LLM 生成第一个 Token 时立即推送前端：

```
LLM First Token → 立即渲染 → 持续流式更新
```

**收益**：虽然总时间变化有限，但用户感知延迟大幅改善——从"等待 13 秒空白"变为"1 秒内看到第一个字"。

---

## 第六阶段：定位真正的性能瓶颈

### 建立可观测性

在各阶段埋点计时，每条请求输出完整 Timing：

```
[Stream] preprocess=1680ms  retrieve=4001ms  ttft=7013ms  total=12629ms
         recall=565ms  rrf=0.2ms  rerank=3437ms  expand=0.1ms
```

### 发现：Reranker 是主瓶颈

```
Recall  565ms   ████░░░░░░░░░░░░░░░░
Rerank  5400ms  ████████████████████████████████████████
LLM     3900ms  ██████████████████████████
```

Reranker 占总延迟接近 40%，且候选数量直接决定耗时。

### 解决方案：减少召回候选

```python
recall_k = top_k * 3  # 每路 15 条，RRF 后最多 25 条候选
# ↓
recall_k = top_k * 2  # 每路 10 条，RRF 后约 16 条候选
```

**效果**：

```
候选数：25 → 16
Rerank：5.4s → 3.4s（减少 2 秒）
TTFT：  9.6s → 7.0s
```

---

## 第七阶段：解决冷启动问题

### 问题

首次请求需要 142 秒，原因：Reranker 模型（BAAI/bge-reranker-base）在第一条请求触发时才开始加载，加载过程同步阻塞事件循环。

### 解决方案

**1. 启动预热**：在 FastAPI `lifespan` 中主动调用 `get_components()`，服务就绪时所有模型已加载完毕。

**2. asyncio.to_thread**：将同步阻塞的模型加载放入线程池，避免 Uvicorn 事件循环挂死：

```python
await asyncio.to_thread(get_components)
```

**3. Docker 模型预烘焙**：在 Dockerfile 构建阶段提前下载模型，彻底消除运行时下载耗时：

```dockerfile
RUN python -c "from sentence_transformers import CrossEncoder; \
    CrossEncoder('BAAI/bge-reranker-base'); print('Reranker ready')"
```

**效果**：

```
冷启动：142s → 20s（提升 85%）
```

---

## 最终结果

| 指标 | 优化前 | 优化后 |
|---|---|---|
| 冷启动 | 142s | **20s** |
| 闲聊响应 | ~15s | **~3s** |
| BM25 召回数 | 0 | **10~15** |
| Reranker top_score | 0.005 | **0.84** |
| Rerank 候选数 | 25 | **16** |
| Rerank 耗时 | 5.4s | **3.4s** |
| TTFT | 9.6s | **7.0s** |
| 总延迟 | 13.5s | **12.6s** |

---

## 经验总结

这次项目最大的收获并不是某个具体的优化技巧，而是建立了一套完整的优化方法论：

1. **先保证正确性**：BM25 召回为 0、阈值过高导致上下文为空——性能数字再好，建立在错误结果上毫无意义
2. **建立可观测性**：没有准确的 Timing 埋点，就不知道瓶颈在哪；错误的埋点甚至会把人引向错误方向
3. **找到真正瓶颈**：Reranker 占总延迟 40%，是最值得优化的单点；而不是直觉上的"LLM 太慢"
4. **用数据驱动优化**：每一步优化都有 Before/After 数字，不凭感觉
5. **优先优化用户体验**：流式输出几乎不改变总时间，但用户体验的提升是本质性的

很多时候系统慢并不是因为模型慢，而是因为架构设计、调用链路和工程实现存在大量隐藏开销。

对于 AI Engineer 来说，真正的价值不仅是会调用 LLM API，而是能够把一个 Demo 打磨成一个具备生产价值的系统。
