# From 142-Second Cold Start to 20 Seconds: How I Optimized a RAG System into a Production-Grade AI Agent

## Project Background

Over the past few months, I built a complete RAG (Retrieval-Augmented Generation) knowledge base Q&A system.

The system includes:

- Hybrid Retrieval (BM25 + Vector Search + RRF fusion ranking)
- Query Rewriting
- Multi-turn Memory
- Cross-encoder Reranker
- Streaming Output (SSE)
- Evaluation Loop

Tech stack: FastAPI · ChromaDB · BM25 · Sentence Transformers · OpenAI · Docker

The system worked well enough as a demo, but real-world usage exposed a number of critical issues:

- Cold start exceeding 2 minutes
- Conversational queries still triggering the full retrieval pipeline
- BM25 consistently returning zero results
- The reranker dominating latency
- Users waiting a long time before seeing any response

This document describes the systematic optimization process that followed.

---

## Phase 1: Fix Correctness First

Before optimizing performance, the system needs to produce correct results.

### Problem: BM25 Recall = 0

During testing, an unusual pattern emerged. The Query Rewriter was translating Chinese user queries into English to "improve clarity," but the BM25 index was built on Chinese tokens. The result:

- BM25 recall = 0
- Hybrid Retrieval degraded to vector-only search
- Cross-lingual reranker scores collapsed (top_score = 0.005)
- The 0.3 score threshold filtered out every document
- The system fell back to answering with no context at all

**Fix**: Added a constraint to the Query Analyzer prompt — rewritten queries must stay in the same language as the original. No translation.

```
Before: BM25 recall = 0,    reranker top_score = 0.005
After:  BM25 recall = 10~15, reranker top_score = 0.84
```

### Problem: Score Threshold Too High

The initial threshold of `score_threshold = 0.3` was reasonable for cross-lingual scoring, but once the language bug was fixed and scores returned to normal (0.8+), the threshold was still silently filtering relevant documents:

```
Recall success → Rerank filter → Empty context → Fallback to LLM with no context
```

**Fix**: Lowered threshold from `0.3` to `0.15` — still filters noise (scores 0.03–0.05) while preserving genuinely relevant content.

---

## Phase 2: Eliminate Unnecessary Retrieval

### Problem

The original system used a single pipeline for every query:

```
Any query → Recall → Rerank → LLM
```

Even simple conversational inputs like "Hello" or "Who are you?" triggered the full RAG pipeline — adding ~15 seconds of latency for questions that need no document lookup at all.

### Solution: Intent Classification

Added a QueryAnalyzer that classifies intent before retrieval:

```
User Query
    ↓
Intent Analyzer (LLM)
    ↓
Chat ──────────→ Direct LLM response
Knowledge ─────→ Recall + Rerank + LLM
```

**Result**:

```
Conversational latency: 15s → 3s  (−80%)
```

This single change had the highest ROI of any optimization in the project.

---

## Phase 3: Reduce LLM Call Count

### Problem

The pre-processing stage made two sequential LLM calls:

```
Intent Classifier  (LLM call #1)
    ↓
Query Rewriter     (LLM call #2)
    ↓
Retrieval
```

Two round-trips before retrieval even begins, adding 3+ seconds of preprocessing latency.

### Solution: Merge into One Prompt

Combined intent classification and query rewriting into a single LLM call returning structured JSON:

```json
{
  "intent": "rag",
  "rewritten": "What is the definition, source, and use of domestic capital?"
}
```

```
2 sequential LLM calls → 1 LLM call
```

**Benefit**: Reduced token consumption, API cost, and preprocessing latency in one change.

---

## Phase 4: Exploit Async Concurrency

### Problem

Independent I/O tasks were executing serially:

```
Load session history
    ↓
Load user memories
    ↓
LLM intent analysis
```

Each step waited for the previous one to complete, even though they share no dependencies.

### Solution: asyncio.gather

Ran all three tasks in parallel:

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

Wall time is now `max(slowest_task)` instead of `sum(all_tasks)`.

---

## Phase 5: Improve Perceived Latency

### Problem

Users had to wait for the complete response to generate before seeing anything — a blank screen for the entire generation time.

### Solution: SSE Streaming

Implemented Server-Sent Events so the first token is pushed to the frontend as soon as it is generated:

```
LLM First Token → Push to frontend → Continue streaming
```

**Result**: Total latency barely changes, but the experience goes from "staring at a blank screen for 13 seconds" to "first character appears within 1 second."

---

## Phase 6: Find the Real Bottleneck

### Build Observability First

Added per-stage timing instrumentation to every request:

```
[Stream] preprocess=1680ms  retrieve=4001ms  ttft=7013ms  total=12629ms
         recall=565ms  rrf=0.2ms  rerank=3437ms  expand=0.1ms
```

### Finding: Reranker Dominates Latency

```
Recall  565ms   ████░░░░░░░░░░░░░░░░
Rerank  5400ms  ████████████████████████████████████████
LLM     3900ms  ██████████████████████████
```

The reranker accounted for nearly 40% of total latency — not because the model was slow, but because it was scoring too many candidates.

### Solution: Reduce Candidate Count

```python
recall_k = top_k * 3   # 15 per path → up to 25 candidates after RRF
# ↓
recall_k = top_k * 2   # 10 per path → ~16 candidates after RRF
```

**Result**:

```
Candidates:  25 → 16
Rerank time: 5.4s → 3.4s  (−2 seconds)
TTFT:        9.6s → 7.0s
```

---

## Phase 7: Fix the Monitoring System

### Problem

During a test run, the metric showed `preprocess = 142 seconds` — clearly wrong.

### Root Cause

The timer start point was placed before `get_components()`:

```python
_start = time.perf_counter()   # ← timer starts here
get_components()               # ← synchronously loads the reranker (~2.5 min on first run)
# by the time we reach asyncio.gather, 142 seconds have passed
```

Model loading time was being silently attributed to "preprocessing."

### Fix

Moved `_start` to after `get_components()` — measuring only actual request handling time:

```python
get_components()
_start = time.perf_counter()   # ← correct start point
```

**Lesson**: Accurate observability is the prerequisite for every performance optimization. Incorrect metrics don't just fail to help — they actively mislead.

---

## Phase 8: Eliminate Cold Start

### Problem

The first request after deployment took 142 seconds. The BAAI/bge-reranker-base model was downloaded and loaded synchronously during the first request, blocking the entire asyncio event loop.

### Solution

**1. Startup warmup**: Call `get_components()` inside FastAPI's `lifespan` context so all models are loaded before the server accepts traffic.

**2. asyncio.to_thread**: Run the blocking model load in a thread pool to prevent Uvicorn from freezing during startup:

```python
await asyncio.to_thread(get_components)
```

**3. Bake models into the Docker image**: Download models at build time so there is nothing to download at runtime:

```dockerfile
RUN python -c "from sentence_transformers import CrossEncoder; \
    CrossEncoder('BAAI/bge-reranker-base'); print('Reranker ready')"
```

**Result**:

```
Cold start: 142s → 20s  (−85%)
```

---

## Final Results

| Metric | Before | After |
|---|---|---|
| Cold start | 142s | **20s** |
| Conversational latency | ~15s | **~3s** |
| BM25 recall count | 0 | **10~15** |
| Reranker top_score | 0.005 | **0.84** |
| Rerank candidates | 25 | **16** |
| Rerank latency | 5.4s | **3.4s** |
| TTFT | 9.6s | **7.0s** |
| End-to-end latency | 13.5s | **12.6s** |

---

## Lessons Learned

The most valuable outcome of this project was not any individual optimization technique, but the methodology that emerged from applying them systematically:

1. **Correctness before performance**: BM25 recall of zero and thresholds that silently emptied context — no latency number matters if the system is giving wrong answers.

2. **Observability before optimization**: Without accurate per-stage timing, you cannot know where time is being spent. Incorrect instrumentation is worse than none — it points you in the wrong direction.

3. **Find the real bottleneck**: The reranker accounted for 40% of latency. Intuition ("the LLM is slow") was wrong. Data told the truth.

4. **Data-driven iteration**: Every optimization has a before/after number. No guessing.

5. **Optimize perceived experience first**: Streaming barely changed total latency, but transformed how the system *felt* to use.

---

Systems are rarely slow because the model is slow. They are slow because of hidden overhead in architecture, call chains, and engineering implementation. For an AI Engineer, the real skill is not knowing how to call an LLM API — it is knowing how to turn a demo into a system with production value.
