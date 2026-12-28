# DocMind · Production RAG Knowledge Base

> Hybrid Retrieval · Intent Routing · Long-term Memory · Streaming · Evaluation

A full-stack Retrieval-Augmented Generation system built from scratch and optimized for production. Reduces cold-start from 142 s to 20 s; RAG TTFT from 9.6 s to 7.0 s.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│  User Query                                                     │
└────────────────────────┬────────────────────────────────────────┘
                         │
         ┌───────────────▼────────────────────────────────┐
         │  Phase 1: Pre-processing                        │
         │                                                 │
         │  Redis: session history (needed for rewriting)  │
         │        ↓                                        │
         │  asyncio.gather ─┬─ Redis: user summary         │
         │                  ├─ ChromaDB: user memories     │
         │                  └─ QueryAnalyzer (LLM)         │
         │                       intent + rewritten query  │
         └────────────┬──────────────┬───────────────────┘
                      │              │
               intent=chat     intent=rag
                      │              │
              ┌───────▼───┐  ┌───────▼───────────────────────────┐
              │ Direct LLM│  │  Phase 2: Hybrid Retrieval        │
              │  ~3s      │  │                                   │
              └───────────┘  │  asyncio.gather ─┬─ ChromaDB      │
                             │  (child chunks)  └─ BM25          │
                             │        ↓                          │
                             │  RRF Fusion (0.6v + 0.4b, k=60)  │
                             │        ↓                          │
                             │  Cross-Encoder Rerank             │
                             │  (BAAI/bge-reranker-base)         │
                             │        ↓                          │
                             │  Score Filter (≥ 0.15)            │
                             │        ↓                          │
                             │  Parent Chunk Expansion           │
                             └───────────────┬───────────────────┘
                                             │
                             ┌───────────────▼──────────────────┐
                             │  Phase 3: Context Assembly        │
                             │  user_summary + memories + docs   │
                             └───────────────┬──────────────────┘
                                             │
                             ┌───────────────▼──────────────────┐
                             │  Phase 4: SSE Stream Generation   │
                             │  meta → token × N → done          │
                             │  (timing breakdown in done event) │
                             └───────────────┬──────────────────┘
                                             │
                             ┌───────────────▼──────────────────┐
                             │  Phase 5: Async Post-processing   │
                             │  save to Redis (7-day TTL)        │
                             │  every 3 turns  → extract facts   │
                             │  every 15 turns → compress summary│
                             └──────────────────────────────────┘
```

---

## Features

| Module | Implementation | Detail |
|---|---|---|
| **Hybrid Retrieval** | ChromaDB + BM25 + RRF | Parallel vector + sparse recall fused via Reciprocal Rank Fusion |
| **Parent-Child Chunking** | Child 150 chars / Parent 512 chars | Small chunks for precise embedding; large chunks fed to LLM |
| **Cross-Encoder Reranker** | BAAI/bge-reranker-base | Re-scores RRF candidates on child chunks; sigmoid-activated 0–1 scores |
| **Intent Routing** | QueryAnalyzer (single LLM call) | JSON output `{intent, rewritten}` — chat queries skip retrieval entirely |
| **Query Rewriting** | Merged into QueryAnalyzer | Resolves coreference, expands keywords, maintains original language |
| **Long-term Memory** | ChromaDB `memories` collection | Per-user semantic memory; fact extraction + history compression |
| **Session Management** | Redis + in-memory fallback | 7-day TTL, 20-turn window, graceful degradation if Redis unavailable |
| **Streaming Output** | FastAPI SSE + AsyncGenerator | `meta` → `token` × N → `done` (with per-stage timing breakdown) |
| **Evaluation Loop** | LLM-as-Judge | Faithfulness / Answer Relevance / Context Precision / Overall Score |
| **Per-stage Timing** | perf_counter instrumentation | recall / rerank / preprocess / TTFT / total visible in UI and logs |

---

## Project Structure

```
.
├── app/
│   ├── main.py                      # FastAPI entry + startup warmup
│   ├── config.py                    # Pydantic settings (env-driven)
│   ├── api/
│   │   ├── chat.py                  # /chat and /chat/stream endpoints
│   │   ├── upload.py                # Document ingestion
│   │   ├── eval.py                  # Answer quality evaluation
│   │   └── users.py                 # User memory management
│   ├── core/
│   │   ├── query_analyzer.py        # Intent classification + query rewriting (1 LLM call)
│   │   ├── retriever.py             # HybridRetriever: parallel recall → RRF → rerank → expand
│   │   ├── rrf.py                   # Reciprocal Rank Fusion algorithm
│   │   ├── vector_store.py          # ChromaDB wrapper (singleton)
│   │   ├── bm25_store.py            # BM25 + jieba sparse index
│   │   ├── reranker.py              # CrossEncoder reranker (singleton)
│   │   ├── parent_store.py          # Parent chunk KV store (JSON-backed)
│   │   ├── embedder.py              # SentenceTransformer wrapper (singleton)
│   │   ├── generator.py             # RAG context assembly + streaming generation
│   │   ├── memory_store.py          # Long-term user memory (ChromaDB, singleton)
│   │   ├── memory_manager.py        # Async fact extraction + history compression
│   │   ├── redis_session_manager.py # Redis session store with in-memory fallback
│   │   ├── document_processor.py    # PDF parsing + parent-child chunking
│   │   ├── llm_client.py            # OpenAI-compatible LLM client
│   │   └── evaluator.py             # LLM-as-Judge evaluator
│   └── models/
│       └── schemas.py               # Pydantic request/response schemas
├── frontend/
│   └── index.html                   # Single-file ChatGPT-style UI
├── docs/
│   ├── rag-optimization-zh.md       # Optimization case study (Chinese)
│   └── rag-optimization-en.md       # Optimization case study (English)
├── tests/
├── scripts/
├── Dockerfile                       # Models baked in at build time
├── docker-compose.yml               # app + redis services
└── requirements.txt
```

---

## Quick Start

### Prerequisites

- Docker & Docker Compose
- OpenAI API key (or any OpenAI-compatible endpoint)

### 1. Clone & Configure

```bash
git clone <repo-url>
cd rag-project
cp .env.example .env
```

Edit `.env`:

```env
OPENAI_API_KEY=sk-xxxxxxxx
OPENAI_BASE_URL=https://api.openai.com/v1   # or your proxy
LLM_MODEL=gpt-4o-mini
```

### 2. Build & Run

```bash
docker compose up -d --build
```

> First build downloads embedding + reranker models (~600 MB). Subsequent starts take ~20 s.

### 3. Access

| Service | URL |
|---|---|
| Frontend UI | http://localhost:8000 |
| API Docs (Swagger) | http://localhost:8000/docs |
| Health Check | http://localhost:8000/api/health |

### 4. Upload a Document & Chat

1. Open http://localhost:8000
2. Drag and drop a PDF into the upload zone
3. Start asking questions in the chat box

---

## API Reference

### Streaming Chat (primary endpoint)

```bash
curl -N -X POST http://localhost:8000/api/chat/stream \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the main risk of investing in USD bonds?",
    "session_id": "session-001",
    "user_id": "user-001",
    "top_k": 5,
    "enable_rewrite": true
  }'
```

SSE event stream:

```
data: {"event":"meta","sources":[...],"rewritten_query":"..."}

data: {"event":"token","text":"The main"}
data: {"event":"token","text":" risk..."}

data: {"event":"done","timing":{"preprocess_ms":1680,"recall_ms":565,"rerank_ms":3437,"ttft_ms":7013,"total_ms":12629}}
```

### Non-streaming Chat

```bash
curl -X POST http://localhost:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"query": "Summarize the document", "session_id": "session-001"}'
```

### Document Upload

```bash
curl -X POST http://localhost:8000/api/documents/upload \
  -F "file=@report.pdf"
```

### Session Management

```bash
# Retrieve history
curl http://localhost:8000/api/chat/history/session-001

# Clear session
curl -X DELETE http://localhost:8000/api/chat/history/session-001
```

### User Memory

```bash
# View extracted memories
curl http://localhost:8000/api/users/user-001/memory

# Delete all memories for a user
curl -X DELETE http://localhost:8000/api/users/user-001/memory
```

### Evaluation

```bash
curl -X POST http://localhost:8000/api/eval \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is the credit risk?",
    "answer": "Credit risk refers to...",
    "contexts": ["...retrieved chunks..."]
  }'
```

Response: `{"faithfulness": 0.9, "answer_relevancy": 1.0, "context_precision": 0.8, "overall_score": 0.9}`

---

## Retrieval Pipeline

### Parent-Child Chunking

```
PDF
 ↓
Parent Chunks (512 chars, overlap 64)   ← stored in ParentStore (JSON)
 ↓
Child Chunks  (150 chars, overlap 30)   ← indexed in ChromaDB + BM25
```

Child chunks produce precise embeddings; parent chunks give the LLM richer context.

### RRF Fusion

```
RRF(d) = Σᵢ  wᵢ / (k + rankᵢ(d))

vector_weight = 0.6,  bm25_weight = 0.4,  k = 60
recall_k = top_k × 2  (10 per path → ~16 candidates after dedup)
```

### Full Retrieval Flow

```
Query
 ├─ asyncio.gather ─┬─ VectorStore.query(child, top=10)
 │                  └─ BM25Store.query(child, top=10)
 ↓
RRF Fusion (~16 candidates)
 ↓
CrossEncoder Rerank → top_k results
 ↓
Score Filter (≥ 0.15)
 ↓
Parent Expansion (child_id → parent content)
 ↓
Context assembled for LLM
```

---

## Memory System

```
Every 3 conversation turns:
  LLM extracts 1–3 facts → stored in ChromaDB `memories` collection

Every 15 turns:
  LLM compresses recent history → summary stored in Redis + ChromaDB

At query time:
  Top-3 semantically similar memories injected into system prompt
```

All memory is isolated by `user_id`. Memories persist indefinitely in the ChromaDB volume; session history expires after 7 days in Redis.

---

## Performance

Results measured on the same query ("境内资金指的是什么") before and after optimization:

| Metric | Before | After |
|---|---|---|
| Cold start | 142 s | **20 s** |
| Conversational query latency | ~15 s | **~3 s** |
| BM25 recall (Chinese query) | 0 | **10–15** |
| Reranker top_score | 0.005 | **0.84** |
| Rerank candidates | 25 | **16** |
| Rerank latency | 5.4 s | **3.4 s** |
| RAG TTFT | 9.6 s | **7.0 s** |
| RAG total latency | 13.5 s | **12.6 s** |

See [`docs/rag-optimization-en.md`](docs/rag-optimization-en.md) for the full optimization case study.

---

## Configuration

Key settings in `.env` (all have defaults):

```env
# LLM
OPENAI_API_KEY=
OPENAI_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini

# Retrieval
TOP_K=5
RRF_K=60
VECTOR_WEIGHT=0.6
BM25_WEIGHT=0.4
ENABLE_RERANKER=true
RERANKER_MODEL=BAAI/bge-reranker-base

# Chunking
CHUNK_SIZE=512
CHUNK_OVERLAP=64
CHILD_CHUNK_SIZE=150
CHILD_CHUNK_OVERLAP=30
ENABLE_PARENT_CHILD=true

# Memory & Session
REDIS_URL=redis://redis:6379
SESSION_TTL=604800          # 7 days
MEMORY_FACT_EXTRACT_EVERY=3
MEMORY_COMPRESS_AFTER=15
ENABLE_USER_MEMORY=true
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | FastAPI · Uvicorn · asyncio |
| Vector Store | ChromaDB (persistent) |
| Sparse Retrieval | rank-bm25 · jieba |
| Embedding | paraphrase-multilingual-MiniLM-L12-v2 |
| Reranker | BAAI/bge-reranker-base (CrossEncoder) |
| Session & Cache | Redis 7 (AOF persistence) + in-memory fallback |
| PDF Parsing | PyMuPDF |
| LLM | OpenAI API (gpt-4o / gpt-4o-mini) |
| Frontend | Vanilla JS · SSE · ChatGPT-style UI |
| Containerization | Docker · Docker Compose |
