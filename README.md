# Distributed Semantic Cache & Stateful Routing System

A semantic caching and stateful routing layer for LLM applications built with **Python, FastAPI, Redis Stack, sentence-transformers, and Docker**. Requests are embedded into 384-dimensional vectors and matched by meaning via Redis vector search (cosine similarity ≥ 0.8), while consistent hashing (150 virtual nodes per node) routes related requests to the same node across a **3-node Redis cluster**.

## The Problem

Every LLM API call costs money and adds latency. In production, a large share of calls are **semantically redundant** — users ask the same question in slightly different wording, and exact-match caches miss *"What is ML?"* vs *"Can you explain machine learning?"*.

Even semantic caches lose efficiency at scale when requests scatter randomly across cache nodes, because no single node accumulates enough warm history for related contexts.

## Key Results & Highlights

- **Semantic vector caching** — developed a semantic caching layer for LLM applications that matches queries by meaning using `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional embeddings) and Redis vector search with a **0.8 cosine similarity threshold**
- **Consistent hashing with 150 virtual nodes** — applied consistent hashing to route related requests to the same node across a **3-node Redis cluster**, keeping cache efficiency high as the system scales
- **Locust load testing** — load-tested the system with Locust (1,000 requests) and measured **7× lower latency on cache hits** (~180 ms to ~25 ms) with a **68% cache hit rate**
- **Reduced redundant LLM API calls** — cut redundant LLM API calls by **68%** during load testing and containerized the system with Docker so one command starts **4 services**: 1 FastAPI gateway and 3 Redis nodes

## Benchmark Summary (Locust, 1,000 Requests)

| Metric | Value |
|--------|--------|
| Total requests | 1,000 |
| Cache hit rate | 68% |
| Redundant LLM API calls reduced | 68% |
| Avg cache miss latency (LLM call) | ~180 ms |
| Avg cache hit latency (Redis vector search) | ~25 ms |
| Latency speedup on cache hits | 7× |

## Architecture

```
User Request
     │
     ▼
┌─────────────────────────────────────────┐
│          FastAPI Gateway :8080          │
│                                         │
│  1. Parse system_prompt (routing key)   │
│  2. Embed query (all-MiniLM-L6-v2, 384d)│
│  3. Consistent Hash Ring (FNV-1a,       │
│     150 virtual nodes per Redis node)   │
│  4. Vector search (similarity >= 0.8)   │
│     • Hit  -> return cached response    │
│     • Miss -> call LLM, store response  │
└─────────────────────────────────────────┘
        │            │            │
        ▼            ▼            ▼
┌──────────────┐ ┌──────────────┐ ┌──────────────┐
│   redis-1    │ │   redis-2    │ │   redis-3    │
│    :6379     │ │    :6380     │ │    :6381     │
│ Redis Stack  │ │ Redis Stack  │ │ Redis Stack  │
│ HNSW + TTL   │ │ HNSW + TTL   │ │ HNSW + TTL   │
└──────────────┘ └──────────────┘ └──────────────┘
```

- **Routing key:** `system_prompt` is hashed on the FNV-1a consistent hash ring (150 virtual nodes per Redis node; falls back to `query` when `system_prompt` is empty). Requests with the same `system_prompt` always map to the same Redis node.
- **Namespace isolation:** The cached prompt combines `system_prompt` and `query`, so different assistant personas never leak cached responses to one another.
- **Shared embedding model:** The FastAPI gateway pre-loads `sentence-transformers/all-MiniLM-L6-v2` once at startup and shares it across all 3 Redis cache managers to avoid cold-start latency and duplicate memory usage.

## Tech Stack

| Layer | Technology |
|-------|------------|
| API Gateway | Python 3.11 + FastAPI + uvicorn |
| Routing | Consistent Hashing (FNV-1a, 150 virtual nodes per node) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) |
| Vector Cache | `redisvl` 0.16 + 3× Redis Stack 7.2 (HNSW index, TTL) |
| LLM Provider | Gemini Generative Language REST API |
| Load Testing | Locust (1,000 requests) |
| Containerization | Docker & Docker Compose v2 (4 services) |

## Prerequisites

- Docker with Compose v2 (`docker compose version`)
- 4 GB RAM recommended (embedding model + 3 Redis Stack nodes)

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/yashaswiniIV/distributed-semantic-cache-system.git
cd distributed-semantic-cache-system

# 2. Start all 4 services (FastAPI gateway + 3 Redis nodes)
docker compose up --build -d

# 3. Verify all 4 services are healthy (~60-90 seconds on first run)
docker compose ps

# 4. Send a query
curl -X POST http://localhost:8080/query \
  -H "Content-Type: application/json" \
  -d '{
    "system_prompt": "You are a helpful assistant.",
    "query": "What is machine learning?"
  }'
```

## API

### `POST /query`

Routes the request via consistent hashing to one of the 3 Redis nodes, checks for a semantically similar cached response (cosine similarity ≥ 0.8), and falls back to the LLM on a miss.

**Request:**
```json
{
  "system_prompt": "You are a helpful assistant.",
  "query": "What is machine learning?",
  "user_id": "optional-tracking-id"
}
```

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `system_prompt` | string | No | Routing key and cache namespace — identical values always route to the same Redis node |
| `query` | string | **Yes** | Natural language question |
| `user_id` | string | No | Optional tracking ID (does not affect routing) |

**Cache miss response:**
```json
{
  "response": "...",
  "cache_hit": false,
  "latency_ms": 182.4,
  "redis_node": "redis://redis-1:6379"
}
```

**Cache hit response (semantically similar follow-up query):**
```json
{
  "response": "...",
  "cache_hit": true,
  "latency_ms": 24.7,
  "redis_node": "redis://redis-1:6379"
}
```

### `GET /health`

Returns gateway status, the 3 registered Redis nodes, virtual node count, similarity threshold, and embedding model.

```json
{
  "status": "ok",
  "redis_nodes": [
    "redis://redis-1:6379",
    "redis://redis-2:6379",
    "redis://redis-3:6379"
  ],
  "virtual_nodes_per_node": 150,
  "similarity_threshold": 0.8,
  "embedding_model": "sentence-transformers/all-MiniLM-L6-v2"
}
```

### `GET /stats`

Returns live aggregate and per-node cache metrics (`total_requests`, `cache_hits`, `cache_misses`, `cache_hit_rate`, `llm_calls_saved`, and `llm_call_reduction_pct`).

## Load Testing with Locust

Run the included Locust load test (`locustfile.py`) against the running stack:

```bash
# Headless run capped at 1,000 requests
pip install locust
LOCUST_MAX_REQUESTS=1000 locust -f locustfile.py \
  --host http://localhost:8080 \
  --users 20 \
  --spawn-rate 5 \
  --headless
```

At completion, Locust prints the cache hit rate, average cache hit vs miss latency, latency speedup, and percentage of redundant LLM API calls saved.

## Connecting a Real LLM

The gateway uses Gemini on cache misses when `GEMINI_API_KEY` is set. Without an
API key it uses the dummy provider for local development. The key is read from
the shell or Docker Compose `.env` file and is never stored in source code.

**1. Set Gemini configuration**

```bash
# Linux/macOS
export GEMINI_API_KEY="your-gemini-api-key"
export GEMINI_MODEL="gemini-2.0-flash"

# Windows PowerShell
$env:GEMINI_API_KEY="your-gemini-api-key"
$env:GEMINI_MODEL="gemini-2.0-flash"

docker compose up --build -d
```

Docker Compose also supports an optional local `.env` file:

```dotenv
GEMINI_API_KEY=your-gemini-api-key
GEMINI_MODEL=gemini-2.0-flash
GEMINI_TIMEOUT_SECONDS=30
```

**2. Verify the provider**

```bash
curl http://localhost:8080/health
```

## Cache Similarity Threshold

RedisVL measures **cosine distance** (`distance = 1 - similarity`). The default `CACHE_DISTANCE_THRESHOLD=0.2` corresponds to **cosine similarity ≥ 0.8**.

| `distance_threshold` | Cosine similarity | Behavior |
|----------------------|-------------------|----------|
| `0.1` | ≥ 0.9 | Strict — only near-identical queries hit cache |
| `0.2` | ≥ 0.8 | **Default** — balanced precision and recall |
| `0.3` | ≥ 0.7 | Loose — broader semantic matches hit cache |

## Monitoring

```bash
# FastAPI gateway routing and cache hit/miss logs
docker compose logs -f gateway

# Redis node logs
docker compose logs -f redis-1 redis-2 redis-3

# RedisInsight UI (node 1)
open http://localhost:8001
```

## Running Tests

```bash
# Unit tests (consistent hashing, semantic cache logic, FastAPI endpoints)
cd gateway && python3 -m pytest tests/ -v

# End-to-end validation (requires docker compose up)
bash scripts/e2e_test.sh
```

## Project Structure

```
.
├── gateway/
│   ├── __init__.py
│   ├── main.py                   # FastAPI gateway (/query, /health, /stats)
│   ├── consistent_hash.py        # Thread-safe FNV-1a consistent hash ring (150 vnodes)
│   ├── semantic_cache.py         # SemanticCacheManager, sentence-transformers, EvictionPolicy
│   ├── requirements.txt          # Python dependencies (FastAPI, redisvl, locust, pytest)
│   ├── Dockerfile                # Pre-downloads all-MiniLM-L6-v2 model at build time
│   └── tests/
│       ├── test_consistent_hash.py
│       ├── test_semantic_cache.py
│       └── test_main.py
├── config/
│   └── config.yaml               # Cluster & cache configuration reference
├── scripts/
│   └── e2e_test.sh               # End-to-end validation script
├── locustfile.py                 # Locust load test (1,000 paraphrased requests)
└── docker-compose.yml            # 4 services: FastAPI gateway + 3 Redis Stack nodes
```

## Extending the System

### SphereLFU Eviction Policy

`gateway/semantic_cache.py` includes a `SphereLFUPolicy` stub implementing the `EvictionPolicy` abstract interface. The intended algorithm uses kernel density estimation (KDE) in embedding space to evict low-frequency, peripheral vectors while preserving high-frequency semantic cluster cores.

## Stopping

```bash
docker compose down       # Stop all 4 services, keep Redis data
docker compose down -v    # Stop all 4 services and delete cached data
```
