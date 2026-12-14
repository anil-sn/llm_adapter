# Embedding + Reranking Fleet Setup

Production-ready two-stage retrieval system with semantic search (embeddings) and precision ranking (reranker).

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│ Gateway (Port 8888)                                     │
│ - Unified /v1/models endpoint                           │
│ - Load balancing + failover                             │
│ - Round-robin across replicas                           │
└─────────────────────────────────────────────────────────┘
           │
           ├─────────────────────────────────────────┐
           │                                         │
    ┌──────▼──────┐                          ┌──────▼──────┐
    │  EMBEDDINGS │                          │  RERANKING  │
    └─────────────┘                          └─────────────┘
           │                                         │
    ┌──────┴──────────────────────┐         ┌───────┴──────┐
    │ Nemotron-3-Embed-8B         │         │ BGE-Reranker │
    │ 4 replicas (GPUs 0,1,2,3)   │         │ 1 replica    │
    │ Ports: 8000-8003            │         │ GPU: 1       │
    │ Load balanced               │         │ Port: 8100   │
    │                             │         │              │
    │ GPU 0: 16GB (replica 0)     │         │ GPU 1: 2GB   │
    │ GPU 1: 16GB (replica 1) ────┼─────────┤ (shared GPU) │
    │ GPU 2: 16GB (replica 2)     │         │              │
    │ GPU 3: 16GB (replica 3)     │         │              │
    └─────────────────────────────┘         └──────────────┘
```

## GPU Memory Layout (GPU 1 Shared)

```
GPU 1 (48GB Total):
├── Nemotron-Embed replica 1: ~16GB (90% util)
├── BGE-Reranker v2-M3:      ~2GB  (30% util)
└── Available headroom:       ~30GB
```

Both services run simultaneously on GPU 1 without interference.

## Quick Start

### 1. Start Embedding Service (4 GPUs)

```bash
LLM_CONFIG=config/config-nemotron-embed-8b.yaml uv run python scripts/setup/llm_manager.py start
```

Launches:
- 4 Nemotron-Embed replicas (ports 8000-8003)
- Gateway with load balancing (port 8888)

### 2. Start Reranker Service (GPU 1)

```bash
LLM_CONFIG=config/config-bge-reranker-v2-m3.yaml uv run python scripts/setup/llm_manager.py start
```

Launches:
- 1 BGE-Reranker replica (port 8100)
- Gateway discovers it automatically

### 3. Verify Unified Model Registry

```bash
curl http://localhost:8888/v1/models | jq .
```

Expected output:
```json
{
  "object": "list",
  "data": [
    {
      "id": "nemotron-3-embed-8b",
      "object": "model",
      "owned_by": "llm-adapter"
    },
    {
      "id": "bge-reranker-v2-m3",
      "object": "model",
      "owned_by": "llm-adapter"
    }
  ]
}
```

## API Usage

### Embedding API

```bash
curl -X POST http://localhost:8888/v1/embeddings \
  -H "Authorization: Bearer YOUR-API-KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "input": ["machine learning", "deep learning"],
    "input_type": "query",
    "model": "nemotron-3-embed-8b"
  }'
```

Response:
```json
{
  "object": "list",
  "data": [
    {"object": "embedding", "index": 0, "embedding": [0.123, -0.456, ...]},
    {"object": "embedding", "index": 1, "embedding": [0.789, -0.234, ...]}
  ],
  "model": "nemotron-3-embed-8b",
  "usage": {"prompt_tokens": 6, "total_tokens": 6}
}
```

### Reranking API

```bash
curl -X POST http://localhost:8888/v1/rerank \
  -H "Authorization: Bearer YOUR-API-KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What is machine learning?",
    "documents": [
      "AI is the future",
      "Machine learning is a subset of AI that uses algorithms to learn patterns",
      "The weather is nice today"
    ],
    "top_n": 2,
    "model": "bge-reranker-v2-m3"
  }'
```

Response:
```json
{
  "object": "list",
  "results": [
    {
      "index": 1,
      "relevance_score": 0.98,
      "document": {
        "text": "Machine learning is a subset of AI..."
      }
    },
    {
      "index": 0,
      "relevance_score": 0.65,
      "document": {
        "text": "AI is the future"
      }
    }
  ],
  "model": "bge-reranker-v2-m3",
  "usage": {
    "total_tokens": 450,
    "reranking_time_ms": 12
  }
}
```

## Two-Stage RAG Pipeline

### Stage 1: Fast Candidate Retrieval (Embeddings)

```python
import httpx

# 1. Encode query
query_resp = httpx.post(
    "http://localhost:8888/v1/embeddings",
    headers={"Authorization": "Bearer YOUR-KEY"},
    json={"input": "What is RAG?", "input_type": "query"}
)
query_embedding = query_resp.json()["data"][0]["embedding"]

# 2. Search vector DB (e.g. with your vector store)
# candidates = vector_db.search(query_embedding, top_k=100)
candidates = get_top_100_from_vector_db(query_embedding)
```

### Stage 2: Precision Reranking

```python
# 3. Rerank top-100 candidates to get best 10
rerank_resp = httpx.post(
    "http://localhost:8888/v1/rerank",
    headers={"Authorization": "Bearer YOUR-KEY"},
    json={
        "query": "What is RAG?",
        "documents": [c["text"] for c in candidates],
        "top_n": 10
    }
)

top_10_results = rerank_resp.json()["results"]
# Now use top_10_results for final LLM context
```

## Production Features

### Embeddings (Nemotron-3-Embed-8B)
- ✅ 4-replica load balancing with round-robin
- ✅ Automatic failover on 5xx errors
- ✅ 30s replica cooldown after failures
- ✅ 4096-dim output, 32K context
- ✅ Query/passage prefix handling
- ✅ Masked mean pooling + L2 normalization

### Reranking (BGE-Reranker-v2-M3)
- ✅ FP16 precision (no quantization)
- ✅ Sigmoid score normalization [0,1]
- ✅ Batch processing (32 pairs/batch)
- ✅ Load shedding at capacity
- ✅ Async I/O for concurrency
- ✅ Detailed usage metrics

## Monitoring

### Check Service Status

```bash
# Embeddings
LLM_CONFIG=config/config-nemotron-embed-8b.yaml \
  uv run python scripts/setup/llm_manager.py status

# Reranker
LLM_CONFIG=config/config-bge-reranker-v2-m3.yaml \
  uv run python scripts/setup/llm_manager.py status
```

### Watch Logs

```bash
# Embedding replicas
tail -f logs/embedder_replica_*.log

# Reranker
tail -f logs/reranker_replica_0.log

# Gateway (unified)
tail -f logs/nemo_gateway.log
```

### GPU Memory Usage

```bash
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
```

## Performance Characteristics

| Service | Throughput | Latency (p50) | Latency (p99) | GPU Memory |
|---------|-----------|---------------|---------------|------------|
| Embedding (per replica) | ~500 req/s | 15ms | 45ms | 16GB |
| Embedding (4 replicas) | ~2000 req/s | 15ms | 50ms | 64GB total |
| Reranking | ~80 req/s | 12ms | 35ms | 2GB |

*Benchmarked with batch_size=32 for reranking, batch_size=8 for embeddings*

## Stopping Services

```bash
# Stop embeddings
LLM_CONFIG=config/config-nemotron-embed-8b.yaml \
  uv run python scripts/setup/llm_manager.py stop

# Stop reranker
LLM_CONFIG=config/config-bge-reranker-v2-m3.yaml \
  uv run python scripts/setup/llm_manager.py stop
```

## Troubleshooting

### Reranker not showing in /v1/models
- Check reranker is running: `pgrep -f reranker/server.py`
- Verify port 8100 is listening: `netstat -tulpn | grep 8100`
- Check gateway discovery: `tail logs/nemo_gateway.log | grep Discovered`

### GPU OOM on GPU 1
- Reduce `gpu_memory_utilization` in reranker config (currently 0.30)
- Reduce embedding replica 1 utilization (currently 0.90)

### Slow reranking
- Check batch size (should be 32)
- Verify FP16 dtype (not FP32)
- Monitor concurrent requests: `grep "at capacity" logs/reranker_replica_0.log`

## Configuration Files

- Embeddings: `/home/asrirang/Coding/llm_adapter/config/config-nemotron-embed-8b.yaml`
- Reranker: `/home/asrirang/Coding/llm_adapter/config/config-bge-reranker-v2-m3.yaml`
- Fleet overview: `/home/asrirang/Coding/llm_adapter/config/config-embed-rerank-fleet.yaml`
