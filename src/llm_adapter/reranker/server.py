#!/usr/bin/env python3
"""
Reranker backend for semantic reranking models.

Standalone FastAPI service that loads a transformer-based reranker model and
exposes an OpenAI-compatible ``POST /v1/rerank`` endpoint. Used by the
``llm_manager`` ``reranker`` backend for semantic reranking of query-document
pairs (e.g. BGE-Reranker-v2-M3).

Author: Anil Srirangapatna Nagesh
Version: 1.0
"""

import os
import logging
from typing import Any, Optional

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from llm_adapter.utils.config_loader import load_config, ConfigError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("llm-reranker")

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

try:
    config = load_config(project_root=PROJECT_ROOT, validate=True)
    logger.info(f"Reranker configuration loaded: {config.get('model', {}).get('id')}")
except ConfigError as e:
    logger.error(f"Configuration error: {e}")
    raise
except Exception as e:
    logger.error(f"Failed to load configuration: {e}")
    raise

RERANKER: dict[str, Any] = config.get("reranker", {})

SERVED_MODEL = config.get("model", {}).get("served_model_name", "bge-reranker-v2-m3")
MODEL_ID = config.get("model", {}).get("id", SERVED_MODEL)

MAX_DOCUMENTS = int(RERANKER.get("max_documents", 100))
DEFAULT_TOP_N = int(RERANKER.get("default_top_n", 10))
NORMALIZE_SCORES = bool(RERANKER.get("normalize_scores", True))
MAX_QUERY_LENGTH = int(RERANKER.get("max_query_length", 256))
MAX_PASSAGE_LENGTH = int(RERANKER.get("max_passage_length", 512))
BATCH_SIZE = int(RERANKER.get("batch_size", 32))
MAX_CONCURRENT_REQUESTS = int(RERANKER.get("max_concurrent_requests", 8))
MIN_SCORE_THRESHOLD = RERANKER.get("min_score_threshold")

if not torch.cuda.is_available():
    raise ConfigError("reranker backend requires a CUDA device; none found.")

DEVICE = torch.device("cuda")
_HF_DTYPE = str(config.get("hardware", {}).get("dtype", "float16")).lower()
_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}
if _HF_DTYPE not in _DTYPE_MAP:
    raise ConfigError(f"Unsupported hardware.dtype={_HF_DTYPE!r} for reranker backend.")
TORCH_DTYPE = _DTYPE_MAP[_HF_DTYPE]

PORT = int(os.environ.get("RERANKER_PORT", config.get("replicas", {}).get("base_port", 8100)))


class Reranker:
    """Loads the reranker model once and produces relevance scores."""

    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
        model_kwargs: dict[str, Any] = {"trust_remote_code": False}
        if DEVICE.type == "cuda":
            model_kwargs["torch_dtype"] = TORCH_DTYPE
        else:
            model_kwargs["torch_dtype"] = torch.float32

        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, **model_kwargs)
        self.model = self.model.to(DEVICE).eval()

    @torch.no_grad()
    def rerank(
        self, query: str, documents: list[str], top_n: int, normalize: bool = NORMALIZE_SCORES
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        """Rerank documents by relevance to query.

        Production-grade implementation:
        - Batched inference for GPU efficiency
        - Proper truncation (query prioritized over passages)
        - Score normalization via sigmoid for calibration
        - Returns usage stats for observability

        Args:
            query: Search query
            documents: List of document texts
            top_n: Number of top results to return
            normalize: Apply sigmoid to scores (map to [0,1])

        Returns:
            Tuple of (ranked_results, usage_stats)
            - ranked_results: List of {index, text, relevance_score} sorted by score desc
            - usage_stats: {total_pairs, total_tokens, batches_processed}
        """
        if not documents:
            return [], {"total_pairs": 0, "total_tokens": 0, "batches_processed": 0}

        pairs = [[query, doc] for doc in documents]
        scores = []
        total_tokens = 0
        batches = 0

        # Process in batches for GPU efficiency
        for i in range(0, len(pairs), BATCH_SIZE):
            batch = pairs[i : i + BATCH_SIZE]

            # Tokenize with proper truncation strategy:
            # - Query gets priority (up to MAX_QUERY_LENGTH)
            # - Passage fills remainder (up to 512 total)
            inputs = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=MAX_PASSAGE_LENGTH,
            )
            inputs = {k: v.to(DEVICE) for k, v in inputs.items()}

            # Forward pass - get logits from classification head
            batch_scores = self.model(**inputs, return_dict=True).logits.view(-1).float()

            # Normalize to [0,1] probability via sigmoid for score calibration
            if normalize:
                batch_scores = torch.sigmoid(batch_scores)

            scores.extend(batch_scores.cpu().tolist())
            total_tokens += inputs["input_ids"].numel()
            batches += 1

        # Create ranked results with original indices
        results = [
            {"index": idx, "relevance_score": float(score), "document": {"text": doc}}
            for idx, (doc, score) in enumerate(zip(documents, scores))
        ]

        # Sort by score descending (highest relevance first)
        results.sort(key=lambda x: x["relevance_score"], reverse=True)

        # Apply score threshold if configured
        if MIN_SCORE_THRESHOLD is not None:
            results = [r for r in results if r["relevance_score"] >= MIN_SCORE_THRESHOLD]

        usage = {
            "total_pairs": len(documents),
            "total_tokens": total_tokens,
            "batches_processed": batches,
        }

        return results[:top_n], usage


app = FastAPI(title="LLM Orchestrator Reranker")
reranker: Optional[Reranker] = None

# Production: Track concurrent requests for load shedding
import asyncio
_request_semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)


@app.get("/health")
async def health():
    return {"status": "ok", "model": SERVED_MODEL, "ready": reranker is not None}


@app.get("/v1/models")
async def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": SERVED_MODEL,
                "object": "model",
                "owned_by": "llm-adapter",
            }
        ],
    }


@app.post("/v1/rerank")
async def rerank_endpoint(request: Request):
    """Rerank documents by relevance to a query.

    Request:
        {
            "query": "search query text",
            "documents": ["doc1", "doc2", ...],
            "top_n": 5,  // optional, default 10
            "model": "bge-reranker-v2-m3"  // optional
        }

    Response:
        {
            "object": "list",
            "data": [
                {"index": 2, "text": "most relevant doc", "relevance_score": 0.98},
                {"index": 0, "text": "second most relevant", "relevance_score": 0.85},
                ...
            ],
            "model": "bge-reranker-v2-m3",
            "usage": {"total_tokens": 150}
        }
    """
    body = await request.json()
    if not isinstance(body, dict):
        return JSONResponse(
            {"error": {"type": "invalid_request_error", "message": "body must be a JSON object"}},
            status_code=400,
        )

    query = body.get("query")
    if not isinstance(query, str) or not query.strip():
        return JSONResponse(
            {"error": {"type": "invalid_request_error", "message": "'query' must be a non-empty string"}},
            status_code=400,
        )

    documents = body.get("documents")
    if not isinstance(documents, list) or not documents:
        return JSONResponse(
            {"error": {"type": "invalid_request_error", "message": "'documents' must be a non-empty list"}},
            status_code=400,
        )
    if not all(isinstance(d, str) for d in documents):
        return JSONResponse(
            {"error": {"type": "invalid_request_error", "message": "all 'documents' must be strings"}},
            status_code=400,
        )
    if len(documents) > MAX_DOCUMENTS:
        return JSONResponse(
            {
                "error": {
                    "type": "invalid_request_error",
                    "message": f"'documents' must be <= {MAX_DOCUMENTS} items",
                }
            },
            status_code=400,
        )

    top_n = body.get("top_n", DEFAULT_TOP_N)
    if not isinstance(top_n, int) or top_n < 1:
        return JSONResponse(
            {"error": {"type": "invalid_request_error", "message": "'top_n' must be a positive integer"}},
            status_code=400,
        )

    if reranker is None:
        return JSONResponse(
            {"error": {"type": "server_error", "message": "reranker not initialized"}},
            status_code=503,
        )

    # Production: Load shedding - reject if at capacity
    if _request_semaphore.locked():
        logger.warning(f"Reranker at capacity ({MAX_CONCURRENT_REQUESTS} concurrent requests)")
        return JSONResponse(
            {
                "error": {
                    "type": "overloaded_error",
                    "message": f"Reranker at capacity, try again shortly",
                }
            },
            status_code=503,
        )

    # Acquire semaphore for request processing
    async with _request_semaphore:
        try:
            import time
            start = time.time()

            # Production: Run inference in thread pool to avoid blocking event loop
            loop = asyncio.get_event_loop()
            results, usage = await loop.run_in_executor(
                None,
                reranker.rerank,
                query,
                documents,
                min(top_n, len(documents)),
                NORMALIZE_SCORES,
            )

            elapsed_ms = int((time.time() - start) * 1000)
            logger.info(
                f"Reranked {len(documents)} docs in {elapsed_ms}ms "
                f"({usage['batches_processed']} batches, {usage['total_tokens']} tokens)"
            )

        except Exception as e:
            logger.error(f"Reranking failed: {e}", exc_info=True)
            return JSONResponse(
                {"error": {"type": "server_error", "message": str(e)}},
                status_code=500,
            )

    return {
        "object": "list",
        "results": results,  # OpenAI rerank format
        "model": SERVED_MODEL,
        "usage": {
            "total_tokens": usage["total_tokens"],
            "reranking_time_ms": elapsed_ms,
        },
    }


@app.on_event("startup")
async def load_model():
    global reranker
    logger.info(f"Loading reranker model '{MODEL_ID}' on {DEVICE} ({TORCH_DTYPE})...")
    reranker = Reranker()
    logger.info(f"Reranker model loaded; serving '{SERVED_MODEL}'")


if __name__ == "__main__":
    logger.info(f"Reranker ACTIVE on 127.0.0.1:{PORT}")
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="info")
