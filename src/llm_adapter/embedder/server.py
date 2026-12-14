#!/usr/bin/env python3
"""
Embedder backend for text embedding models.

Standalone FastAPI service that loads a transformer-based embedding model and
exposes an OpenAI-compatible ``POST /v1/embeddings`` endpoint. Used by the
``llm_manager`` ``embedder`` backend instead of vLLM, since some embedding
models (e.g. Nvidia Nemotron-3-Embed) are plain encoder transformers that do
not need the vLLM serving stack.

Behavior is entirely configuration-driven via the ``embedding:`` section of the
selected model config (see config-nemotron-embed-8b.yaml). The request supplies
only the raw text and its role (``input_type``). The backend applies exactly one
prefix for that role and then performs pooling and normalization. There is no
implicit default role: when ``require_input_type`` is true, a missing or
``input_type`` value is rejected with HTTP 400.

Author: Anil Srirangapatna Nagesh
Version: 2.0
"""

import os
import logging
from typing import Any, Optional

import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from transformers import AutoModel, AutoTokenizer

from llm_adapter.utils.config_loader import load_config, ConfigError

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("llm-embedder")

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

try:
    config = load_config(project_root=PROJECT_ROOT, validate=True)
    logger.info(f"Embedder configuration loaded: {config.get('model', {}).get('id')}")
except ConfigError as e:
    logger.error(f"Configuration error: {e}")
    raise
except Exception as e:
    logger.error(f"Failed to load configuration: {e}")
    raise

# --------------------------------------------------------------------------- #
# Configuration (all behavior is driven by this section; unknown/unsupported
# values fail loudly rather than being silently ignored).
# --------------------------------------------------------------------------- #
EMBEDDING: dict[str, Any] = config.get("embedding", {})

SERVED_MODEL = config.get("model", {}).get("served_model_name", "nemotron-3-embed-8b")
MODEL_ID = config.get("model", {}).get("id", SERVED_MODEL)

# Prefixes keyed by role. ``input_type`` selects which prefix is applied, so the
# set of accepted roles is defined entirely by this mapping.
QUERY_PREFIX: str = EMBEDDING.get("query_prefix", "query: ")
PASSAGE_PREFIX: str = EMBEDDING.get("passage_prefix", "passage: ")
PREFIXES: dict[str, str] = {"query": QUERY_PREFIX, "passage": PASSAGE_PREFIX}

# When true (default), callers must supply a valid ``input_type``.
REQUIRE_INPUT_TYPE: bool = EMBEDDING.get("require_input_type", True)

POOLING: str = EMBEDDING.get("pooling", "masked_mean")
if POOLING != "masked_mean":
    raise ConfigError(
        f"Unsupported embedding.pooling={POOLING!r}. Only 'masked_mean' is supported."
    )

NORMALIZE: bool = EMBEDDING.get("normalize", True)

# Output dimensionality applied by truncating to the first N values.
DIMENSIONS: Optional[int] = EMBEDDING.get("dimensions", None)
if DIMENSIONS is not None and DIMENSIONS <= 0:
    raise ConfigError(f"embedding.dimensions must be positive when set, got {DIMENSIONS}.")

# Operational limits.
MAX_INPUTS: int = int(EMBEDDING.get("max_inputs", 256))
MAX_SEQUENCE_LENGTH: int = int(
    EMBEDDING.get("max_sequence_length", config.get("inference", {}).get("max_model_len", 32768))
)
BATCH_SIZE: int = int(EMBEDDING.get("batch_size", config.get("inference", {}).get("max_num_seqs", 16)))
if BATCH_SIZE <= 0:
    raise ConfigError(f"embedding.batch_size must be positive, got {BATCH_SIZE}.")
if MAX_INPUTS <= 0:
    raise ConfigError(f"embedding.max_inputs must be positive, got {MAX_INPUTS}.")
if MAX_SEQUENCE_LENGTH <= 0:
    raise ConfigError(
        f"embedding.max_sequence_length must be positive, got {MAX_SEQUENCE_LENGTH}."
    )

# Device / dtype from hardware settings. Honor them or fail: embedding models
# are single-device encoders, so tensor-parallel sizes > 1 are rejected rather
# than silently ignored.
TP_SIZE = int(config.get("hardware", {}).get("tensor_parallel_size", 1))
if TP_SIZE > 1:
    raise ConfigError(
        "embedding backend is single-device; hardware.tensor_parallel_size must be 1, "
        f"got {TP_SIZE}."
    )

if not torch.cuda.is_available():
    raise ConfigError("embedding backend requires a CUDA device; none found.")

DEVICE = torch.device("cuda")
_HF_DTYPE = str(config.get("hardware", {}).get("dtype", "bfloat16")).lower()
_DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}
if _HF_DTYPE not in _DTYPE_MAP:
    raise ConfigError(f"Unsupported hardware.dtype={_HF_DTYPE!r} for embedding backend.")
TORCH_DTYPE = _DTYPE_MAP[_HF_DTYPE]

# GPU chosen by llm_manager at launch time via CUDA_VISIBLE_DEVICES.
PORT = int(os.environ.get("EMBEDDER_PORT", config.get("replicas", {}).get("base_port", 8000)))


def _resolve_prefix(input_type: str) -> str:
    # Raises ValueError on unknown roles so the caller can return 400.
    return PREFIXES[input_type]


def _truncate(vec: torch.Tensor) -> torch.Tensor:
    if DIMENSIONS is not None:
        return vec[:DIMENSIONS]
    return vec


class Embedder:
    """Loads the transformer encoder once and produces pooled embeddings."""

    def __init__(self):
        # Log GPU assignment for debugging
        cuda_visible = os.environ.get("CUDA_VISIBLE_DEVICES", "not set")
        logger.info(f"CUDA_VISIBLE_DEVICES={cuda_visible}")
        logger.info(f"torch.cuda.device_count()={torch.cuda.device_count()}")
        logger.info(f"Loading model onto device: {DEVICE}")
        if DEVICE.type == "cuda":
            logger.info(f"Actual GPU name: {torch.cuda.get_device_name(DEVICE)}")

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
        model_kwargs: dict[str, Any] = {"trust_remote_code": False}
        if DEVICE.type == "cuda":
            model_kwargs["torch_dtype"] = TORCH_DTYPE
        else:
            model_kwargs["torch_dtype"] = torch.float32

        self.model = AutoModel.from_pretrained(MODEL_ID, **model_kwargs)
        self.model = self.model.to(DEVICE).eval()
        logger.info(f"Model loaded successfully on {DEVICE}")

    @torch.no_grad()
    def embed(self, texts: list[str], input_type: str, batch_size: int = BATCH_SIZE) -> list[list[float]]:
        prefix = _resolve_prefix(input_type)
        prefixed = [f"{prefix}{t}" for t in texts]
        vecs: list[list[float]] = []
        for batch in self._chunks(prefixed, batch_size):
            vecs.extend(self._embed_batch(batch))
        return vecs

    def _chunks(self, items: list[str], batch_size: int):
        for start in range(0, len(items), batch_size):
            yield items[start : start + batch_size]

    def _embed_batch(self, batch: list[str]) -> list[float]:
        if not batch:
            return []
        enc = self.tokenizer(
            batch,
            truncation=True,
            padding=True,
            max_length=MAX_SEQUENCE_LENGTH,
            return_tensors="pt",
        )
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        outputs = self.model(**enc)
        last_hidden = outputs.last_hidden_state  # (B, T, H)
        attn = enc["attention_mask"].unsqueeze(-1)  # (B, T, 1)
        sum_hidden = (last_hidden * attn).sum(dim=1)  # masked mean-pool
        token_counts = attn.sum(dim=1).clamp(min=1.0)
        pooled = sum_hidden / token_counts  # (B, H)

        vecs = _truncate(pooled)
        if NORMALIZE:
            vecs = F.normalize(vecs, dim=-1)
        return [v.tolist() for v in vecs.cpu()]


app = FastAPI(title="LLM Orchestrator Embedder")
emb: Optional[Embedder] = None


@app.get("/health")
async def health():
    return {"status": "ok", "model": SERVED_MODEL, "ready": emb is not None}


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


@app.post("/v1/embeddings")
async def embeddings(request: Request):
    body = await request.json()
    if not isinstance(body, dict):
        return JSONResponse(
            {"error": {"type": "invalid_request_error", "message": "body must be a JSON object"}},
            status_code=400,
        )

    inputs = body.get("input")
    if inputs is None:
        return JSONResponse(
            {"error": {"type": "invalid_request_error", "message": "missing 'input'"}},
            status_code=400,
        )
    # Accept a single string or a list; normalize to a list. A bare string
    # produces exactly one embedding in the response.
    if isinstance(inputs, str):
        inputs = [inputs]
    elif not isinstance(inputs, list):
        return JSONResponse(
            {"error": {"type": "invalid_request_error", "message": "'input' must be a string or list"}},
            status_code=400,
        )
    if not inputs or len(inputs) > MAX_INPUTS:
        return JSONResponse(
            {"error": {"type": "invalid_request_error",
                       "message": f"'input' must be non-empty and <= {MAX_INPUTS} items"}},
            status_code=400,
        )
    if not all(isinstance(x, str) for x in inputs):
        return JSONResponse(
            {"error": {"type": "invalid_request_error", "message": "'input' items must be strings"}},
            status_code=400,
        )

    input_type = body.get("input_type")
    # input_type is caller-driven and required when configured.
    if REQUIRE_INPUT_TYPE and not isinstance(input_type, str):
        return JSONResponse(
            {"error": {"type": "invalid_request_error",
                       "message": "'input_type' is required and must be a valid role"},
             "valid_input_types": sorted(PREFIXES.keys())},
            status_code=400,
        )
    if input_type is not None and input_type not in PREFIXES:
        return JSONResponse(
            {"error": {"type": "invalid_request_error",
                       "message": f"unsupported 'input_type': {input_type!r}"},
             "valid_input_types": sorted(PREFIXES.keys())},
            status_code=400,
        )
    if input_type is None:
        input_type = "passage"  # used only when require_input_type is false

    if emb is None:
        return JSONResponse(
            {"error": {"type": "server_error", "message": "embedder not initialized"}},
            status_code=503,
        )

    try:
        vectors = emb.embed(list(inputs), input_type)
    except Exception as e:
        logger.error(f"Embedding failed: {e}")
        return JSONResponse(
            {"error": {"type": "server_error", "message": str(e)}},
            status_code=500,
        )

    data = []
    for i, vec in enumerate(vectors):
        data.append({"object": "embedding", "index": i, "embedding": vec})

    token_count = sum(1 for t in inputs if t.strip())
    return {
        "object": "list",
        "data": data,
        "model": SERVED_MODEL,
        "usage": {"prompt_tokens": token_count, "total_tokens": token_count},
    }


@app.on_event("startup")
async def load_model():
    global emb
    logger.info(f"Loading embedder model '{MODEL_ID}' on {DEVICE} ({TORCH_DTYPE})...")
    emb = Embedder()
    logger.info(f"Embedder model loaded; serving '{SERVED_MODEL}'")


if __name__ == "__main__":
    logger.info(f"Embedder ACTIVE on 127.0.0.1:{PORT}")
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="info")
