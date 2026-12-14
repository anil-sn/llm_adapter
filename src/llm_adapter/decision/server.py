#!/usr/bin/env python3
"""
Decision-model replica server (System One API).

Loads a Transformers decision model (``AutoModel(trust_remote_code=True)`` exposing
``system_one_batch``) on one GPU and serves the same wire protocol as the Karpo
replicas: ``POST /v1/systemone`` and ``GET /healthz``. Concurrent requests are
micro-batched into a single forward pass. Launched per GPU by ``llm_manager``
(``inference_backend: decision``).

Request:  {"state": str|json|null, "questions": {name: {...}},
           "media": [{"type": "audio", "audio_b64": "<float32 PCM>", "sampling_rate": 16000},
                     {"type": "image", "image_b64": "<png/jpg bytes>"}]}
Response: {"answers": {...}, "usage": {...}}
"""

import asyncio
import base64
import binascii
import io
import logging
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import torch
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from llm_adapter.utils.config_loader import ConfigError, load_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s")
logger = logging.getLogger("llm-decision")

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
config = load_config(project_root=PROJECT_ROOT, validate=True)

MODEL_ID = config["model"]["id"]
SERVED_MODEL = config["model"].get("served_model_name", MODEL_ID)
MAX_LEN = int(config.get("inference", {}).get("max_model_len", 131072))
SETTINGS: dict[str, Any] = config.get("decision_server", {})
MAX_BATCH = int(SETTINGS.get("max_batch_size", 64))
BATCH_WAIT_S = float(SETTINGS.get("batch_wait_ms", 2)) / 1000.0
MAX_QUEUE = int(SETTINGS.get("max_queue", 1024))
MAX_MEDIA_BYTES = int(SETTINGS.get("max_media_mb", 25)) * 1024 * 1024
MAX_MEDIA_ITEMS = int(SETTINGS.get("max_media_items", 8))
PORT = int(os.environ.get("DECISION_PORT", config.get("replicas", {}).get("base_port", 18450)))
_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
DTYPE_NAME = str(SETTINGS.get("dtype", "bfloat16")).lower()
if DTYPE_NAME not in _DTYPES:
    raise ConfigError(f"Unsupported decision_server.dtype={DTYPE_NAME!r}")
if not torch.cuda.is_available():
    raise ConfigError("decision backend requires a CUDA device; none found.")

# The model thread is CPU-bound Python (kernel launches); give the event loop the GIL promptly so
# requests keep queueing while a batch runs.
sys.setswitchinterval(float(SETTINGS.get("gil_switch_ms", 0.5)) / 1000.0)

app = FastAPI(title="llm-adapter decision replica")
model = None
queue: "asyncio.Queue | None" = None
executor = ThreadPoolExecutor(max_workers=1)  # one GPU stream; serialize forward passes
STATS = {"batches": 0, "requests": 0, "gpu_ms": 0.0}


class BadRequest(ValueError):
    pass


def _decode_media(items: Any) -> list[dict]:
    if items is None:
        return []
    if not isinstance(items, list) or len(items) > MAX_MEDIA_ITEMS:
        raise BadRequest(f"media must be a list of at most {MAX_MEDIA_ITEMS} items")
    out = []
    for item in items:
        if not isinstance(item, dict):
            raise BadRequest("media items must be objects")
        kind = item.get("type")
        try:
            if kind == "audio":
                import numpy as np

                raw = base64.b64decode(item.get("audio_b64", ""), validate=True)
                rate = int(item.get("sampling_rate", 16000))
                if not raw or len(raw) > MAX_MEDIA_BYTES or len(raw) % 4 or rate <= 0:
                    raise BadRequest("invalid audio payload")
                out.append({"type": "audio", "audio": np.frombuffer(raw, dtype=np.float32), "sampling_rate": rate})
            elif kind == "image":
                from PIL import Image

                raw = base64.b64decode(item.get("image_b64", ""), validate=True)
                if not raw or len(raw) > MAX_MEDIA_BYTES:
                    raise BadRequest("invalid image payload")
                out.append(Image.open(io.BytesIO(raw)).convert("RGB"))
            else:
                raise BadRequest(f"unsupported media type: {kind!r}")
        except (binascii.Error, ValueError, OSError) as e:
            if isinstance(e, BadRequest):
                raise
            raise BadRequest(f"invalid {kind} media: {e}") from e
    return out


def _run_batch(requests: list[tuple]) -> list[Any]:
    """Run one batched pass; on failure retry per item so one bad request can't fail the batch."""
    try:
        with torch.inference_mode():
            return model.system_one_batch(requests)
    except Exception as e:
        logger.warning(f"batch of {len(requests)} failed ({e}); retrying individually")
        results: list[Any] = []
        for r in requests:
            try:
                with torch.inference_mode():
                    results.append(model.system_one_batch([r])[0])
            except Exception as item_err:
                results.append(item_err)
        return results


async def _batcher() -> None:
    loop = asyncio.get_running_loop()
    while True:
        batch = [await queue.get()]
        deadline = loop.time() + BATCH_WAIT_S
        while len(batch) < MAX_BATCH:
            try:
                batch.append(queue.get_nowait())
                continue
            except asyncio.QueueEmpty:
                pass
            remaining = deadline - loop.time()
            if remaining <= 0:
                break
            try:
                batch.append(await asyncio.wait_for(queue.get(), remaining))
            except asyncio.TimeoutError:
                break
        t = loop.time()
        results = await loop.run_in_executor(executor, _run_batch, [b[0] for b in batch])
        STATS["batches"] += 1
        STATS["requests"] += len(batch)
        STATS["gpu_ms"] += (loop.time() - t) * 1000
        for (_, fut), res in zip(batch, results):
            if fut.done():
                continue
            fut.set_exception(res) if isinstance(res, Exception) else fut.set_result(res)


@app.get("/healthz")
async def healthz():
    if model is None:
        return JSONResponse({"ok": False, "error": "model loading"}, status_code=503)
    return {"ok": True, "model": SERVED_MODEL, "max_length": MAX_LEN, "queue": queue.qsize(), **STATS}


@app.post("/v1/systemone")
async def systemone(request: Request):
    if model is None:
        return JSONResponse({"error": {"message": "model loading"}}, status_code=503)
    try:
        body = await request.json()
    except ValueError:
        return JSONResponse({"error": {"message": "invalid JSON body"}}, status_code=400)
    questions = body.get("questions") if isinstance(body, dict) else None
    if not isinstance(questions, dict) or not questions:
        return JSONResponse({"error": {"message": "questions must be a non-empty object"}}, status_code=400)
    try:
        media = _decode_media(body.get("media"))
    except BadRequest as e:
        return JSONResponse({"error": {"message": str(e)}}, status_code=400)
    if queue.qsize() >= MAX_QUEUE:
        return JSONResponse({"error": {"message": "replica overloaded"}}, status_code=429)
    fut = asyncio.get_running_loop().create_future()
    await queue.put(((body.get("state"), questions, media), fut))
    try:
        return await fut
    except Exception as e:
        logger.error(f"system_one failed: {e}", exc_info=True)
        return JSONResponse({"error": {"message": f"decision failed: {e}"}}, status_code=500)


@app.on_event("startup")
async def load_model():
    global model, queue
    from transformers import AutoModel

    logger.info(f"Loading '{MODEL_ID}' on cuda:0 ({DTYPE_NAME})...")
    loaded = AutoModel.from_pretrained(MODEL_ID, trust_remote_code=True, dtype=_DTYPES[DTYPE_NAME]).to("cuda:0").eval()
    queue = asyncio.Queue()
    if SETTINGS.get("compile", True):
        loaded.compile()  # fused kernels: ~+30% decisions/s measured on L40S
    warm = [("warmup", {"q": {"type": "noul", "instructions": "Is this a test?"}}, [])]
    with torch.inference_mode():
        for size in (1, 8, MAX_BATCH, 1):  # compile/warm the batch shapes we serve
            for _ in range(2):
                loaded.system_one_batch(warm * size)
    model = loaded
    asyncio.get_running_loop().create_task(_batcher())
    logger.info(f"Decision model ready; serving '{SERVED_MODEL}' (max_batch={MAX_BATCH}, wait={BATCH_WAIT_S*1000:.1f}ms)")


if __name__ == "__main__":
    logger.info(f"Decision replica ACTIVE on 127.0.0.1:{PORT}")
    # keep-alive > gateway pool reuse window: a replica closing an idle pooled connection races the next request
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning", timeout_keep_alive=120)
