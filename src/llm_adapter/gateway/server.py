#!/usr/bin/env python3
"""
LLM Orchestrator Gateway v7.0 - Model-Agnostic Router
- Multi-model support via layered configuration
- Protocol translation (Anthropic → OpenAI)
- Dynamic adapter routing
- Load balancing with pulse scheduling

Author: Anil Srirangapatna Nagesh
Version: 2.0
"""

import hashlib
import json
import time
import uvicorn
import httpx
import logging
import asyncio
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse, JSONResponse, Response
from pathlib import Path

from llm_adapter.adapters.factory import get_adapter
from llm_adapter.adapters.k2_horizon_adapter import K2ClaudeAdapter
from llm_adapter.scheduler.pulse_scheduler import PulseScheduler
from llm_adapter.utils.config_loader import load_config, ConfigError
from llm_adapter.utils.user_detector import get_user_detector
from llm_adapter.middleware.auth import require_user_identification
from llm_adapter.middleware.api_key_auth import get_api_key_manager, require_api_key

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(name)s | %(levelname)s | %(message)s")
logger = logging.getLogger("llm-gateway")

# Project root is 3 levels up: gateway/ -> llm_adapter/ -> src/ -> project/
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent

# Load configuration using layered config system
try:
    config = load_config(project_root=PROJECT_ROOT, validate=True)
    model_info = config.get('model', {}).get('id', 'adapter-gateway')
    logger.info(f"Configuration loaded: {model_info}")
except ConfigError as e:
    logger.error(f"Configuration error: {e}")
    logger.error("Hint: Set LLM_CONFIG environment variable")
    raise
except Exception as e:
    logger.error(f"Failed to load configuration: {e}")
    raise

app = FastAPI()

# HTTPx connection pool optimized for high concurrency
# - max_connections: total pool size (100 replicas × 2 connections/replica)
# - max_keepalive_connections: idle connections kept warm
# - Prevents connection exhaustion at >100 concurrent requests
client = httpx.AsyncClient(
    timeout=None,
    limits=httpx.Limits(
        max_connections=200,
        max_keepalive_connections=100
    )
)

# Decision traffic: one small pool per replica. httpcore re-scans every connection of a pool on each
# request assignment, so a single shared pool of 200 connections made /v1/decisions CPU-bound in the
# gateway (~310 req/s) long before the replicas were busy.
_decision_clients: dict[str, httpx.AsyncClient] = {}


def _decision_client(replica_url: str) -> httpx.AsyncClient:
    c = _decision_clients.get(replica_url)
    if c is None:
        c = _decision_clients[replica_url] = httpx.AsyncClient(
            timeout=None,
            limits=httpx.Limits(max_connections=256, max_keepalive_connections=256),
        )
    return c


MAX_BATCH = config.get("inference", {}).get("max_num_seqs", 64)
scheduler = PulseScheduler(max_batch_size=MAX_BATCH)

# Gateway advertises this name to clients (for adapter routing)
SERVED_MODEL = config.get("model", {}).get("served_model_name", "nemotron-3-super")
# vLLM uses the same name (no translation needed)
VLLM_MODEL = SERVED_MODEL

# Initialize user detector
user_detector = get_user_detector(PROJECT_ROOT)
logger.info("User detection initialized")

# Initialize API key manager
api_key_manager = get_api_key_manager(PROJECT_ROOT)
logger.info("API key authentication initialized")

# Dynamic Model Discovery Cache
MODEL_CACHE = {
    "models": {},       # model_id_lower -> {"urls": list[str], "exact_id": str}
    "raw_data": [],     # list of model dicts for /v1/models response
    "last_updated": 0.0 # timestamp
}
CACHE_TTL = 5.0  # seconds
cache_lock = asyncio.Lock()

# Round-robin cursors for load balancing across replicas serving the same model
# Lock-free: use itertools.count() which is thread-safe for incrementing
import itertools
_model_rr_cursors: dict[str, itertools.count] = {}

async def get_active_models() -> dict:
    import time
    now = time.time()

    # Fast path: lockless cache read (copy-on-write pattern)
    if now - MODEL_CACHE["last_updated"] < CACHE_TTL:
        return MODEL_CACHE

    # Cache expired, acquire lock to refresh
    async with cache_lock:
        # Double-check after acquiring lock (another task may have refreshed)
        now = time.time()
        if now - MODEL_CACHE["last_updated"] < CACHE_TTL:
            return MODEL_CACHE

        new_models = {}
        new_raw_data = []
        seen_model_ids = set()

        # Probe all service ports to build unified model registry:
        # - Ports 8000-8007: vLLM/embedder replicas
        # - Ports 8100-8107: Reranker replicas
        # - Karpo replicas: read from config
        # Use short timeout so offline replicas don't block requests
        async with httpx.AsyncClient(timeout=1.0) as local_client:
            tasks = []
            probe_endpoints = {}  # port -> endpoint mapping

            # Generation/embedding ports (vLLM)
            ports = list(range(8000, 8008))
            for p in ports:
                probe_endpoints[p] = "/v1/models"

            # Reranker ports
            for p in range(8100, 8108):
                ports.append(p)
                probe_endpoints[p] = "/v1/models"

            # Karpo replicas (use /healthz instead of /v1/models)
            if config.get("inference_backend") in ("karpo", "decision"):
                replicas_cfg = config.get("replicas", {})
                base_port = replicas_cfg.get("base_port", 18440)
                replica_count = replicas_cfg.get("count", 1)
                for i in range(replica_count):
                    p = base_port + i
                    ports.append(p)
                    probe_endpoints[p] = "/healthz"

            for port in ports:
                endpoint = probe_endpoints.get(port, "/v1/models")
                tasks.append(local_client.get(f"http://127.0.0.1:{port}{endpoint}"))

            # Run all probes in parallel
            results = await asyncio.gather(*tasks, return_exceptions=True)

            for port, res in zip(ports, results):
                if not isinstance(res, Exception) and res.status_code == 200:
                    try:
                        data = res.json()
                        url = f"http://127.0.0.1:{port}"

                        # Karpo /healthz response: {"ok": true, "model": "karpo-decision", ...}
                        if data.get("ok") and "model" in data:
                            # Convert Karpo health response to OpenAI model format
                            m_id = config.get("model", {}).get("served_model_name", data["model"])
                            m = {
                                "id": m_id,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "llm-adapter",
                                "max_model_len": data.get("max_length", config.get("inference", {}).get("max_model_len", 32768))
                            }
                            m_key = m_id.lower()
                            if m_key not in new_models:
                                new_models[m_key] = {"urls": [], "exact_id": m_id}
                            new_models[m_key]["urls"].append(url)
                            if m_id not in seen_model_ids:
                                seen_model_ids.add(m_id)
                                new_raw_data.append(m)
                        else:
                            # Standard OpenAI v1/models structure: {"data": [...]}
                            for m in data.get("data", []):
                                m_id = m.get("id")
                                if m_id:
                                    # Create a copy and anonymize/sanitize the root model ID to avoid exposing it
                                    m_copy = m.copy()
                                    if "root" in m_copy:
                                        m_copy["root"] = m_id

                                    # Track all replicas serving this model for load balancing
                                    m_key = m_id.lower()
                                    if m_key not in new_models:
                                        new_models[m_key] = {
                                            "urls": [],
                                            "exact_id": m_id
                                        }
                                    new_models[m_key]["urls"].append(url)

                                    # Deduplicate: only add each model ID once to /v1/models response
                                    if m_id not in seen_model_ids:
                                        seen_model_ids.add(m_id)
                                        new_raw_data.append(m_copy)
                    except Exception as e:
                        logger.warning(f"Error parsing models from port {port}: {e}")

        # Update cache if we found any active models, or if the cache was completely empty
        # (to avoid serving an empty list if there's a temporary network hiccup)
        if new_models or not MODEL_CACHE["models"]:
            MODEL_CACHE["models"] = new_models
            MODEL_CACHE["raw_data"] = new_raw_data
            MODEL_CACHE["last_updated"] = now
            logger.info(f"Discovered active models: {list(new_models.keys())}")

        return MODEL_CACHE

@app.on_event("startup")
async def startup_event():
    scheduler.start()

REPLICAS = [
    f"http://127.0.0.1:{config.get('replicas', {}).get('base_port', 8000) + i}"
    for i in range(config.get("replicas", {}).get("count", 1))
]

# Round-robin cursor for distributing load across the embedder replicas.
_embedder_rr = 0

# Round-robin counter for general request routing across replicas
import itertools
_global_rr_counter = itertools.count()

# Seconds a replica is skipped after a retryable failure before it re-enters the
# rotation. A burst of requests should not keep hammering a GPU that just OOMed.
FAILED_COOLDOWN_SECONDS = 30.0
# Per-candidate read timeout (connect/pool are short). The embedder itself
# accepts unbounded request timeouts, so a slow-but-alive replica is capped here.
RETRY_TIMEOUT = 60

# Timestamp until which a replica URL should be skipped (epoch seconds).
# Keyed by replica URL so a continuously failing GPU drains onto the others.
_embedder_failure_until: dict[str, float] = {}


def _now() -> float:
    """Time.monotonic() so cooldowns don't drift across clock adjustments."""
    return time.monotonic()


def _set_failure(url: str) -> None:
    """Record that a replica just failed so it is skipped for FAILED_COOLDOWN_SECONDS."""
    _embedder_failure_until[url] = _now() + FAILED_COOLDOWN_SECONDS


async def _probe_healthy_replica() -> str | None:
    """Return a ready embedder replica URL, starting from the RR cursor.

    The next replica in round-robin order is probed first; only on failure do we
    try the remaining replicas. This keeps the happy path to a single health
    probe per request.
    """
    async with httpx.AsyncClient(timeout=1.0) as local_client:
        for offset in range(len(REPLICAS)):
            url = REPLICAS[(_embedder_rr + offset) % len(REPLICAS)]
            try:
                res = await local_client.get(f"{url}/health")
            except Exception:
                continue
            if res.status_code == 200 and res.json().get("ready"):
                return url
    return None


async def _select_replica_for_model(model_key: str, replica_urls: list[str]) -> str:
    """Lock-free round-robin load balancing across replicas serving the same model.

    Returns the next replica URL to use for this model. Skips replicas that
    are in cooldown after recent failures.

    Lock-free optimization: Uses itertools.count() for thread-safe incrementing
    without blocking. Eliminates gateway bottleneck at >1,000 req/s.
    """
    if not replica_urls:
        raise ValueError(f"No replicas available for model {model_key}")

    if len(replica_urls) == 1:
        return replica_urls[0]

    # Initialize counter for this model if it doesn't exist
    # Race condition here is harmless - worst case we create multiple counters
    # and one wins. The counter itself is thread-safe.
    if model_key not in _model_rr_cursors:
        _model_rr_cursors[model_key] = itertools.count()

    # Get next index (thread-safe increment)
    idx = next(_model_rr_cursors[model_key]) % len(replica_urls)

    # Try replicas starting from idx, skipping those in cooldown
    for offset in range(len(replica_urls)):
        try_idx = (idx + offset) % len(replica_urls)
        url = replica_urls[try_idx]

        # Check if this replica is in cooldown
        cooldown = _embedder_failure_until.get(url, 0.0)
        if _now() >= cooldown:
            return url

    # All replicas are in cooldown, return the idx one anyway
    return replica_urls[idx]

@app.get("/v1/models")
async def list_models():
    import time
    cache = await get_active_models()
    configured_external = [
        {
            "id": backend.get("id"),
            "object": "model",
            "created": int(time.time()),
            "owned_by": "llm-adapter",
        }
        for backend in config.get("external_backends", [])
        if backend.get("id")
        and backend["id"].lower() not in {item.get("id", "").lower() for item in cache["raw_data"]}
    ]
    if cache["raw_data"] or configured_external:
        return {
            "object": "list",
            "data": cache["raw_data"] + configured_external
        }
    
    # Static fallback if no active vLLM replica is detected yet
    # Build the list from configured model IDs so /v1/models reflects what we expect to serve
    fallback_ids = [
        m.get("id", f"unknown-{i}")
        for i, m in enumerate(config.get("models", {}).get("backends", []))
    ] or ["Coder", "Reasoner"]
    return {
        "object": "list",
        "data": [
            {
                "id": fid,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "llm-adapter",
                "max_model_len": config.get("inference", {}).get("max_model_len", 900000),
            }
            for fid in fallback_ids
        ]
    }

@app.post("/v1/decisions")
async def decisions(request: Request):
    """
    OpenAI Decisions API format endpoint.

    Accepts:
    {
      "model": "karpo-decision-12B-ultra",
      "input": "Context or scenario description",
      "questions": [
        {"name": "eligible", "type": "predicate", "predicate": "Is X true?"},
        {"name": "action", "type": "choice", "question": "What to do?", "choices": [{"value": "approve"}, {"value": "deny"}]},
        {"name": "risk", "type": "score", "question": "Risk level?", "levels": [{"label": "low"}, {"label": "high"}]}
      ]
    }

    Returns OpenAI Decisions format with probabilities/choices/scores.
    """
    import time
    import uuid

    body = await request.json()
    user = require_user_identification(request)

    # Require API key for decisions endpoint
    try:
        require_api_key(request, api_key_manager)
    except Exception:
        return JSONResponse(
            {"error": {"type": "authentication_required", "message": "Valid API key required"}},
            status_code=401
        )

    model_name = body.get("model", "karpo-decision-12B-ultra")
    input_text = body.get("input", "")
    questions_list = body.get("questions", [])

    if not questions_list:
        return JSONResponse(
            {"error": {"message": "At least one question is required"}},
            status_code=400
        )

    # Map OpenAI Decisions format → Karpo systemone format
    karpo_questions = {}
    question_name_map = {}  # Track original names

    for q in questions_list:
        q_name = q.get("name", f"q{len(karpo_questions)}")
        q_type = q.get("type", "predicate")
        question_name_map[q_name] = q_type

        if q_type == "predicate":
            # predicate → noul (yes/no probability)
            karpo_questions[q_name] = {
                "type": "noul",
                "instructions": q.get("predicate", q.get("question", ""))
            }
        elif q_type == "choice":
            # choice → choice (pick from options)
            choices_list = q.get("choices", [])
            criteria = {c.get("value", f"opt{i}"): c.get("value", f"opt{i}") for i, c in enumerate(choices_list)}
            karpo_questions[q_name] = {
                "type": "choice",
                "instructions": q.get("question", ""),
                "criteria": criteria
            }
        elif q_type == "score":
            # score → score (ordered levels)
            karpo_questions[q_name] = {
                "type": "score",
                "instructions": q.get("question", "")
            }
        else:
            return JSONResponse(
                {"error": {"message": f"Unsupported question type: {q_type}"}},
                status_code=400
            )

    # Build Karpo systemone request
    karpo_request = {
        "state": input_text,
        "questions": karpo_questions
    }

    # Get active Karpo replicas
    active_cache = await get_active_models()
    active_models = active_cache["models"]

    model_key = model_name.lower()
    if model_key not in active_models:
        return JSONResponse(
            {"error": {"message": f"Model {model_name} not available"}},
            status_code=404
        )

    # Select replica
    replica_urls = active_models[model_key]["urls"]
    target_url = await _select_replica_for_model(model_key, replica_urls)

    # Send to Karpo /v1/systemone
    try:
        response = await _decision_client(target_url).post(f"{target_url}/v1/systemone", json=karpo_request)

        if response.status_code != 200:
            return JSONResponse(
                {"error": {"message": response.text}},
                status_code=response.status_code
            )

        karpo_response = response.json()
        answers = karpo_response.get("answers", {})

        # Map Karpo answers → OpenAI Decisions format
        decisions_response = {
            "id": karpo_response.get("id", f"decision-{uuid.uuid4().hex}"),
            "object": "decision",
            "created": int(time.time()),
            "model": model_name,
            "decisions": []
        }

        for q_name, answer_data in answers.items():
            orig_type = question_name_map.get(q_name, "predicate")
            answer_type = answer_data.get("type")

            if orig_type == "predicate" and answer_type == "noul":
                # Return probability
                decisions_response["decisions"].append({
                    "name": q_name,
                    "type": "predicate",
                    "probability": answer_data.get("noul", 0.5)
                })
            elif orig_type == "choice" and answer_type == "choice":
                # Return choice + probabilities
                decisions_response["decisions"].append({
                    "name": q_name,
                    "type": "choice",
                    "choice": answer_data.get("choice"),
                    "probabilities": answer_data.get("probabilities", {}),
                    "confidence": answer_data.get("confidence", 0.0)
                })
            elif orig_type == "score" and answer_type == "score":
                # Return score
                decisions_response["decisions"].append({
                    "name": q_name,
                    "type": "score",
                    "score": answer_data.get("score", 0.0)
                })

        # Add usage if available
        if "usage" in karpo_response:
            decisions_response["usage"] = karpo_response["usage"]

        logger.info(f"[{user}] Decisions API: {len(questions_list)} questions processed")
        return JSONResponse(decisions_response)

    except Exception as e:
        logger.error(f"[{user}] Decisions API error: {type(e).__name__}: {e}")
        return JSONResponse(
            {"error": {"message": str(e)}},
            status_code=500
        )


@app.post("/v1/messages/count_tokens")
async def count_tokens(request: Request):
    """
    POST /v1/messages/count_tokens compatible endpoint for Claude Code.
    Provides realistic token count estimation (approx 2 chars per token).
    """
    try:
        user = require_api_key(request, api_key_manager)
    except Exception as e:
        if hasattr(e, 'status_code') and hasattr(e, 'detail'):
            return JSONResponse(status_code=e.status_code, content=e.detail)
        else:
            return JSONResponse(status_code=401, content={"error": "authentication_required", "message": "API key required"})

    body_bytes = await request.body()
    try:
        body = json.loads(body_bytes) if body_bytes else {}
    except:
        return JSONResponse(status_code=400, content={"error": "invalid_json"})

    messages_text = ""
    for m in body.get("messages", []):
        content = m.get("content", "")
        if isinstance(content, str):
            messages_text += content
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and "text" in block:
                    messages_text += block["text"]
                    
    system_text = str(body.get("system", ""))
    total_text = messages_text + system_text
    
    # Conservative estimate: max(1, ~2 characters per token)
    estimated_tokens = max(1, (len(total_text) + 1) // 2)
    
    return JSONResponse({"input_tokens": estimated_tokens})


@app.post("/v1/embeddings")
async def embeddings(request: Request):
    """
    Proxy embeddings requests to the embedder backend.

    Gateway is backend-agnostic: it routes to whatever embedder replicas
    are actually running (ports 8000-8007), regardless of its own config.
    This allows the gateway to serve multiple backend types simultaneously
    (embeddings + reranking + generation).
    """
    # Don't check config.get("inference_backend") - gateway is multi-backend
    # Instead, discover available embedder replicas from model cache

    try:
        user = require_api_key(request, api_key_manager)
    except Exception as e:
        if hasattr(e, 'status_code') and hasattr(e, 'detail'):
            return JSONResponse(status_code=e.status_code, content=e.detail)
        else:
            return JSONResponse(status_code=401, content={"error": "authentication_required", "message": "API key required"})

    body_bytes = await request.body()
    if not body_bytes:
        return JSONResponse(status_code=400, content={"error": "invalid_json"})

    # Parse requested model from body (if present)
    try:
        body_json = json.loads(body_bytes) if body_bytes else {}
        requested_model = str(body_json.get("model", "nemotron-3-embed-8b")).lower()
    except json.JSONDecodeError:
        requested_model = "nemotron-3-embed-8b"

    # Use the same load balancer as chat completions - proper per-model round-robin
    active_cache = await get_active_models()

    # Find the embedding model in cache
    if requested_model in active_cache["models"]:
        model_info = active_cache["models"][requested_model]
        embedder_replicas = sorted(
            [url for url in model_info.get("urls", [])
             if 8000 <= int(url.split(":")[-1]) <= 8007],
            key=lambda url: int(url.split(":")[-1])
        )
    else:
        # Fallback: collect all embedder replicas from ports 8000-8007
        embedder_replicas = []
        for model_key, model_info in active_cache["models"].items():
            for url in model_info.get("urls", []):
                port = int(url.split(":")[-1])
                if 8000 <= port <= 8007 and url not in embedder_replicas:
                    embedder_replicas.append(url)
        embedder_replicas.sort(key=lambda url: int(url.split(":")[-1]))

    if not embedder_replicas:
        logger.error(f"[{user}] No embedder replicas available for {requested_model}")
        return JSONResponse(
            {"error": {"type": "server_error", "message": "no embedder replica available"}},
            status_code=503,
        )

    # Use per-model round-robin with cooldown awareness
    selected_replica = await _select_replica_for_model(requested_model, embedder_replicas)
    logger.info(f"[{user}] Selected replica: {selected_replica} (out of {len(embedder_replicas)} replicas)")

    headers = {"Content-Type": "application/json"}
    if request.headers.get("Authorization"):
        headers["Authorization"] = request.headers["Authorization"]

    # Embeddings are idempotent, so a retryable failure on one replica can be
    # safely retried on the next. Retry on 5xx (e.g. OOM), connection
    # refused/reset and timeouts; never retry a 4xx so genuine validation
    # errors are returned to the caller unchanged. A replica that just failed
    # is cooled down so a burst doesn't keep hammering the struggling GPU.
    retry_timeout = httpx.Timeout(connect=5, read=RETRY_TIMEOUT, write=60, pool=5)
    last_response = None

    # Try selected replica first, then failover to others
    replicas_to_try = [selected_replica] + [r for r in embedder_replicas if r != selected_replica]

    for target_replica in replicas_to_try:
        target_url = f"{target_replica}/v1/embeddings"
        cooldown = _embedder_failure_until.get(target_url, 0.0)
        if _now() < cooldown:
            logger.debug(f"[{user}] Skipping {target_replica} (in cooldown)")
            continue
        try:
            logger.info(f"[{user}] Sending request to {target_replica}")
            resp = await client.post(target_url, content=body_bytes, headers=headers,
                                     timeout=retry_timeout)
        except httpx.TimeoutException as e:
            logger.error(f"[{user}] Timeout reaching replica {target_url}: {e}")
            _set_failure(target_url)
            continue
        except httpx.RequestError as e:
            logger.error(f"[{user}] Connection error to replica {target_url}: {e}")
            _set_failure(target_url)
            continue
        last_response = resp
        if resp.status_code >= 500:
            logger.error(f"[{user}] Replica {target_url} returned {resp.status_code}")
            _set_failure(target_url)
            continue
        # Success or a 4xx: pass through unchanged.
        return JSONResponse(content=resp.json() if resp.text else {}, status_code=resp.status_code)

    if last_response is not None:
        # All reachable replicas failed; surface the last error body intact.
        return JSONResponse(
            content=last_response.json() if last_response.text else {"error": "embedding failed"},
            status_code=last_response.status_code,
        )

    logger.error(f"[{user}] No healthy embedder replica available")
    return JSONResponse(
        {"error": {"type": "server_error", "message": "no embedder replica available"}},
        status_code=503,
    )


@app.post("/v1/rerank")
async def rerank(request: Request):
    """
    Proxy reranking requests to the reranker backend.

    Routes requests to BGE-Reranker-v2-M3 or other reranker models running on
    ports 8100-8107. Load balances across replicas with automatic failover.

    Request:
        {"query": "...", "documents": ["...", ...], "top_n": 10, "model": "bge-reranker-v2-m3"}

    Response:
        {"object": "list", "results": [{"index": 0, "relevance_score": 0.98, "document": {...}}]}
    """
    try:
        user = require_api_key(request, api_key_manager)
    except Exception as e:
        if hasattr(e, 'status_code') and hasattr(e, 'detail'):
            return JSONResponse(status_code=e.status_code, content=e.detail)
        else:
            return JSONResponse(
                status_code=401,
                content={"error": "authentication_required", "message": "API key required"}
            )

    body_bytes = await request.body()
    if not body_bytes:
        return JSONResponse(status_code=400, content={"error": "invalid_json"})

    try:
        body = json.loads(body_bytes)
    except json.JSONDecodeError:
        return JSONResponse(status_code=400, content={"error": "invalid_json"})

    # Discover reranker replicas from the model cache
    active_cache = await get_active_models()
    requested_model = str(body.get("model", "bge-reranker-v2-m3")).lower()

    # Find reranker model in active models
    reranker_replicas = []
    if requested_model in active_cache["models"]:
        reranker_replicas = active_cache["models"][requested_model]["urls"]
    else:
        # Fallback: probe ports 8100-8107 for any reranker
        reranker_replicas = [f"http://127.0.0.1:{p}" for p in range(8100, 8108)]

    if not reranker_replicas:
        logger.error(f"[{user}] No reranker replica found for model '{requested_model}'")
        return JSONResponse(
            {"error": {"type": "not_found_error", "message": f"No reranker found for model '{requested_model}'"}},
            status_code=404,
        )

    # Round-robin with retry on failures (similar to embeddings)
    headers = {"Content-Type": "application/json"}
    if request.headers.get("Authorization"):
        headers["Authorization"] = request.headers["Authorization"]

    retry_timeout = httpx.Timeout(connect=5, read=120, write=60, pool=5)
    last_response = None

    for replica_url in reranker_replicas:
        target_url = f"{replica_url}/v1/rerank"
        cooldown = _embedder_failure_until.get(target_url, 0.0)
        if _now() < cooldown:
            continue

        try:
            resp = await client.post(target_url, content=body_bytes, headers=headers, timeout=retry_timeout)
        except httpx.TimeoutException as e:
            logger.error(f"[{user}] Timeout reaching reranker {target_url}: {e}")
            _set_failure(target_url)
            continue
        except httpx.RequestError as e:
            logger.error(f"[{user}] Connection error to reranker {target_url}: {e}")
            _set_failure(target_url)
            continue

        last_response = resp
        if resp.status_code >= 500:
            logger.error(f"[{user}] Reranker {target_url} returned {resp.status_code}")
            _set_failure(target_url)
            continue

        # Success or 4xx (validation error)
        return JSONResponse(
            content=resp.json() if resp.text else {},
            status_code=resp.status_code
        )

    # All replicas failed
    if last_response is not None:
        return JSONResponse(
            content=last_response.json() if last_response.text else {"error": "reranking failed"},
            status_code=last_response.status_code,
        )

    logger.error(f"[{user}] No healthy reranker replica available")
    return JSONResponse(
        {"error": {"type": "server_error", "message": "no reranker replica available"}},
        status_code=503,
    )


@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])
async def proxy_router(request: Request, path: str):
    # ENFORCE API KEY AUTHENTICATION for all POST requests (GPU access)
    # GET requests (like /v1/models) are allowed without authentication
    if request.method == "POST":
        try:
            user = require_api_key(request, api_key_manager)
            # Log the API key used for this request (for audit trail)
            api_key = None
            auth_header = request.headers.get("Authorization")
            if auth_header:
                if auth_header.startswith("Bearer "):
                    api_key = auth_header[7:].strip()
                else:
                    api_key = auth_header.strip()
            if not api_key:
                api_key = request.headers.get("X-API-Key") or request.headers.get("ANTHROPIC_API_KEY")

            # Store API key info in request state for logging
            if api_key:
                request.state.api_key = f"{api_key[:15]}..." if len(api_key) > 15 else api_key
            else:
                request.state.api_key = "localhost-bypass"
        except Exception as e:
            # Return error response (JSONResponse already imported at top)
            if hasattr(e, 'status_code') and hasattr(e, 'detail'):
                return JSONResponse(status_code=e.status_code, content=e.detail)
            else:
                return JSONResponse(
                    status_code=401,
                    content={
                        "error": "authentication_required",
                        "message": "Valid API key required to access GPU",
                        "example": "curl -H 'Authorization: Bearer sk-your-key' ..."
                    }
                )
    else:
        # For GET requests, use optional detection (for logging purposes)
        user = user_detector.detect_user(request)

    # Round-robin load balancing across replicas
    replica_idx = next(_global_rr_counter) % len(REPLICAS)
    body_bytes = await request.body()
    try:
        body = json.loads(body_bytes) if body_bytes else {}
    except (json.JSONDecodeError, ValueError):
        body = {}

    # Audio generation backends such as SGLang-Omni expose native media
    # endpoints rather than chat completions. Route configured endpoints as
    # raw HTTP requests so binary audio and streaming responses stay intact.
    if request.method == "POST" and path.lstrip("/") == "v1/audio/speech":
        requested_model = str(body.get("model", "")).lower()
        backend = next(
            (
                item for item in config.get("external_backends", [])
                if item.get("id", "").lower() == requested_model
            ),
            None,
        )
        if backend is None:
            return JSONResponse(
                {"error": {"message": f"No audio backend configured for model '{requested_model}'"}},
                status_code=404,
            )

        target_url = f"{backend['base_url'].rstrip('/')}/v1/audio/speech"
        upstream_body = {key: value for key, value in body.items() if key != "model"}
        headers = {"Content-Type": "application/json"}
        if request.headers.get("authorization"):
            headers["Authorization"] = request.headers["authorization"]
        try:
            if body.get("stream"):
                upstream_request = client.build_request(
                    "POST", target_url, json=upstream_body, headers=headers, timeout=None
                )
                upstream = await client.send(upstream_request, stream=True)
                response_headers = {
                    key: value for key, value in upstream.headers.items()
                    if key.lower() in {"content-type", "content-disposition", "cache-control"}
                }

                async def audio_stream():
                    try:
                        async for chunk in upstream.aiter_raw():
                            yield chunk
                    finally:
                        await upstream.aclose()

                return StreamingResponse(
                    audio_stream(),
                    status_code=upstream.status_code,
                    headers=response_headers,
                    media_type=response_headers.get("content-type"),
                )

            upstream = await client.post(target_url, json=upstream_body, headers=headers, timeout=None)
            response_headers = {
                key: value for key, value in upstream.headers.items()
                if key.lower() in {"content-type", "content-disposition", "cache-control"}
            }
            return Response(
                content=upstream.content,
                status_code=upstream.status_code,
                headers=response_headers,
            )
        except httpx.HTTPError as exc:
            logger.error(f"Audio backend request failed ({target_url}): {exc}")
            return JSONResponse({"error": {"message": "Audio backend unavailable"}}, status_code=502)

    # Protocol detection
    is_anthropic = "messages" in path and "chat" not in path
    if is_anthropic:
        body["__protocol__"] = "anthropic"

    is_chat_path = "chat/completions" in path or "messages" in path

    if request.method == "POST" and is_chat_path:
        requested_model_raw = str(body.get('model', 'Coder'))
        requested_model_lower = requested_model_raw.lower()
        
        # Log request with API key info
        api_key_info = getattr(request.state, 'api_key', 'unknown')
        logger.info(f"[{user}] Request: {requested_model_raw} - Stream: {body.get('stream', False)} - Key: {api_key_info}")

        # Fetch currently active models dynamically
        active_cache = await get_active_models()
        active_models = active_cache["models"]

        target_model_name = None
        target_replica_url = None
        selected_model_key = None

        # 1. Exact Match
        if requested_model_lower in active_models:
            selected_model_key = requested_model_lower
            target_model_name = active_models[requested_model_lower]["exact_id"]
        else:
            # 2. Heuristic fallback based on query terms
            if "reasoner" in requested_model_lower or "qwq" in requested_model_lower or "think" in requested_model_lower:
                # Look for a reasoning model (any model containing reasoner or qwq)
                reasoner_models = [m for m in active_models.keys() if "reasoner" in m or "qwq" in m]
                if reasoner_models:
                    selected_model_key = reasoner_models[0]
                    target_model_name = active_models[reasoner_models[0]]["exact_id"]
            elif "coder" in requested_model_lower:
                # Look for a coder model
                coder_models = [m for m in active_models.keys() if "coder" in m or "qwen" in m and "qwq" not in m]
                if coder_models:
                    selected_model_key = coder_models[0]
                    target_model_name = active_models[coder_models[0]]["exact_id"]

            # 3. If no specific match found, fallback to standard non-reasoning models first
            if not target_model_name:
                non_reasoners = [m for m in active_models.keys() if "reasoner" not in m and "qwq" not in m]
                if non_reasoners:
                    selected_model_key = non_reasoners[0]
                    target_model_name = active_models[non_reasoners[0]]["exact_id"]
                elif active_models:
                    # Absolute fallback to first available
                    first_model_key = list(active_models.keys())[0]
                    selected_model_key = first_model_key
                    target_model_name = active_models[first_model_key]["exact_id"]

        # Load balance across replicas serving the selected model
        if selected_model_key and selected_model_key in active_models:
            replica_urls = active_models[selected_model_key]["urls"]
            target_replica_url = await _select_replica_for_model(selected_model_key, replica_urls)

        # 4. If absolutely nothing is running, fall back to hardcoded defaults
        if not target_model_name or not target_replica_url:
            if "reasoner" in requested_model_lower or "qwq" in requested_model_lower:
                target_model_name = "reasoner"
                target_replica_url = "http://127.0.0.1:8001"
            else:
                target_model_name = "qwen3-coder-fp8"
                target_replica_url = "http://127.0.0.1:8000"

        logger.info(f"[{user}] Dynamic Route: '{requested_model_raw}' mapped to target '{target_model_name}' on {target_replica_url}")

        # Use the mapped vLLM model name when forwarding requests
        body["model"] = target_model_name

        # Use ClaudeAdapter for Anthropic requests, NemotronAdapter for OpenAI
        is_k2 = "k2-horizon" in target_model_name.lower()
        adapter = (
            K2ClaudeAdapter(
                max_context=config.get("inference", {}).get("max_model_len", 32768),
                default_reasoning_effort=config.get("inference", {}).get("default_chat_template_kwargs", {}).get("reasoning_effort", "low"),
            )
            if is_anthropic and is_k2
            else get_adapter("claude-haiku-4-5-20251001" if is_anthropic else target_model_name)
        )

        vllm_path = "/v1/chat/completions" if is_anthropic else f"/{path.lstrip('/')}"

        try:
            refined_request = adapter.build_request(body)
            # K2 must bypass vLLM's chat-template implementation.  Its adapter
            # has already rendered an equivalent raw prompt.
            if getattr(adapter, "uses_completions_endpoint", False):
                vllm_path = "/v1/completions"
            # Karpo uses /v1/systemone endpoint instead of /v1/chat/completions
            elif adapter.__class__.__name__ == "KarpoAdapter":
                vllm_path = "/v1/systemone"
            target_url = f"{target_replica_url}{vllm_path}"

            # Log what we're sending to vLLM for debugging
            if "messages" not in refined_request and not getattr(adapter, "uses_completions_endpoint", False):
                logger.error(f"WARNING: No messages in refined request! Original keys: {list(body.keys())}")
            is_streaming = body.get("stream", False)
            client_requested_streaming = is_streaming  # Remember original client request

            # WORKAROUND: Force non-streaming for models with tool streaming bugs
            # - Gemma 4: infinite loops and JSON corruption (vLLM bug #39043)
            # - Mistral Medium 3.5: IndexError in tool parser during streaming (vLLM 0.20.2)
            needs_tool_workaround = (
                (SERVED_MODEL.startswith("gemma")) or
                (SERVED_MODEL.startswith("mistral") or "claude-haiku" in SERVED_MODEL)
                # Claude Code accepts the standards-compliant SSE synthesized
                # below. Buffer K2's custom tagged tool output so it can be
                # parsed into Anthropic tool_use blocks before it is emitted.
                or isinstance(adapter, K2ClaudeAdapter)
            )
            if is_streaming and needs_tool_workaround and refined_request.get("tools"):
                logger.warning(f"[{user}] {SERVED_MODEL} + tools + streaming detected - forcing non-streaming (vLLM bug workaround)")
                is_streaming = False  # Force vLLM to non-streaming
                refined_request["stream"] = False
                # Remove stream_options when forcing non-streaming (vLLM validation)
                refined_request.pop("stream_options", None)

        except ValueError as e:
            # Validation error - return Anthropic-formatted error
            logger.warning(f"[{user}] Validation Error: {e}")
            error_response = {
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "message": str(e)
                }
            }
            return JSONResponse(error_response, status_code=400)
        except Exception as e:
            # Unexpected adapter error
            logger.error(f"[{user}] Adapter Error: {e}")
            error_response = {
                "type": "error",
                "error": {
                    "type": "api_error",
                    "message": str(e)
                }
            }
            return JSONResponse(error_response, status_code=500)

        # Process the request
        try:

            if is_streaming:
                async def stream_wrapper():
                    try:
                        async for chunk in adapter.stream(client, target_url, refined_request):
                            yield chunk
                    except Exception as e:
                        logger.error(f"[{user}] Stream Error: {e}")
                    finally:
                        pass
                return StreamingResponse(stream_wrapper(), media_type="text/event-stream")
            else:
                # Retry non-streaming requests on replica failures (5xx, connection errors)
                # Try other replicas serving the same model before failing
                if selected_model_key and selected_model_key in active_models:
                    replica_urls = active_models[selected_model_key]["urls"]
                else:
                    replica_urls = [target_replica_url]

                # Start with the replica chosen by the round-robin selector.
                # The previous loop iterated discovery order instead, silently
                # routing every healthy non-streaming request to the first
                # replica (usually GPU 0).
                retry_urls = [target_replica_url] + [
                    url for url in replica_urls if url != target_replica_url
                ]

                last_error_response = None
                last_error_status = 500

                for attempt, retry_url in enumerate(retry_urls):
                    # Skip replicas in cooldown (except on first attempt which uses selected replica)
                    if attempt > 0:
                        cooldown = _embedder_failure_until.get(retry_url, 0.0)
                        if _now() < cooldown:
                            continue

                    # Construct the target URL with the retry replica
                    retry_target = f"{retry_url}{vllm_path}"

                    try:
                        resp = await client.post(retry_target, json=refined_request, timeout=None)

                        # 4xx errors are not retryable (client errors)
                        if 400 <= resp.status_code < 500:
                            logger.error(f"[{user}] Client Error: HTTP {resp.status_code} - {resp.text[:300]}")
                            logger.error(f"Request body: {json.dumps(refined_request, indent=2)[:2000]}")
                            return JSONResponse(resp.json() if resp.text else {"error": resp.text}, status_code=resp.status_code)

                        # 5xx errors are retryable
                        if resp.status_code >= 500:
                            logger.warning(f"[{user}] Replica {retry_url} failed with {resp.status_code}, trying next...")
                            _set_failure(retry_url)
                            last_error_response = resp
                            last_error_status = resp.status_code
                            continue

                        # Success
                        resp_json = resp.json()
                        resp_json = adapter.normalize_response(resp_json)
                        usage = resp_json.get("usage", {})
                        api_key_info = getattr(request.state, 'api_key', 'unknown')
                        logger.info(f"[{user}] Response: {usage.get('input_tokens', 0) + usage.get('output_tokens', 0)} tokens - Input: {usage.get('input_tokens', 0)}, Output: {usage.get('output_tokens', 0)} - Key: {api_key_info}")

                        # If client requested streaming but we forced non-streaming, convert to SSE
                        if client_requested_streaming:
                            async def fake_stream():
                                # Convert non-streaming response to SSE format
                                # This happens when tools force non-streaming but client expects SSE
                                yield f"event: message_start\ndata: {json.dumps({'type': 'message_start', 'message': {'id': resp_json.get('id'), 'type': 'message', 'role': 'assistant', 'content': [], 'model': resp_json.get('model'), 'usage': usage}})}\n\n".encode()

                                for idx, block in enumerate(resp_json.get('content', [])):
                                    if block['type'] == 'text':
                                        yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': idx, 'content_block': {'type': 'text', 'text': ''}})}\n\n".encode()
                                        yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': idx, 'delta': {'type': 'text_delta', 'text': block['text']}})}\n\n".encode()
                                        yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': idx})}\n\n".encode()
                                    elif block['type'] == 'tool_use':
                                        yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': idx, 'content_block': {'type': 'tool_use', 'id': block['id'], 'name': block['name'], 'input': {}}})}\n\n".encode()
                                        yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': idx, 'delta': {'type': 'input_json_delta', 'partial_json': json.dumps(block['input'])}})}\n\n".encode()
                                        yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': idx})}\n\n".encode()

                                yield f"event: message_delta\ndata: {json.dumps({'type': 'message_delta', 'delta': {'stop_reason': resp_json.get('stop_reason'), 'stop_sequence': None}, 'usage': {'output_tokens': usage.get('output_tokens', 0)}})}\n\n".encode()
                                yield f"event: message_stop\ndata: {json.dumps({'type': 'message_stop'})}\n\n".encode()

                            return StreamingResponse(fake_stream(), media_type="text/event-stream")

                        return JSONResponse(resp_json)

                    except httpx.TimeoutException as e:
                        logger.warning(f"[{user}] Timeout on {retry_url}: {e}")
                        _set_failure(retry_url)
                        continue
                    except httpx.RequestError as e:
                        logger.warning(f"[{user}] Connection error to {retry_url}: {e}")
                        _set_failure(retry_url)
                        continue
                    except Exception as e:
                        logger.error(f"[{user}] Unexpected error on {retry_url}: {e}")
                        last_error_response = None
                        last_error_status = 500
                        continue

                # All replicas failed
                if last_error_response:
                    logger.error(f"[{user}] All replicas failed. Last error: {last_error_response.text[:300]}")
                    return JSONResponse(
                        last_error_response.json() if last_error_response.text else {"error": "all replicas failed"},
                        status_code=last_error_status
                    )
                else:
                    logger.error(f"[{user}] All replicas unavailable")
                    return JSONResponse(
                        {"error": {"type": "server_error", "message": "all replicas unavailable"}},
                        status_code=503
                    )
        except Exception as e:
            logger.error(f"[{user}] Unexpected Error: {e}")
            error_response = {
                "type": "error",
                "error": {
                    "type": "api_error",
                    "message": str(e)
                }
            }
            return JSONResponse(error_response, status_code=500)

    # Responses requests bypass the model adapters, so apply their configured
    # output budget here before forwarding to vLLM.
    if request.method == "POST" and path.strip("/") == "v1/responses" and isinstance(body, dict):
        inference_config = config.get("inference", {})
        default_limit = inference_config.get("default_max_tokens")
        maximum_limit = inference_config.get("max_output_tokens")
        limit = body.get("max_output_tokens")
        if limit is not None and (not isinstance(limit, int) or isinstance(limit, bool) or limit <= 0):
            return JSONResponse(
                {"error": {"message": "max_output_tokens must be a positive integer", "type": "invalid_request_error"}},
                status_code=400,
            )
        if limit is None and isinstance(default_limit, int) and not isinstance(default_limit, bool) and default_limit > 0:
            limit = default_limit
        if isinstance(limit, int) and not isinstance(limit, bool) and limit > 0:
            if isinstance(maximum_limit, int) and not isinstance(maximum_limit, bool) and maximum_limit > 0:
                limit = min(limit, maximum_limit)
            body["max_output_tokens"] = limit
            body_bytes = json.dumps(body).encode("utf-8")

    # Direct passthrough
    target_url = f"{REPLICAS[replica_idx]}/{path}"
    headers = dict(request.headers)
    headers.pop("host", None)
    headers.pop("content-length", None)

    try:
        response = await client.request(
            method=request.method,
            url=target_url,
            headers=headers,
            content=body_bytes,
            params=request.query_params,
            timeout=None
        )
        return StreamingResponse(
            iter([response.content]),
            status_code=response.status_code,
            headers=dict(response.headers)
        )
    except Exception as e:
        logger.error(f"[{user}] Passthrough Error: {e}")
        return JSONResponse({"error": f"Passthrough Error: {str(e)}"}, status_code=502)

if __name__ == "__main__":
    port = config["cluster"]["gateway_port"]
    logger.info(f"Nemo-Gateway ACTIVE on port {port}")
    # cluster.gateway_workers > 1 runs that many gateway processes behind one port (default 1 = unchanged).
    # Per-process state (model cache, round-robin cursors) is independent; replicas stay evenly loaded.
    workers = int(config["cluster"].get("gateway_workers", 1))
    if workers > 1:
        uvicorn.run("llm_adapter.gateway.server:app", host="0.0.0.0", port=port, workers=workers, log_level="warning")
    else:
        uvicorn.run(app, host="0.0.0.0", port=port, log_level="warning")
