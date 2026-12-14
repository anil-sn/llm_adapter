#!/usr/bin/env python3
"""Benchmark a System One decision model (d1-Omni-2B).

    uv run python scripts/benchmark_decision.py

With no arguments it benchmarks the served stack end to end: the gateway URL, model name, API key and
load shape are learned from the project config (LLM_CONFIG), the gateway's /v1/models and
config/api_keys.yaml. Override any of them with flags.

Other modes:
    --direct-ports 18450,18451,...   replicas directly (/v1/systemone), no gateway
    --gpus 0,1,2,3 --batch 32        in-process, one model replica per GPU (no server needed)
"""

import argparse
import asyncio
import json
import multiprocessing as mp
import os
import sys
import time

TEXT = "I was charged twice and my parcel never arrived. Please refund one charge."
QUESTIONS = {
    "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
    "team": {
        "type": "choice",
        "instructions": "Which team should handle this?",
        "criteria": {"billing": "Charges, refunds, invoices", "shipping": "Delivery and parcels",
                     "technical": "App or site faults"},
    },
}
BEEPS = {"beeps": {"type": "number", "instructions": "How many beeps are there?", "range": [0, 10], "step": 1}}


def worker(gpu: int, args, queue) -> None:
    import numpy as np
    import torch
    from transformers import AutoModel

    dev = f"cuda:{gpu}"
    model = AutoModel.from_pretrained(args.model, trust_remote_code=True, dtype=torch.bfloat16).to(dev)

    rate = 16000
    clip = np.random.default_rng(0).normal(0, 0.003, 4 * rate).astype(np.float32)
    for start in (0.5, 1.5, 2.5):
        clip[int(start * rate):int(start * rate) + 3200] += 0.3 * np.sin(2 * np.pi * 880 * np.arange(3200) / rate)
    text = model.system_one(TEXT, QUESTIONS)["answers"]
    audio = model.system_one(None, BEEPS, media=[{"type": "audio", "audio": clip, "sampling_rate": rate}])["answers"]

    if args.compile:
        model.compile()
    reqs = [(TEXT, QUESTIONS)] * args.batch
    for _ in range(args.warmup):
        model.system_one_batch(reqs)
    torch.cuda.synchronize(dev)
    lat = []
    t0 = time.perf_counter()
    for _ in range(args.iters):
        t = time.perf_counter()
        model.system_one_batch(reqs)
        torch.cuda.synchronize(dev)
        lat.append((time.perf_counter() - t) * 1000)
    elapsed = time.perf_counter() - t0
    lat.sort()
    queue.put({"gpu": gpu, "text": text, "audio": audio, "p50_ms": lat[len(lat) // 2],
               "p99_ms": lat[max(0, int(len(lat) * 0.99) - 1)], "decisions": args.iters * args.batch,
               "elapsed": elapsed})


def _http_client(args, idx: int, queue) -> None:
    """One load-generating process: concurrent POSTs, gateway (/v1/decisions) or direct replicas (/v1/systemone)."""
    import httpx

    if args.direct_ports:
        ports = [int(x) for x in args.direct_ports.split(",")]
        url = f"http://127.0.0.1:{ports[idx % len(ports)]}/v1/systemone"
        body = {"state": TEXT, "questions": QUESTIONS}
        headers = {}
    else:
        url = f"{args.url.rstrip('/')}/v1/decisions"
        body = {
            "model": args.model_name, "input": TEXT,
            "questions": [
                {"name": "refund", "type": "predicate", "predicate": "Is the customer asking for a refund?"},
                {"name": "team", "type": "choice", "question": "Which team should handle this?",
                 "choices": [{"value": "billing"}, {"value": "shipping"}, {"value": "technical"}]},
            ],
        }
        headers = {"Authorization": f"Bearer {args.api_key or os.environ.get('BENCH_API_KEY')}",
                   "X-User-Name": "benchmark"}
    lat: list[float] = []
    errors = 0
    codes: dict = {}

    async def go() -> float:
        nonlocal errors
        limits = httpx.Limits(max_connections=args.concurrency)
        async with httpx.AsyncClient(headers=headers, limits=limits, timeout=120) as c:
            sem = asyncio.Semaphore(args.concurrency)

            async def one(record: bool) -> None:
                nonlocal errors
                async with sem:
                    t = time.perf_counter()
                    try:
                        code = (await c.post(url, json=body)).status_code
                        ok = code == 200
                    except httpx.HTTPError as e:
                        code, ok = type(e).__name__, False
                    if not ok and record:
                        codes[code] = codes.get(code, 0) + 1
                    if not record:
                        return
                    if ok:
                        lat.append((time.perf_counter() - t) * 1000)
                    else:
                        errors += 1

            await asyncio.gather(*(one(False) for _ in range(args.warmup)))
            t0 = time.perf_counter()
            await asyncio.gather(*(one(True) for _ in range(args.requests)))
            return time.perf_counter() - t0

    elapsed = asyncio.run(go())
    queue.put({"lat": lat, "errors": errors, "elapsed": elapsed, "codes": codes})


def run_http(args) -> int:
    if not args.direct_ports and not (args.api_key or os.environ.get("BENCH_API_KEY")):
        print("gateway mode needs --api-key or BENCH_API_KEY", file=sys.stderr)
        return 2
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    procs = [ctx.Process(target=_http_client, args=(args, i, queue)) for i in range(args.clients)]
    for pr in procs:
        pr.start()
    results = [queue.get() for _ in procs]
    for pr in procs:
        pr.join()
    lat = sorted(x for r in results for x in r["lat"])
    errors = sum(r["errors"] for r in results)
    if not lat:
        print(f"FAILED: all requests errored ({errors})", file=sys.stderr)
        return 1
    wall = max(r["elapsed"] for r in results)
    if errors:
        merged: dict = {}
        for r in results:
            for k, v in r["codes"].items():
                merged[k] = merged.get(k, 0) + v
        print(f"error breakdown: {merged}")
    print(f"HTTP clients={args.clients} concurrency={args.concurrency} ok={len(lat)} errors={errors} "
          f"p50={lat[len(lat) // 2]:.1f}ms p99={lat[max(0, int(len(lat) * 0.99) - 1)]:.1f}ms "
          f"decisions/s={len(lat) / wall:.0f}")
    return 0 if errors == 0 else 1


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def discover(args) -> None:
    """Fill every unset served-mode option from the running stack's config."""
    import logging

    import httpx
    import yaml

    logging.disable(logging.CRITICAL)
    cfg = {}
    try:
        from pathlib import Path

        from llm_adapter.utils.config_loader import load_config

        cfg = load_config(project_root=Path(PROJECT_ROOT), validate=False)
    except BaseException as e:  # config loader may sys.exit on a bad LLM_CONFIG
        print(f"[discover] config not loaded ({e}); using defaults", file=sys.stderr)
    finally:
        logging.disable(logging.NOTSET)

    if not args.url:
        args.url = f"http://127.0.0.1:{cfg.get('cluster', {}).get('gateway_port', 8888)}"
    if not args.api_key:
        args.api_key = os.environ.get("BENCH_API_KEY")
    if not args.api_key:
        try:
            with open(os.path.join(PROJECT_ROOT, "config", "api_keys.yaml")) as f:
                keys = (yaml.safe_load(f) or {}).get("api_keys") or {}
            args.api_key = next(iter(keys), None)
        except OSError:
            pass
    if not args.model_name:
        try:
            r = httpx.get(f"{args.url}/v1/models", timeout=5,
                          headers={"Authorization": f"Bearer {args.api_key}", "X-User-Name": "benchmark"})
            r.raise_for_status()
            args.model_name = r.json()["data"][0]["id"]
        except (httpx.HTTPError, KeyError, IndexError, ValueError):
            args.model_name = cfg.get("model", {}).get("served_model_name", "d1-omni-2b")
    if args.clients is None:
        args.clients = max(16, 2 * int(cfg.get("replicas", {}).get("count", 1)))
    print(f"[discover] url={args.url} model={args.model_name} clients={args.clients} "
          f"concurrency={args.concurrency} requests/client={args.requests}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="LiquidAI/d1-Omni-2B")
    p.add_argument("--gpus", help="in-process mode: comma-separated GPU ids, one replica each")
    p.add_argument("--batch", type=int, default=1, help="requests per system_one_batch call")
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--compile", action="store_true", help="torch.compile the model (in-process mode)")
    p.add_argument("--direct-ports", help="comma-separated replica ports: bypass the gateway (/v1/systemone)")
    p.add_argument("--clients", type=int, help="load-generator processes (default: 2 x replica count)")
    p.add_argument("--url", help="gateway URL (default: http://127.0.0.1:<cluster.gateway_port>)")
    p.add_argument("--api-key", help="gateway API key (or BENCH_API_KEY)")
    p.add_argument("--model-name", help="served model name (default: first model from the gateway)")
    p.add_argument("--concurrency", type=int, default=64, help="in-flight requests (HTTP mode)")
    p.add_argument("--requests", type=int, default=4000, help="requests per client (HTTP mode)")
    args = p.parse_args()
    if not args.gpus:
        if args.concurrency < 1 or args.requests < 1 or (args.clients is not None and args.clients < 1):
            p.error("--concurrency, --requests and --clients must be >= 1")
        if args.direct_ports:
            args.clients = args.clients or 2 * len(args.direct_ports.split(","))
        else:
            discover(args)
        return run_http(args)
    if args.batch < 1 or args.iters < 1:
        p.error("--batch and --iters must be >= 1")
    try:
        gpus = [int(g) for g in args.gpus.split(",")]
    except ValueError:
        p.error("--gpus must be comma-separated integers")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    procs = [ctx.Process(target=worker, args=(g, args, queue)) for g in gpus]
    for pr in procs:
        pr.start()
    results = []
    while len(results) < len(procs):
        try:
            results.append(queue.get(timeout=5))
        except Exception:
            if not any(pr.is_alive() for pr in procs):
                break
    for pr in procs:
        pr.join()
    if len(results) != len(procs):
        print(f"FAILED: {len(results)}/{len(procs)} workers reported", file=sys.stderr)
        return 1

    for r in sorted(results, key=lambda r: r["gpu"]):
        print(f"gpu{r['gpu']} p50={r['p50_ms']:.1f}ms p99={r['p99_ms']:.1f}ms "
              f"decisions/s={r['decisions'] / r['elapsed']:.0f}")
    print("text answers :", json.dumps(results[0]["text"]))
    print("audio answers:", json.dumps(results[0]["audio"]))
    wall = max(r["elapsed"] for r in results)
    total = sum(r["decisions"] for r in results)
    print(f"AGGREGATE gpus={len(gpus)} batch={args.batch} decisions/s={total / wall:.0f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
