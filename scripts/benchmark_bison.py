#!/usr/bin/env python3
"""Benchmark bison-1 decision endpoint."""
import asyncio
import httpx
import time
import socket
import statistics
from dataclasses import dataclass
from typing import List


def get_local_ip() -> str:
    """Get the local system's primary IP address."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"

@dataclass
class BenchmarkResult:
    total_requests: int
    successful: int
    failed: int
    duration: float
    latencies: List[float]

    @property
    def rps(self) -> float:
        return self.successful / self.duration if self.duration > 0 else 0

    @property
    def p50(self) -> float:
        return statistics.median(self.latencies) if self.latencies else 0

    @property
    def p95(self) -> float:
        if not self.latencies:
            return 0
        sorted_lat = sorted(self.latencies)
        idx = int(len(sorted_lat) * 0.95)
        return sorted_lat[idx]

    @property
    def p99(self) -> float:
        if not self.latencies:
            return 0
        sorted_lat = sorted(self.latencies)
        idx = int(len(sorted_lat) * 0.99)
        return sorted_lat[idx]

ENDPOINT = f"http://{get_local_ip()}:8888/v1/systemone"
HEADERS = {
    "Content-Type": "application/json",
    "Authorization": "Bearer sk-admin"
}

PAYLOAD = {
    "model": "bison-1",
    "state": "Customer reports app crashing on login after iOS 18 update. Happening on iPhone 15 Pro. Tried reinstall, still broken.",
    "questions": {
        "bug_type": {
            "type": "choice",
            "instructions": "What type of issue is this?",
            "criteria": {
                "authentication": "Login/session issues",
                "compatibility": "Platform/OS version issues",
                "crash": "App crashes or hangs",
                "data": "Data sync or corruption"
            }
        },
        "severity": {
            "type": "score",
            "instructions": "How severe is this issue?",
            "criteria": ["Minor", "Moderate", "Major", "Critical"]
        },
        "needs_escalation": {
            "type": "noul",
            "instructions": "Should this be escalated immediately?"
        }
    }
}

async def make_request(client: httpx.AsyncClient, sem: asyncio.Semaphore) -> tuple[bool, float]:
    """Make single request, return (success, latency_ms)."""
    async with sem:
        start = time.perf_counter()
        try:
            resp = await client.post(ENDPOINT, json=PAYLOAD, headers=HEADERS, timeout=30.0)
            latency = (time.perf_counter() - start) * 1000
            return (resp.status_code == 200, latency)
        except Exception as e:
            latency = (time.perf_counter() - start) * 1000
            return (False, latency)

async def benchmark(total_requests: int, concurrency: int) -> BenchmarkResult:
    """Run benchmark with given concurrency."""
    sem = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=concurrency*2)) as client:
        start_time = time.perf_counter()
        tasks = [make_request(client, sem) for _ in range(total_requests)]
        results = await asyncio.gather(*tasks)
        duration = time.perf_counter() - start_time

    successful = sum(1 for ok, _ in results if ok)
    failed = sum(1 for ok, _ in results if not ok)
    latencies = [lat for _, lat in results]

    return BenchmarkResult(
        total_requests=total_requests,
        successful=successful,
        failed=failed,
        duration=duration,
        latencies=latencies
    )

async def main():
    print("🔥 bison-1 Decision Endpoint Benchmark\n")
    print(f"Endpoint: {ENDPOINT}")
    print(f"Payload: {len(PAYLOAD['questions'])} questions\n")

    # Warmup
    print("Warming up...")
    await benchmark(5, 1)
    print("✓ Warmup complete\n")

    # Progressive load test
    configs = [
        (50, 1),     # Sequential baseline
        (100, 4),    # Light load
        (200, 8),    # Medium load
        (400, 16),   # Heavy load
        (800, 32),   # Stress test (matches max_num_seqs: 32)
        (1000, 64),  # Burst test
    ]

    print(f"{'Requests':<10} {'Concur':<8} {'RPS':<10} {'P50 ms':<10} {'P95 ms':<10} {'P99 ms':<10} {'Errors':<8}")
    print("-" * 76)

    for total, concurrency in configs:
        result = await benchmark(total, concurrency)
        print(f"{total:<10} {concurrency:<8} {result.rps:<10.2f} {result.p50:<10.1f} {result.p95:<10.1f} {result.p99:<10.1f} {result.failed:<8}")
        await asyncio.sleep(2)  # Cool down between tests

if __name__ == "__main__":
    asyncio.run(main())
