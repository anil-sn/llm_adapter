#!/usr/bin/env python3
"""
Karpo Decision - Throughput Benchmark

Measures decisions/second across different batch sizes and performance modes.

Usage:
    python benchmark_throughput.py --model karpo-decision-12B --mode ultra
"""

import argparse
import asyncio
import httpx
import time
import statistics
from typing import List, Dict
import json


SAMPLE_DECISIONS = [
    {
        "state": "Order #1182: Customer bought blender 45 days ago, wants return. Policy: 30-day returns.",
        "questions": {
            "eligible": {"type": "noul", "instructions": "Is return eligible?"},
            "action": {"type": "choice", "instructions": "What action?",
                      "criteria": {"refund": "Refund", "decline": "Decline", "escalate": "Escalate"}}
        }
    },
    {
        "state": "Transaction $4,250 from Nigeria at 3AM, user normally spends $50-200 in US.",
        "questions": {
            "fraud": {"type": "noul", "instructions": "Is this transaction fraudulent?"},
            "risk_score": {"type": "number", "instructions": "Risk score 0-100"}
        }
    },
    {
        "state": "Product review: 'This is the WORST product ever!!! Total garbage!!!'",
        "questions": {
            "sentiment": {"type": "choice", "instructions": "Review sentiment?",
                         "criteria": {"positive": "+", "neutral": "~", "negative": "-"}},
            "violates_policy": {"type": "noul", "instructions": "Violates content policy?"}
        }
    },
    {
        "state": "Support ticket: 'My package hasn't arrived in 3 weeks. Order #9876. Very frustrated.'",
        "questions": {
            "urgency": {"type": "choice", "instructions": "Ticket urgency?",
                       "criteria": {"high": "High", "medium": "Med", "low": "Low"}},
            "category": {"type": "text", "instructions": "Issue category?"}
        }
    },
]


async def send_decision(client: httpx.AsyncClient, url: str, decision: Dict) -> float:
    """Send single decision request, return latency in ms."""
    start = time.perf_counter()
    response = await client.post(url, json=decision, timeout=30.0)
    latency = (time.perf_counter() - start) * 1000

    if response.status_code != 200:
        raise Exception(f"Request failed: {response.status_code}")

    return latency


async def benchmark_batch(
    url: str,
    batch_size: int,
    num_batches: int
) -> Dict:
    """Run throughput benchmark."""

    print(f"\n{'='*60}")
    print(f"Benchmark: batch_size={batch_size}, batches={num_batches}")
    print(f"{'='*60}")

    async with httpx.AsyncClient() as client:
        total_requests = 0
        latencies = []

        start_time = time.perf_counter()

        for batch_idx in range(num_batches):
            # Create batch of diverse decisions
            batch = [
                SAMPLE_DECISIONS[i % len(SAMPLE_DECISIONS)]
                for i in range(batch_size)
            ]

            # Send batch concurrently
            tasks = [send_decision(client, url, dec) for dec in batch]
            batch_latencies = await asyncio.gather(*tasks)

            latencies.extend(batch_latencies)
            total_requests += batch_size

            # Progress
            if (batch_idx + 1) % 10 == 0:
                elapsed = time.perf_counter() - start_time
                rate = total_requests / elapsed
                print(f"  Batch {batch_idx+1}/{num_batches}: {rate:.1f} dec/s")

        total_time = time.perf_counter() - start_time

    # Calculate stats
    throughput = total_requests / total_time

    stats = {
        "batch_size": batch_size,
        "total_requests": total_requests,
        "total_time_s": total_time,
        "throughput_per_sec": throughput,
        "latency_p50_ms": statistics.median(latencies),
        "latency_p90_ms": statistics.quantiles(latencies, n=10)[8],
        "latency_p99_ms": statistics.quantiles(latencies, n=100)[98],
        "latency_mean_ms": statistics.mean(latencies),
    }

    return stats


def print_results(results: List[Dict]):
    """Print benchmark results table."""

    print(f"\n{'='*80}")
    print("BENCHMARK RESULTS")
    print(f"{'='*80}")
    print(f"{'Batch':>8} {'Requests':>10} {'Time(s)':>10} {'Dec/s':>10} "
          f"{'p50':>8} {'p90':>8} {'p99':>8} {'mean':>8}")
    print(f"{'-'*80}")

    for r in results:
        print(f"{r['batch_size']:>8} {r['total_requests']:>10} "
              f"{r['total_time_s']:>10.2f} {r['throughput_per_sec']:>10.1f} "
              f"{r['latency_p50_ms']:>8.1f} {r['latency_p90_ms']:>8.1f} "
              f"{r['latency_p99_ms']:>8.1f} {r['latency_mean_ms']:>8.1f}")

    print(f"{'='*80}\n")

    # Find sweet spot
    best = max(results, key=lambda x: x['throughput_per_sec'])
    print(f"🏆 Best throughput: {best['throughput_per_sec']:.1f} dec/s @ batch={best['batch_size']}")
    print(f"   Latency: p50={best['latency_p50_ms']:.1f}ms, p99={best['latency_p99_ms']:.1f}ms")


async def main():
    parser = argparse.ArgumentParser(description="Karpo throughput benchmark")
    parser.add_argument("--url", default="http://localhost:18440/v1/systemone",
                       help="Karpo server URL")
    parser.add_argument("--batch-sizes", default="1,8,16,32,64",
                       help="Comma-separated batch sizes to test")
    parser.add_argument("--batches-per-size", type=int, default=20,
                       help="Number of batches per batch size")
    parser.add_argument("--output", help="Save results to JSON file")

    args = parser.parse_args()

    batch_sizes = [int(x) for x in args.batch_sizes.split(",")]

    print(f"\n🚀 Karpo Throughput Benchmark")
    print(f"Server: {args.url}")
    print(f"Batch sizes: {batch_sizes}")
    print(f"Batches per size: {args.batches_per_size}")

    # Warmup
    print("\n🔥 Warming up (compiling kernels)...")
    async with httpx.AsyncClient() as client:
        await send_decision(client, args.url, SAMPLE_DECISIONS[0])
    print("✓ Warmup complete")

    # Run benchmarks
    results = []
    for batch_size in batch_sizes:
        stats = await benchmark_batch(
            args.url,
            batch_size,
            args.batches_per_size
        )
        results.append(stats)

    # Print results
    print_results(results)

    # Save to file
    if args.output:
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"💾 Results saved to {args.output}")


if __name__ == "__main__":
    asyncio.run(main())
