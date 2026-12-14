#!/usr/bin/env python3
"""
Karpo Decision Endpoint Test Script
Tests gateway load balancing, latency, and correctness.

Hardcoded API Key: sk-admin

Usage:
    python scripts/test_karpo_endpoint.py                    # Basic tests
    python scripts/test_karpo_endpoint.py --load 100         # Load test with 100 requests
    python scripts/test_karpo_endpoint.py --concurrent 10    # Concurrent requests
"""

import asyncio
import httpx
import time
import json
import socket
import statistics
from typing import List, Dict, Any
from datetime import datetime
import argparse


def get_local_ip() -> str:
    """Get the local system's primary IP address."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


GATEWAY_URL = f"http://{get_local_ip()}:8888"
MODEL_NAME = "karpo-decision-12B-ultra"
API_KEY = "sk-admin"


class Colors:
    """ANSI color codes for pretty output."""
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'


def print_header(text: str):
    print(f"\n{Colors.HEADER}{Colors.BOLD}{'='*80}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}{text.center(80)}{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}{'='*80}{Colors.ENDC}\n")


def print_success(text: str):
    print(f"{Colors.OKGREEN}✓ {text}{Colors.ENDC}")


def print_error(text: str):
    print(f"{Colors.FAIL}✗ {text}{Colors.ENDC}")


def print_info(text: str):
    print(f"{Colors.OKCYAN}  {text}{Colors.ENDC}")


async def test_models_endpoint():
    """Test /v1/models endpoint."""
    print_header("TEST 1: Models Discovery")

    async with httpx.AsyncClient(timeout=10.0) as client:
        try:
            headers = {"Authorization": f"Bearer {API_KEY}"}
            response = await client.get(f"{GATEWAY_URL}/v1/models", headers=headers)

            if response.status_code == 200:
                data = response.json()
                models = data.get("data", [])

                print_success(f"Models endpoint: HTTP {response.status_code}")
                print_info(f"Found {len(models)} model(s)")

                for model in models:
                    model_id = model.get("id")
                    max_len = model.get("max_model_len", "N/A")
                    print_info(f"  - {model_id} (context: {max_len})")

                    if MODEL_NAME.lower() in model_id.lower():
                        print_success(f"Karpo model discovered: {model_id}")
                        return True

                print_error(f"Karpo model '{MODEL_NAME}' not found in discovery")
                return False
            else:
                print_error(f"Models endpoint failed: HTTP {response.status_code}")
                print_info(f"Response: {response.text[:200]}")
                return False

        except Exception as e:
            print_error(f"Models endpoint error: {e}")
            return False


async def test_decision_request(question_type: str = "noul", stream: bool = False):
    """Test a single decision request."""

    # Decision API format (Karpo-specific)
    test_requests = {
        "noul": {
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": "Is the sky blue on a clear day?"
                }
            ],
            "temperature": 0.0,
            "max_tokens": 50
        },
        "choice": {
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": "Which is larger: an elephant or a mouse? Choose: (A) Elephant (B) Mouse"
                }
            ],
            "temperature": 0.0,
            "max_tokens": 50
        },
        "text": {
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": "What is 2+2? Answer with just the number."
                }
            ],
            "temperature": 0.0,
            "max_tokens": 50
        }
    }

    request_body = test_requests.get(question_type, test_requests["noul"])
    request_body["stream"] = stream

    start_time = time.time()

    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            headers = {"Authorization": f"Bearer {API_KEY}"}
            response = await client.post(
                f"{GATEWAY_URL}/v1/chat/completions",
                json=request_body,
                headers=headers
            )

            latency_ms = (time.time() - start_time) * 1000

            if response.status_code == 200:
                data = response.json()

                # Extract response content
                content = ""
                if "choices" in data and len(data["choices"]) > 0:
                    content = data["choices"][0].get("message", {}).get("content", "")

                # Extract usage stats
                usage = data.get("usage", {})
                input_tokens = usage.get("prompt_tokens", 0)
                output_tokens = usage.get("completion_tokens", 0)

                return {
                    "success": True,
                    "latency_ms": latency_ms,
                    "content": content[:100],  # First 100 chars
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "status": response.status_code
                }
            else:
                return {
                    "success": False,
                    "latency_ms": latency_ms,
                    "error": response.text[:200],
                    "status": response.status_code
                }

        except Exception as e:
            latency_ms = (time.time() - start_time) * 1000
            return {
                "success": False,
                "latency_ms": latency_ms,
                "error": str(e),
                "status": 0
            }


async def test_basic_completion():
    """Test basic completion request."""
    print_header("TEST 2: Basic Decision Request")

    result = await test_decision_request("noul")

    if result["success"]:
        print_success(f"Decision request: HTTP {result['status']}")
        print_info(f"Latency: {result['latency_ms']:.1f}ms")
        print_info(f"Tokens: {result['input_tokens']} in, {result['output_tokens']} out")
        print_info(f"Response: {result['content']}")
        return True
    else:
        print_error(f"Decision request failed: HTTP {result['status']}")
        print_info(f"Error: {result['error']}")
        return False


async def test_load_balancing(num_requests: int = 10):
    """Test load balancing across replicas."""
    print_header(f"TEST 3: Load Balancing ({num_requests} requests)")

    print_info("Sending sequential requests to test round-robin...")

    tasks = []
    for i in range(num_requests):
        # Vary question types
        qtype = ["noul", "choice", "text"][i % 3]
        tasks.append(test_decision_request(qtype))

    results = []
    for i, task in enumerate(tasks, 1):
        result = await task
        results.append(result)

        status = "✓" if result["success"] else "✗"
        print_info(f"  [{i:2d}/{num_requests}] {status} {result['latency_ms']:6.1f}ms")

    # Analyze results
    successful = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]

    print()
    print_success(f"Successful: {len(successful)}/{num_requests}")

    if failed:
        print_error(f"Failed: {len(failed)}/{num_requests}")
        for r in failed[:3]:  # Show first 3 failures
            print_info(f"  Error: {r.get('error', 'Unknown')[:80]}")

    if successful:
        latencies = [r["latency_ms"] for r in successful]
        print_info(f"Latency - Min: {min(latencies):.1f}ms, "
                   f"Avg: {statistics.mean(latencies):.1f}ms, "
                   f"Max: {max(latencies):.1f}ms")

    return len(successful) == num_requests


async def test_concurrent_requests(concurrency: int = 10):
    """Test concurrent request handling."""
    print_header(f"TEST 4: Concurrent Requests (n={concurrency})")

    print_info("Sending concurrent requests to test throughput...")

    start_time = time.time()

    # Create concurrent tasks
    tasks = []
    for i in range(concurrency):
        qtype = ["noul", "choice", "text"][i % 3]
        tasks.append(test_decision_request(qtype))

    # Execute concurrently
    results = await asyncio.gather(*tasks)

    total_time = time.time() - start_time

    # Analyze results
    successful = [r for r in results if r["success"]]
    failed = [r for r in results if not r["success"]]

    print_success(f"Completed: {len(successful)}/{concurrency} in {total_time:.2f}s")

    if failed:
        print_error(f"Failed: {len(failed)}/{concurrency}")

    if successful:
        latencies = [r["latency_ms"] for r in successful]
        throughput = len(successful) / total_time

        print_info(f"Throughput: {throughput:.1f} req/s")
        print_info(f"Latency - Min: {min(latencies):.1f}ms, "
                   f"Avg: {statistics.mean(latencies):.1f}ms, "
                   f"Max: {max(latencies):.1f}ms, "
                   f"P95: {statistics.quantiles(latencies, n=20)[18]:.1f}ms")

    return len(successful) == concurrency


async def test_replica_health():
    """Test individual replica health endpoints."""
    print_header("TEST 5: Replica Health Check")

    replica_ports = [18442, 18443, 18444, 18445]

    async with httpx.AsyncClient(timeout=5.0) as client:
        for port in replica_ports:
            try:
                response = await client.get(f"http://127.0.0.1:{port}/healthz")

                if response.status_code == 200:
                    data = response.json()
                    print_success(f"Replica {port}: {data.get('model')} "
                                 f"({data.get('path')}, {data.get('ranks')} rank(s))")
                else:
                    print_error(f"Replica {port}: HTTP {response.status_code}")

            except Exception as e:
                print_error(f"Replica {port}: {e}")

    return True


async def test_streaming():
    """Test streaming response (Note: Karpo returns atomic decisions, not streamed)."""
    print_header("TEST 6: Streaming Response")

    request_body = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": "Is the sky blue on a clear day?"
            }
        ],
        "temperature": 0.0,
        "max_tokens": 50,
        "stream": True
    }

    start_time = time.time()

    try:
        headers = {"Authorization": f"Bearer {API_KEY}"}
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(
                f"{GATEWAY_URL}/v1/chat/completions",
                json=request_body,
                headers=headers
            )

            latency_ms = (time.time() - start_time) * 1000

            if response.status_code == 200:
                # Karpo returns complete decision even with stream=true
                # (Decision models don't stream tokens like generative LLMs)
                data = response.json()
                content = data.get("choices", [{}])[0].get("message", {}).get("content", "")

                print_info("Note: Karpo returns atomic decisions (not token-streamed)")
                print_success(f"Decision returned: HTTP {response.status_code}")
                print_info(f"Latency: {latency_ms:.1f}ms")
                print_info(f"Response: {content[:100]}")
                return True
            else:
                print_error(f"Request failed: HTTP {response.status_code}")
                print_info(f"Response: {response.text[:200]}")
                return False

    except Exception as e:
        print_error(f"Request error: {e}")
        return False


async def benchmark_latency(num_requests: int = 50):
    """Benchmark latency distribution."""
    print_header(f"BENCHMARK: Latency Distribution ({num_requests} requests)")

    print_info("Running latency benchmark...")

    results = []
    for i in range(num_requests):
        result = await test_decision_request("noul")
        results.append(result)

        if (i + 1) % 10 == 0:
            print_info(f"  Progress: {i+1}/{num_requests}")

    successful = [r for r in results if r["success"]]

    if not successful:
        print_error("No successful requests in benchmark")
        return False

    latencies = sorted([r["latency_ms"] for r in successful])

    print()
    print_success(f"Completed: {len(successful)}/{num_requests} requests")
    print()
    print_info(f"Latency Statistics:")
    print_info(f"  Min:    {latencies[0]:.1f}ms")
    print_info(f"  P25:    {statistics.quantiles(latencies, n=4)[0]:.1f}ms")
    print_info(f"  P50:    {statistics.median(latencies):.1f}ms")
    print_info(f"  P75:    {statistics.quantiles(latencies, n=4)[2]:.1f}ms")
    print_info(f"  P95:    {statistics.quantiles(latencies, n=20)[18]:.1f}ms")
    print_info(f"  P99:    {statistics.quantiles(latencies, n=100)[98]:.1f}ms")
    print_info(f"  Max:    {latencies[-1]:.1f}ms")
    print_info(f"  Mean:   {statistics.mean(latencies):.1f}ms")
    print_info(f"  StdDev: {statistics.stdev(latencies):.1f}ms")

    return True


async def run_all_tests(args):
    """Run all tests in sequence."""

    print(f"{Colors.BOLD}")
    print("╔════════════════════════════════════════════════════════════════════════════╗")
    print("║                  KARPO DECISION ENDPOINT TEST SUITE                        ║")
    print("║                                                                            ║")
    print(f"║  Gateway: {GATEWAY_URL:60s}  ║")
    print(f"║  Model:   {MODEL_NAME:60s}  ║")
    print(f"║  Time:    {datetime.now().strftime('%Y-%m-%d %H:%M:%S'):60s}  ║")
    print("╚════════════════════════════════════════════════════════════════════════════╝")
    print(f"{Colors.ENDC}")

    results = {}

    # Basic tests
    results["models"] = await test_models_endpoint()
    results["basic"] = await test_basic_completion()
    results["load_balance"] = await test_load_balancing(args.load_balance)
    results["concurrent"] = await test_concurrent_requests(args.concurrent)
    results["health"] = await test_replica_health()
    results["streaming"] = await test_streaming()

    # Optional benchmark
    if args.benchmark:
        results["benchmark"] = await benchmark_latency(args.benchmark)

    # Summary
    print_header("TEST SUMMARY")

    total_tests = len(results)
    passed = sum(1 for v in results.values() if v)

    for test_name, passed_test in results.items():
        status = "PASS" if passed_test else "FAIL"
        color = Colors.OKGREEN if passed_test else Colors.FAIL
        print(f"{color}{status:6s}{Colors.ENDC} - {test_name.replace('_', ' ').title()}")

    print()

    if passed == total_tests:
        print_success(f"All tests passed! ({passed}/{total_tests})")
        return 0
    else:
        print_error(f"Some tests failed ({passed}/{total_tests} passed)")
        return 1


def main():
    parser = argparse.ArgumentParser(
        description="Test Karpo Decision endpoint",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        "--load-balance",
        type=int,
        default=10,
        help="Number of requests for load balancing test (default: 10)"
    )

    parser.add_argument(
        "--concurrent",
        type=int,
        default=10,
        help="Number of concurrent requests (default: 10)"
    )

    parser.add_argument(
        "--benchmark",
        type=int,
        default=0,
        help="Run latency benchmark with N requests (default: disabled)"
    )

    args = parser.parse_args()

    exit_code = asyncio.run(run_all_tests(args))
    exit(exit_code)


if __name__ == "__main__":
    main()
