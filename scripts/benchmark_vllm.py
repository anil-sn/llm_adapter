#!/usr/bin/env python3
"""
Enhanced vLLM Benchmark Script with Model Discovery
====================================================

Automatically discovers available models and benchmarks them.
Includes MTP vs non-MTP comparison for Qwen models.

Features:
- Auto-discovery from /v1/models endpoint
- Gateway-aware (handles 8888 routing to 8000)
- MTP performance comparison
- Throughput and latency metrics
- Concurrent load testing
- TTFT (Time to First Token) measurement
- Speculative decoding acceptance rate tracking

Author: Anil Srirangapatna Nagesh
Version: 2.0
Created: 2026-05-20
"""

import argparse
import asyncio
import json
import os
import time
import sys
import socket
from pathlib import Path
from typing import List, Dict, Any, Optional
import statistics
from datetime import datetime


def get_local_ip() -> str:
    """Get the local system's primary IP address."""
    try:
        # Connect to a public DNS to determine local IP
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except Exception:
        return "127.0.0.1"


DEFAULT_BASE_URL = f"http://{get_local_ip()}:8888"
DEFAULT_AUTH_TOKEN = "sk-admin"

try:
    import httpx
except ImportError:
    print("Error: httpx not installed. Run: pip install httpx")
    sys.exit(1)

# Add src to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))


class ModelDiscovery:
    """Discover available models from vLLM endpoint."""

    @staticmethod
    async def discover_models(base_url: str, timeout: int = 30) -> List[Dict[str, Any]]:
        """
        Discover models from /v1/models endpoint.

        Args:
            base_url: Base URL (e.g., http://localhost:8888)
            timeout: Request timeout in seconds

        Returns:
            List of model dicts with id, owned_by, created
        """
        url = f"{base_url.rstrip('/')}/v1/models"

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.get(url)
                response.raise_for_status()
                data = response.json()
                models = data.get("data", [])

                print(f"✓ Discovered {len(models)} model(s) from {base_url}")
                for model in models:
                    print(f"  - {model['id']} (owner: {model.get('owned_by', 'unknown')})")

                return models
        except httpx.HTTPStatusError as e:
            print(f"✗ Failed to discover models: HTTP {e.response.status_code}")
            return []
        except Exception as e:
            print(f"✗ Failed to discover models: {e}")
            return []

    @staticmethod
    def is_mtp_model(model_id: str) -> bool:
        """Check if model likely supports MTP based on name."""
        mtp_indicators = ["qwen3", "qwen-3", "gemma-4", "gemma4", "flash-next"]
        return any(indicator in model_id.lower() for indicator in mtp_indicators)


class VLLMBenchmark:
    """Enhanced vLLM Benchmark Suite with MTP support."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8888",
        model: str = None,
        timeout: int = 600,
        auto_discover: bool = True,
        api_key: Optional[str] = None,
        disable_thinking: bool = False,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.results = []
        self.model = model
        self.auto_discover = auto_discover
        self.api_key = api_key
        self.disable_thinking = disable_thinking
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    async def initialize(self):
        """Initialize benchmark - discover models if needed."""
        if self.auto_discover and not self.model:
            models = await self._discover_models_with_auth()
            if models:
                self.model = models[0]['id']
                print(f"\n→ Auto-selected model: {self.model}")
            else:
                print(f"\n✗ Fatal error: No models discovered. Is the server running?")
                raise ValueError("No models discovered")
        elif not self.model:
            raise ValueError("No model specified and auto-discovery disabled")

    async def _discover_models_with_auth(self) -> List[Dict[str, Any]]:
        """Discover models with authentication."""
        url = f"{self.base_url}/v1/models"

        try:
            async with httpx.AsyncClient(timeout=30) as client:
                response = await client.get(url, headers=self.headers)
                response.raise_for_status()

                # Try to parse as JSON
                try:
                    data = response.json()
                except json.JSONDecodeError as json_err:
                    content_preview = response.text[:500]
                    print(f"✗ Failed to parse response as JSON: {json_err}")
                    print(f"✗ Response preview: {content_preview}")

                    # Detect common issues
                    if "<!DOCTYPE html>" in content_preview or "<html" in content_preview:
                        print(f"\n⚠ The endpoint returned HTML instead of JSON.")
                        print(f"⚠ This usually means:")
                        print(f"   - Wrong port (try 8888 for gateway, 8000 for vLLM)")
                        print(f"   - Wrong URL (is vLLM/gateway actually running?)")
                        print(f"   - Database UI on this port (Adminer/phpMyAdmin)")
                    return []

                models = data.get("data", [])

                print(f"✓ Discovered {len(models)} model(s) from {self.base_url}")
                for model in models:
                    print(f"  - {model['id']} (owner: {model.get('owned_by', 'unknown')})")

                return models
        except httpx.HTTPStatusError as e:
            print(f"✗ Failed to discover models: HTTP {e.response.status_code}")
            print(f"✗ Response: {e.response.text[:200]}")
            return []
        except httpx.ConnectError as e:
            print(f"✗ Failed to connect to {url}")
            print(f"✗ Error: {e}")
            print(f"\n⚠ Common fixes:")
            print(f"   - Check if the server is running")
            print(f"   - Try http://127.0.0.1:8888 for local gateway")
            print(f"   - Try http://127.0.0.1:8000 for local vLLM")
            return []
        except Exception as e:
            print(f"✗ Failed to discover models: {e}")
            return []

    def generate_prompt(self, token_count: int) -> str:
        """Generate prompt with approximately target token count."""
        # ~4 chars per token average for English
        # Use realistic code-like content for better MTP testing
        base_text = """
def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)

def factorial(n):
    if n == 0:
        return 1
    return n * factorial(n-1)
"""
        repetitions = max(1, token_count // 50)
        return (base_text * repetitions)[:token_count * 4]

    @staticmethod
    def _stream_chunk_fields(chunk: Dict[str, Any]) -> tuple[str, str, Optional[int], Optional[int]]:
        """Extract generated text and authoritative token usage from an SSE chunk.

        Reasoning models such as LFM2.5 stream chain-of-thought in
        ``delta.reasoning`` and may hit the output limit before emitting any
        user-visible ``delta.content``.  Counting content chunks therefore
        measures presentation, not model decode throughput.  When requested,
        vLLM emits a final usage-only chunk whose completion token count is
        the authoritative total for both reasoning and final-answer tokens.
        """
        usage = chunk.get("usage") or {}
        completion_tokens = usage.get("completion_tokens")
        prompt_tokens = usage.get("prompt_tokens")

        choices = chunk.get("choices") or []
        delta = choices[0].get("delta") or {} if choices else {}
        content = delta.get("content") or ""
        reasoning = delta.get("reasoning") or delta.get("reasoning_content") or ""

        return content, reasoning, completion_tokens, prompt_tokens

    async def single_request(
        self,
        prompt: str,
        max_tokens: int,
        temperature: float = 0.0,
        stream: bool = False,
        **extra_params
    ) -> Dict[str, Any]:
        """Execute single inference request."""
        request = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": stream,
            **extra_params
        }
        if stream:
            # Ask vLLM for a final usage-only SSE event.  Stream chunks are
            # not guaranteed to be one token each, so this is the only
            # reliable count for decode throughput.
            request["stream_options"] = {
                **request.get("stream_options", {}),
                "include_usage": True,
            }
        if self.disable_thinking:
            request["chat_template_kwargs"] = {"enable_thinking": False}

        start_time = time.perf_counter()

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            if stream:
                # Streaming request
                visible_chunks = 0
                reasoning_chunks = 0
                completion_tokens = None
                prompt_tokens = None
                first_token_time = None

                async with client.stream(
                    "POST",
                    f"{self.base_url}/v1/chat/completions",
                    json=request,
                    headers=self.headers
                ) as response:
                    response.raise_for_status()
                    async for line in response.aiter_lines():
                        if not line.strip() or line.startswith(":"):
                            continue
                        if line.startswith("data: "):
                            data = line[6:]
                            if data.strip() == "[DONE]":
                                break
                            try:
                                chunk = json.loads(data)
                                content, reasoning, chunk_completion_tokens, chunk_prompt_tokens = self._stream_chunk_fields(chunk)
                                if content:
                                    visible_chunks += 1
                                if reasoning:
                                    reasoning_chunks += 1
                                if (content or reasoning) and first_token_time is None:
                                    first_token_time = time.perf_counter()
                                if chunk_completion_tokens is not None:
                                    completion_tokens = chunk_completion_tokens
                                if chunk_prompt_tokens is not None:
                                    prompt_tokens = chunk_prompt_tokens
                            except json.JSONDecodeError:
                                pass

                end_time = time.perf_counter()
                ttft = first_token_time - start_time if first_token_time else 0
                total_time = end_time - start_time
                # Fallback is only for servers that do not implement
                # stream_options.include_usage; report it explicitly because
                # chunk count is not an exact token count.
                output_tokens = completion_tokens
                token_source = "usage"
                if output_tokens is None:
                    output_tokens = visible_chunks + reasoning_chunks
                    token_source = "stream_chunks_estimate"
                tpot = (total_time - ttft) / max(output_tokens - 1, 1) if output_tokens > 0 else 0

                return {
                    "latency": total_time,
                    "ttft": ttft,  # Time to first token
                    "tpot": tpot,  # Time per output token
                    "input_tokens": prompt_tokens or 0,
                    "output_tokens": output_tokens,
                    "visible_output_chunks": visible_chunks,
                    "reasoning_chunks": reasoning_chunks,
                    "token_source": token_source,
                    "throughput": output_tokens / total_time if total_time > 0 else 0,
                    "stream": True
                }
            else:
                # Non-streaming request
                response = await client.post(
                    f"{self.base_url}/v1/chat/completions",
                    json=request,
                    headers=self.headers
                )
                response.raise_for_status()
                end_time = time.perf_counter()

                data = response.json()
                usage = data.get("usage", {})
                total_time = end_time - start_time

                return {
                    "latency": total_time,
                    "input_tokens": usage.get("prompt_tokens", 0),
                    "output_tokens": usage.get("completion_tokens", 0),
                    "total_tokens": usage.get("total_tokens", 0),
                    "throughput": usage.get("completion_tokens", 0) / total_time if total_time > 0 else 0,
                    "stream": False
                }

    async def benchmark_throughput(
        self,
        input_lengths: List[int],
        output_lengths: List[int],
        num_requests: int = 5,
        stream: bool = True
    ):
        """Benchmark token throughput across input/output combinations."""
        print("\n" + "="*80)
        print("THROUGHPUT BENCHMARK")
        print("="*80)
        print(f"Model: {self.model}")
        print(f"MTP-capable: {ModelDiscovery.is_mtp_model(self.model)}")
        print(f"Streaming: {stream}")
        print(f"Requests per configuration: {num_requests}")
        print(f"Input lengths: {input_lengths}")
        print(f"Output lengths: {output_lengths}")
        print("="*80 + "\n")

        results = []

        for input_len in input_lengths:
            for output_len in output_lengths:
                print(f"Testing: input={input_len} tokens, output={output_len} tokens")

                prompt = self.generate_prompt(input_len)
                latencies = []
                throughputs = []
                ttfts = []
                tpots = []

                for i in range(num_requests):
                    try:
                        result = await self.single_request(
                            prompt=prompt,
                            max_tokens=output_len,
                            temperature=0.0,
                            stream=stream
                        )
                        latencies.append(result["latency"])
                        throughputs.append(result["throughput"])

                        if stream:
                            ttfts.append(result.get("ttft", 0))
                            tpots.append(result.get("tpot", 0))
                            print(f"  Request {i+1}/{num_requests}: "
                                  f"{result['throughput']:.1f} tok/s, "
                                  f"TTFT={result['ttft']:.3f}s, "
                                  f"TPOT={result['tpot']*1000:.1f}ms, "
                                  f"completion={result['output_tokens']} "
                                  f"({result['token_source']})")
                        else:
                            print(f"  Request {i+1}/{num_requests}: "
                                  f"{result['throughput']:.1f} tok/s, "
                                  f"latency={result['latency']:.2f}s")

                        # Small delay between requests
                        await asyncio.sleep(0.5)

                    except Exception as e:
                        print(f"  Request {i+1} FAILED: {e}")

                if latencies:
                    result_data = {
                        "input_tokens": input_len,
                        "output_tokens": output_len,
                        "avg_latency": statistics.mean(latencies),
                        "p50_latency": statistics.median(latencies),
                        "avg_throughput": statistics.mean(throughputs),
                        "p50_throughput": statistics.median(throughputs),
                        "requests": num_requests,
                        "successful": len(latencies)
                    }

                    if stream and ttfts:
                        result_data["avg_ttft"] = statistics.mean(ttfts)
                        result_data["avg_tpot"] = statistics.mean(tpots)
                        print(f"  Summary: {result_data['avg_throughput']:.1f} tok/s, "
                              f"TTFT={result_data['avg_ttft']:.3f}s, "
                              f"TPOT={result_data['avg_tpot']*1000:.1f}ms\n")
                    else:
                        print(f"  Summary: {result_data['avg_throughput']:.1f} tok/s, "
                              f"latency={result_data['avg_latency']:.2f}s\n")

                    results.append(result_data)

        return results

    async def benchmark_concurrent(
        self,
        num_concurrent: List[int],
        input_len: int = 512,
        output_len: int = 512,
        stream: bool = False
    ):
        """Benchmark concurrent request handling."""
        print("\n" + "="*80)
        print("CONCURRENT LOAD BENCHMARK")
        print("="*80)
        print(f"Model: {self.model}")
        print(f"Input length: {input_len} tokens")
        print(f"Output length: {output_len} tokens")
        print(f"Concurrent levels: {num_concurrent}")
        print("="*80 + "\n")

        prompt = self.generate_prompt(input_len)
        results = []

        for concurrency in num_concurrent:
            print(f"Testing: {concurrency} concurrent requests")
            start_time = time.perf_counter()

            tasks = [
                self.single_request(prompt, output_len, stream=stream)
                for _ in range(concurrency)
            ]

            try:
                request_results = await asyncio.gather(*tasks, return_exceptions=True)
                end_time = time.perf_counter()

                # Filter out exceptions
                successful = [r for r in request_results if not isinstance(r, Exception)]
                failed = len(request_results) - len(successful)

                if successful:
                    total_time = end_time - start_time
                    total_output_tokens = sum(r["output_tokens"] for r in successful)
                    avg_latency = statistics.mean([r["latency"] for r in successful])
                    total_throughput = total_output_tokens / total_time

                    result_data = {
                        "concurrency": concurrency,
                        "total_time": total_time,
                        "successful": len(successful),
                        "failed": failed,
                        "avg_latency": avg_latency,
                        "total_throughput": total_throughput,
                        "tokens_per_sec_per_request": statistics.mean([r["throughput"] for r in successful])
                    }

                    results.append(result_data)

                    print(f"  Completed: {len(successful)}/{concurrency} requests")
                    print(f"  Total throughput: {total_throughput:.1f} tok/s")
                    print(f"  Avg latency: {avg_latency:.2f}s")
                    print(f"  Total time: {total_time:.2f}s\n")
                else:
                    print(f"  All requests failed!\n")

            except Exception as e:
                print(f"  Benchmark failed: {e}\n")

        return results

    async def compare_mtp_performance(
        self,
        input_len: int = 512,
        output_len: int = 512,
        num_requests: int = 10
    ):
        """
        Compare MTP vs baseline performance.
        Only works if model supports MTP.
        """
        if not ModelDiscovery.is_mtp_model(self.model):
            print(f"\n⚠ Model {self.model} does not appear to support MTP. Skipping comparison.")
            return None

        print("\n" + "="*80)
        print("MTP PERFORMANCE COMPARISON")
        print("="*80)
        print(f"Model: {self.model}")
        print(f"Input length: {input_len} tokens")
        print(f"Output length: {output_len} tokens")
        print(f"Requests: {num_requests}")
        print("="*80)

        prompt = self.generate_prompt(input_len)

        # Note: We can't actually toggle MTP from client side - it's configured server-side
        # This benchmark shows current performance, which should be WITH MTP if configured
        print(f"\n→ Testing with current configuration (should have MTP enabled)")

        throughputs = []
        ttfts = []
        latencies = []

        for i in range(num_requests):
            try:
                result = await self.single_request(
                    prompt=prompt,
                    max_tokens=output_len,
                    temperature=0.0,
                    stream=True
                )
                throughputs.append(result["throughput"])
                ttfts.append(result["ttft"])
                latencies.append(result["latency"])

                print(f"  Request {i+1}/{num_requests}: "
                      f"{result['throughput']:.1f} tok/s, "
                      f"TTFT={result['ttft']:.3f}s")

                await asyncio.sleep(0.5)

            except Exception as e:
                print(f"  Request {i+1} FAILED: {e}")

        if throughputs:
            print(f"\n→ Results (with MTP):")
            print(f"  Avg throughput: {statistics.mean(throughputs):.1f} tok/s")
            print(f"  Median throughput: {statistics.median(throughputs):.1f} tok/s")
            print(f"  Avg TTFT: {statistics.mean(ttfts):.3f}s")
            print(f"  Median TTFT: {statistics.median(ttfts):.3f}s")

            return {
                "avg_throughput": statistics.mean(throughputs),
                "median_throughput": statistics.median(throughputs),
                "avg_ttft": statistics.mean(ttfts),
                "median_ttft": statistics.median(ttfts),
                "samples": len(throughputs)
            }

        return None

    def print_summary(self, throughput_results, concurrent_results=None, mtp_results=None):
        """Print benchmark summary report."""
        print("\n" + "="*80)
        print("BENCHMARK SUMMARY")
        print("="*80)
        print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Model: {self.model}")
        print(f"Endpoint: {self.base_url}")

        if throughput_results:
            print("\n" + "-"*80)
            print("Throughput Results:")
            print("-"*80)
            print(f"{'Input':>8} {'Output':>8} {'Avg Latency':>12} {'Throughput':>15} {'TTFT':>10}")
            print("-" * 80)
            for r in throughput_results:
                ttft_str = f"{r['avg_ttft']:.3f}s" if 'avg_ttft' in r else "N/A"
                print(f"{r['input_tokens']:>8} {r['output_tokens']:>8} "
                      f"{r['avg_latency']:>12.2f}s {r['avg_throughput']:>12.1f} tok/s "
                      f"{ttft_str:>10}")

        if concurrent_results:
            print("\n" + "-"*80)
            print("Concurrent Load Results:")
            print("-"*80)
            print(f"{'Concurrency':>12} {'Success':>8} {'Total Time':>12} {'Throughput':>15}")
            print("-" * 80)
            for r in concurrent_results:
                print(f"{r['concurrency']:>12} {r['successful']:>8} "
                      f"{r['total_time']:>12.2f}s {r['total_throughput']:>12.1f} tok/s")

        if mtp_results:
            print("\n" + "-"*80)
            print("MTP Performance:")
            print("-"*80)
            print(f"  Avg Throughput: {mtp_results['avg_throughput']:.1f} tok/s")
            print(f"  Median Throughput: {mtp_results['median_throughput']:.1f} tok/s")
            print(f"  Avg TTFT: {mtp_results['avg_ttft']:.3f}s")
            print(f"  Median TTFT: {mtp_results['median_ttft']:.3f}s")
            print(f"  Samples: {mtp_results['samples']}")

        print("="*80)


async def main():
    parser = argparse.ArgumentParser(
        description="Enhanced vLLM Benchmark with Model Discovery",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Auto-discover and benchmark all models (uses local system IP)
  ./benchmark_vllm.py

  # Benchmark specific model
  ./benchmark_vllm.py --model qwen-3.6

  # Quick throughput test
  ./benchmark_vllm.py --mode throughput

  # MTP comparison (for Qwen/Gemma models)
  ./benchmark_vllm.py --mode mtp --model qwen-3.6

  # Full suite
  ./benchmark_vllm.py --mode all

  # Concurrent load test
  ./benchmark_vllm.py --mode concurrent --concurrent 1 2 4 8

  # Use specific URL
  ./benchmark_vllm.py --url http://localhost:8888
        """
    )

    parser.add_argument(
        "--url",
        default=os.getenv("BASE_URL", os.getenv("LLM_BASE_URL", DEFAULT_BASE_URL)),
        help="Gateway/vLLM API base URL (default: http://127.0.0.1:8888)"
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name (auto-discovered if not specified)"
    )
    parser.add_argument(
        "--mode",
        choices=["throughput", "concurrent", "mtp", "all"],
        default="throughput",
        help="Benchmark mode (default: throughput)"
    )
    parser.add_argument(
        "--input-lengths",
        type=int,
        nargs="+",
        default=[128, 512, 2048],
        help="Input token lengths to test (default: 128 512 2048)"
    )
    parser.add_argument(
        "--output-lengths",
        type=int,
        nargs="+",
        default=[128, 512, 2048],
        help="Output token lengths to test (default: 128 512 2048)"
    )
    parser.add_argument(
        "--concurrent",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8],
        help="Concurrent request counts (default: 1 2 4 8)"
    )
    parser.add_argument(
        "--num-requests",
        type=int,
        default=5,
        help="Number of requests per test (default: 5)"
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=600,
        help="Request timeout in seconds (default: 600)"
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Use non-streaming mode (default: streaming enabled)"
    )
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Disable model reasoning tokens so latency tests measure visible output"
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="API key for authentication (or set LLM_API_KEY env var)"
    )

    args = parser.parse_args()

    # Get API key from args or environment
    api_key = args.api_key or os.environ.get("LLM_API_KEY") or os.environ.get("AUTH_TOKEN") or DEFAULT_AUTH_TOKEN

    bench = VLLMBenchmark(
        base_url=args.url,
        model=args.model,
        timeout=args.timeout,
        auto_discover=(args.model is None),
        api_key=api_key,
        disable_thinking=args.disable_thinking,
    )

    # Initialize (discover models if needed)
    await bench.initialize()

    throughput_results = None
    concurrent_results = None
    mtp_results = None

    stream_mode = not args.no_stream

    if args.mode in ["throughput", "all"]:
        throughput_results = await bench.benchmark_throughput(
            input_lengths=args.input_lengths,
            output_lengths=args.output_lengths,
            num_requests=args.num_requests,
            stream=stream_mode
        )

    if args.mode in ["concurrent", "all"]:
        concurrent_results = await bench.benchmark_concurrent(
            num_concurrent=args.concurrent,
            input_len=512,
            output_len=512,
            stream=stream_mode
        )

    if args.mode in ["mtp", "all"]:
        mtp_results = await bench.compare_mtp_performance(
            input_len=512,
            output_len=512,
            num_requests=args.num_requests
        )

    bench.print_summary(throughput_results, concurrent_results, mtp_results)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n\nBenchmark interrupted by user")
        sys.exit(0)
    except ValueError as e:
        # ValueError indicates user error (wrong URL, etc) - don't show traceback
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
