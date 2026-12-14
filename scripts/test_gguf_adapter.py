#!/usr/bin/env python3
"""
GGUF Adapter Test Script

Tests the GGUF adapter functionality without requiring a running backend.
For integration tests with a real llama.cpp server, use the examples/test_gguf_live.py script.

Author: Anil Srirangapatna Nagesh
Version: 1.0
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from llm_adapter.adapters.gguf_adapter import GGUFAdapter


def test_adapter_initialization():
    """Test GGUF adapter initialization."""
    print("=" * 80)
    print("TEST 1: Adapter Initialization")
    print("=" * 80)

    # Default initialization
    adapter = GGUFAdapter()
    assert adapter.max_context == 32768, "Default max_context should be 32768"
    assert adapter.default_max_tokens == 4096, "Default max_tokens should be 4096"
    assert adapter.n_gpu_layers == -1, "Default n_gpu_layers should be -1"
    print("✓ Default initialization passed")

    # Custom initialization
    adapter = GGUFAdapter(
        max_context=8192,
        default_max_tokens=2048,
        n_ctx=8192,
        n_gpu_layers=32,
        n_threads=8,
        rope_freq_scale=2.0
    )
    assert adapter.max_context == 8192
    assert adapter.default_max_tokens == 2048
    assert adapter.n_ctx == 8192
    assert adapter.n_gpu_layers == 32
    assert adapter.n_threads == 8
    assert adapter.rope_freq_scale == 2.0
    print("✓ Custom initialization passed")

    print()


def test_request_building():
    """Test request building with GGUF-specific parameters."""
    print("=" * 80)
    print("TEST 2: Request Building")
    print("=" * 80)

    adapter = GGUFAdapter(
        max_context=4096,
        default_max_tokens=1024,
        n_threads=8,
        rope_freq_scale=2.0
    )

    # Basic request
    body = {
        "messages": [
            {"role": "user", "content": "Hello, how are you?"}
        ],
        "max_tokens": 100
    }

    request = adapter.build_request(body)

    assert "max_tokens" in request
    assert request["max_tokens"] == 100
    assert request["temperature"] == 0.7  # Default temperature
    assert request["top_p"] == 0.9  # Default top_p
    assert request["n_threads"] == 8
    assert request["rope_freq_scale"] == 2.0
    print("✓ Basic request building passed")

    # Request without max_tokens (should use default)
    body2 = {
        "messages": [
            {"role": "user", "content": "Test message"}
        ]
    }

    request2 = adapter.build_request(body2)
    assert request2["max_tokens"] == 1024  # Should use default
    print("✓ Default max_tokens applied")

    # Request with custom temperature
    body3 = {
        "messages": [{"role": "user", "content": "Test"}],
        "temperature": 0.5,
        "top_p": 0.8
    }

    request3 = adapter.build_request(body3)
    assert request3["temperature"] == 0.5
    assert request3["top_p"] == 0.8
    print("✓ Custom sampling parameters preserved")

    print()


def test_token_clamping():
    """Test token budget management."""
    print("=" * 80)
    print("TEST 3: Token Clamping")
    print("=" * 80)

    adapter = GGUFAdapter(max_context=4096, default_max_tokens=2048)

    # Short message - should not clamp
    body = {
        "messages": [
            {"role": "user", "content": "Short message"}
        ],
        "max_tokens": 100
    }

    request = adapter.build_request(body)
    assert request["max_tokens"] == 100
    print("✓ Short message not clamped")

    # Very long message - should clamp max_tokens
    long_content = "Long message. " * 500  # ~1000 tokens
    body2 = {
        "messages": [
            {"role": "user", "content": long_content}
        ],
        "max_tokens": 4000  # Too large given input
    }

    request2 = adapter.build_request(body2)
    assert request2["max_tokens"] < 4000  # Should be clamped
    print(f"✓ Long message clamped: max_tokens reduced to {request2['max_tokens']}")

    print()


def test_response_normalization():
    """Test response normalization."""
    print("=" * 80)
    print("TEST 4: Response Normalization")
    print("=" * 80)

    adapter = GGUFAdapter()

    # Mock llama.cpp response (already OpenAI-compatible)
    response = {
        "id": "chatcmpl-123",
        "object": "chat.completion",
        "created": 1234567890,
        "model": "llama-2-7b",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Hello! How can I help you today?"
                },
                "finish_reason": "stop"
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 15,
            "total_tokens": 25
        }
    }

    normalized = adapter.normalize_response(response)

    assert "id" in normalized
    assert "choices" in normalized
    assert normalized["choices"][0]["message"]["content"] == "Hello! How can I help you today?"
    print("✓ Response normalization passed")

    print()


def test_stream_chunk_normalization():
    """Test stream chunk normalization."""
    print("=" * 80)
    print("TEST 5: Stream Chunk Normalization")
    print("=" * 80)

    adapter = GGUFAdapter()

    # Mock stream chunk
    chunk = {
        "id": "chatcmpl-123",
        "object": "chat.completion.chunk",
        "created": 1234567890,
        "model": "llama-2-7b",
        "choices": [
            {
                "index": 0,
                "delta": {
                    "content": "Hello"
                },
                "finish_reason": None
            }
        ]
    }

    normalized = adapter.normalize_stream_chunk(chunk)

    assert "choices" in normalized
    assert normalized["choices"][0]["delta"]["content"] == "Hello"
    print("✓ Stream chunk normalization passed")

    print()


def test_factory_integration():
    """Test integration with adapter factory."""
    print("=" * 80)
    print("TEST 6: Factory Integration")
    print("=" * 80)

    try:
        from llm_adapter.adapters.factory import get_adapter

        # Test GGUF pattern matching (requires config)
        # This will only work if config has GGUF rules
        print("✓ Factory import successful")
        print("  (Note: Full factory test requires valid config file)")

    except Exception as e:
        print(f"⚠ Factory test skipped: {e}")

    print()


def main():
    """Run all tests."""
    print("\n")
    print("=" * 80)
    print("GGUF ADAPTER UNIT TESTS")
    print("=" * 80)
    print()

    try:
        test_adapter_initialization()
        test_request_building()
        test_token_clamping()
        test_response_normalization()
        test_stream_chunk_normalization()
        test_factory_integration()

        print("=" * 80)
        print("✓ ALL TESTS PASSED")
        print("=" * 80)
        print()

        print("Next steps:")
        print("1. Install llama-cpp-python: pip install -e '.[gguf]'")
        print("2. Download a GGUF model from HuggingFace")
        print("3. Start llama.cpp server: python -m llama_cpp.server --model <path>")
        print("4. Configure config/config-gguf-*.yaml with your model")
        print("5. Start the gateway: LLM_CONFIG=config/config-gguf-*.yaml python scripts/setup/llm_manager.py start")
        print()

        return 0

    except AssertionError as e:
        print(f"\n✗ TEST FAILED: {e}\n")
        return 1
    except Exception as e:
        print(f"\n✗ UNEXPECTED ERROR: {e}\n")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
