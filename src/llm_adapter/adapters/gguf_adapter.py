"""
GGUF Adapter for LLM Orchestrator

Adapter for GGUF models served via llama.cpp or llama-cpp-python.
Supports OpenAI-compatible API provided by llama-cpp-python server.

Author: Anil Srirangapatna Nagesh
Version: 1.0
"""

import json
import logging
from typing import Any, AsyncGenerator
from .base import BaseAdapter

logger = logging.getLogger("gguf-adapter")

class GGUFAdapter(BaseAdapter):
    """
    Adapter for GGUF models served via llama.cpp-compatible backends.

    Supports:
    - llama-cpp-python OpenAI-compatible server
    - llama.cpp built-in server
    - Text-generation-webui
    - LM Studio

    Features:
    - Automatic token budget management
    - Streaming and non-streaming completions
    - OpenAI-compatible request/response format
    - GGUF-specific parameter handling
    """

    def __init__(
        self,
        max_context: int = 32768,
        default_max_tokens: int = 4096,
        n_ctx: int = None,  # GGUF context size (if different from max_context)
        n_gpu_layers: int = -1,  # Number of GPU layers (-1 = all)
        n_threads: int = None,  # CPU threads (None = auto)
        rope_freq_base: float = None,  # RoPE frequency base
        rope_freq_scale: float = None,  # RoPE frequency scale
        **kwargs
    ):
        super().__init__(max_context=max_context, default_max_tokens=default_max_tokens)

        # GGUF-specific settings
        self.n_ctx = n_ctx or max_context
        self.n_gpu_layers = n_gpu_layers
        self.n_threads = n_threads
        self.rope_freq_base = rope_freq_base
        self.rope_freq_scale = rope_freq_scale

        logger.info(
            f"GGUFAdapter initialized: "
            f"n_ctx={self.n_ctx}, "
            f"n_gpu_layers={self.n_gpu_layers}, "
            f"max_tokens={default_max_tokens}"
        )

    def build_request(self, body: dict) -> dict:
        """
        Build request for GGUF backend.

        Handles GGUF-specific parameters while maintaining OpenAI compatibility.
        """
        # Start with token clamping
        request = self.clamp_max_tokens(body, self.max_context)

        # Add GGUF-specific parameters if provided
        if self.n_threads is not None:
            request["n_threads"] = self.n_threads

        if self.rope_freq_base is not None:
            request["rope_freq_base"] = self.rope_freq_base

        if self.rope_freq_scale is not None:
            request["rope_freq_scale"] = self.rope_freq_scale

        # Ensure temperature is set (llama.cpp can be sensitive to this)
        if "temperature" not in request:
            request["temperature"] = 0.7

        # Ensure top_p is set
        if "top_p" not in request:
            request["top_p"] = 0.9

        logger.debug(f"Built GGUF request: max_tokens={request.get('max_tokens')}")
        return request

    async def complete(self, client: Any, target_url: str, request: dict) -> dict:
        """
        Perform non-streaming completion with GGUF backend.
        """
        headers = {"Content-Type": "application/json"}

        try:
            response = await client.request(
                method="POST",
                url=target_url,
                headers=headers,
                json=request,
                timeout=None
            )

            data = response.json()
            return self.normalize_response(data)

        except Exception as e:
            logger.error(f"GGUF completion failed: {e}")
            raise

    async def stream(
        self, client: Any, target_url: str, request: dict
    ) -> AsyncGenerator[bytes, None]:
        """
        Perform streaming completion with GGUF backend.

        Handles SSE format from llama.cpp-compatible servers.
        """
        headers = {"Content-Type": "application/json"}

        logger.info(f"Connecting to GGUF stream: {target_url}")

        try:
            async with client.stream(
                method="POST",
                url=target_url,
                headers=headers,
                json=request,
                timeout=None
            ) as response:
                logger.info(f"GGUF stream status: {response.status_code}")

                async for line in response.aiter_lines():
                    if not line:
                        continue

                    logger.debug(f"Stream line: {line}")

                    if line.startswith("data: "):
                        if line == "data: [DONE]":
                            yield b"data: [DONE]\n\n"
                            break

                        try:
                            chunk = json.loads(line[6:])
                            normalized = self.normalize_stream_chunk(chunk)
                            yield f"data: {json.dumps(normalized)}\n\n".encode()
                        except json.JSONDecodeError as e:
                            logger.warning(f"Parse error: {e} on line: {line}")
                            # Pass through malformed lines
                            yield f"{line}\n\n".encode()
                    else:
                        yield f"{line}\n".encode()

        except Exception as e:
            logger.error(f"GGUF streaming failed: {e}")
            raise

    def normalize_response(self, resp: dict) -> dict:
        """
        Normalize GGUF response to OpenAI format.

        llama.cpp responses are already OpenAI-compatible, but we may need
        to handle some edge cases or add metadata.
        """
        # Add adapter metadata
        if "model" in resp and not resp["model"].startswith("gguf/"):
            # Prefix model name to indicate GGUF backend
            resp["_original_model"] = resp["model"]

        return resp

    def normalize_stream_chunk(self, chunk: dict) -> dict:
        """
        Normalize GGUF stream chunk to OpenAI format.

        llama.cpp stream chunks are already OpenAI-compatible.
        """
        return chunk
