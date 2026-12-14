"""
Nemotron Adapter for LLM Orchestrator

Adapter for NVIDIA Nemotron models.
Supports thinking/reasoning control and field mapping.

Author: Anil Srirangapatna Nagesh
Version: 2.0
"""

import json
import logging
from typing import Any, AsyncGenerator
from pathlib import Path
from .openai_adapter import OpenAIAdapter
from llm_adapter.utils.config_loader import load_config

logger = logging.getLogger("nemotron-adapter")

# Load config to check if tool calling is enabled
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
try:
    config = load_config(project_root=PROJECT_ROOT, validate=False)
    TOOL_CALLING_ENABLED = config.get("inference", {}).get("enable_auto_tool_choice", False)
except Exception:
    TOOL_CALLING_ENABLED = False
    logger.warning("Could not load config, assuming tool calling disabled")

class NemotronAdapter(OpenAIAdapter):
    """
    Adapter for NVIDIA Nemotron models.
    Supports thinking/reasoning control and field mapping.
    """
    def __init__(self, max_context: int = 32768, default_max_tokens: int = 4096, **kwargs):
        super().__init__(max_context=max_context, default_max_tokens=default_max_tokens)
        # Per-request state for streaming thinking suppression
        self._stream_buffer = []
        self._in_thinking = False
        self._thinking_ended = False
        self._saw_first_chunk = False

    def build_request(self, body: dict) -> dict:
        # First apply TokenGuard clamping
        body = self.clamp_max_tokens(body, self.max_context)

        request = body.copy()
        thinking = body.get("enable_thinking", False) or body.get("include_thinking", False)

        if "extra_body" not in request:
            request["extra_body"] = {}

        request["extra_body"]["enable_thinking"] = thinking
        request["extra_body"]["top_k"] = 40
        request["extra_body"]["repetition_penalty"] = 1.1

        # Tool calling support - only pass through if backend supports it
        # Clients (like Hermes) may send tool_choice even when not using tools
        # Strip these fields if vLLM wasn't started with --enable-auto-tool-choice
        if TOOL_CALLING_ENABLED:
            # Backend supports tool calling - pass through
            if "tools" in body:
                request["tools"] = body["tools"]
            if "tool_choice" in body:
                request["tool_choice"] = body["tool_choice"]
                logger.debug(f"Tool choice: {body['tool_choice']}")
        else:
            # Backend doesn't support tool calling - strip to avoid rejection
            request.pop("tools", None)
            request.pop("tool_choice", None)
            if "tools" in body or "tool_choice" in body:
                logger.debug("Stripped tool_choice/tools - backend doesn't support tool calling")

        return request

    def normalize_response(self, resp: dict) -> dict:
        # Check if thinking was requested
        thinking_requested = resp.get("enable_thinking", False)
        if not thinking_requested and "extra_body" in resp:
            thinking_requested = resp["extra_body"].get("enable_thinking", False)

        if "choices" in resp:
            for choice in resp["choices"]:
                msg = choice.get("message", {})
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning") or ""
                had_content = bool(content)

                # If content is empty but reasoning has text, move it to content
                if not content and reasoning:
                    content = reasoning
                    msg["content"] = content

                msg.pop("reasoning", None)

                # Strip thinking/reasoning blocks if present and not requested
                if had_content and not thinking_requested:
                    import re

                    # Method 1: Strip thinking blocks with </think> tag (Nemotron 3.5 Super VL format)
                    # Model outputs: [thinking]</think>Answer
                    # Note: Often NO opening <think> tag, just closing tag
                    if "</think>" in content:
                        # Split on </think> and keep only content after it
                        content = content.split("</think>", 1)[1].strip()
                    elif "<think>" in content:
                        # Fallback: if opening tag present, remove everything between tags
                        content = re.sub(r'<think>.*?</think>', '', content, flags=re.DOTALL).strip()

                    # Method 2: Strip thinking patterns at start of content
                    thinking_patterns = [
                        "The user ",  # Catches "The user wants", "The user asked", "The user said"
                        "Okay, ", "Hmm, ", "Let me ", "First, ",
                        "I will ", "I'll ", "I should ", "I need to ",
                        "Based on ", "Looking at ", "This is a ",
                        "No safety concerns", "No complex instructions"
                    ]

                    # Check if content starts with thinking pattern
                    is_thinking = any(content.startswith(p) for p in thinking_patterns)

                    # Also check if first paragraph is all thinking (before first \n\n)
                    if not is_thinking and "\n\n" in content:
                        first_para = content.split("\n\n")[0]
                        is_thinking = any(p in first_para for p in thinking_patterns)

                    if is_thinking:
                        # Strip everything before the first \n\n (thinking block)
                        if "\n\n" in content:
                            content = content.split("\n\n", 1)[1].strip()
                        elif "\n" in content:
                            # Fallback: strip first line
                            content = content.split("\n", 1)[1].strip()

                    msg["content"] = content if content else reasoning

                # Final safety: Ensure content is never None
                if msg.get("content") is None:
                    msg["content"] = ""

        return resp

    def normalize_stream_chunk(self, chunk: dict) -> dict:
        """
        Stateful streaming thinking suppression for Nemotron 3.5 Super VL.

        Pattern: Model outputs thinking, then empty chunk, then answer.
        Strategy: Suppress everything until we see empty chunk after thinking starts.
        """
        if "choices" in chunk and chunk["choices"]:
            delta = chunk["choices"][0].get("delta", {})
            content = delta.get("content", "")
            finish_reason = chunk["choices"][0].get("finish_reason")

            # Strip reasoning field always
            delta.pop("reasoning", None)

            # State machine for thinking suppression
            if not self._saw_first_chunk:
                self._saw_first_chunk = True

            # Detect thinking start (first content chunk starting with known patterns)
            thinking_start_markers = ["The user ", "The ", "Okay, ", "Hmm, ", "I should ", "I will ", "I'll ", "Let me "]
            if not self._in_thinking and not self._thinking_ended and content:
                if any(content.startswith(marker) for marker in thinking_start_markers):
                    self._in_thinking = True
                    logger.info(f"[Thinking suppression] Started - first marker: {content[:20]}")

            # Detect thinking end (empty chunk while in thinking mode)
            if self._in_thinking and content == "" and not finish_reason:
                self._thinking_ended = True
                self._in_thinking = False
                logger.info("[Thinking suppression] Ended - empty chunk detected")
                # Suppress the empty marker chunk too
                return chunk

            # Suppress all chunks while in thinking mode
            if self._in_thinking:
                delta["content"] = ""
                return chunk

            # Pass through chunks after thinking ended, or if no thinking detected
            if not self._in_thinking:
                return chunk

        return chunk
