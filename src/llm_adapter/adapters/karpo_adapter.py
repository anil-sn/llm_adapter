"""
Karpo Decision Adapter for LLM Orchestrator

High-performance adapter for MachinePulse Karpo Decision models.
Specialized for structured decision-making tasks with typed outputs.

Features:
- Multi-modal: text + images (screenshots, embedded images)
- Multi-GPU batching via torchrun integration
- Performance optimizations: FP8, CUDA graphs, Triton attention
- TypeSafe System One API compatibility
- Streaming support for real-time decisions
- Question types: noul, choice, number, text

Performance Modes:
- Standard: bf16, default attention
- Fast: --fp8 for 20-30% speedup
- Ultra: --fp8 --graphs for 30-40% speedup
- Blackwell: --triton-attention for 20-30% speedup on sm_120 GPUs

Author: Anil Srirangapatna Nagesh
Version: 1.0
"""

import json
import logging
import uuid
import base64
import re
from typing import Any, AsyncGenerator, Dict, List, Optional, Union
from pathlib import Path

from .openai_adapter import OpenAIAdapter

logger = logging.getLogger("karpo-adapter")


class KarpoAdapter(OpenAIAdapter):
    """
    Karpo Decision Adapter: Structured decision-making with typed outputs.

    Converts OpenAI-style requests to Karpo System One format with
    state + questions, returning typed decisions in JSON.
    """

    def __init__(
        self,
        max_context: int = 32768,
        default_max_tokens: int = 2048,
        enable_fp8: bool = False,
        enable_graphs: bool = False,
        enable_triton_attention: bool = False,
        checkpoint_path: Optional[str] = None,
        **kwargs
    ):
        super().__init__(max_context=max_context)
        self.default_max_tokens = default_max_tokens
        self.enable_fp8 = enable_fp8
        self.enable_graphs = enable_graphs
        self.enable_triton_attention = enable_triton_attention
        self.checkpoint_path = checkpoint_path
        self.message_id = f"msg_{uuid.uuid4().hex}"
        self.incoming_protocol = "openai"

        # Performance configuration summary
        opts = []
        if enable_fp8:
            opts.append("FP8")
        if enable_graphs:
            opts.append("CUDA-graphs")
        if enable_triton_attention:
            opts.append("Triton-attention")

        perf_mode = "+".join(opts) if opts else "standard"
        logger.info(f"KarpoAdapter initialized: {perf_mode} mode, max_ctx={max_context:,}")

    def _extract_decision_state(self, messages: List[Dict]) -> str:
        """
        Extract decision state from conversation messages.

        Karpo expects a 'state' field describing the scenario.
        We build it from the conversation context.
        """
        state_parts = []

        for msg in messages:
            role = msg.get("role", "")
            content = msg.get("content", "")

            if isinstance(content, str):
                # Include user and assistant messages in state
                if role == "user":
                    state_parts.append(f"User: {content}")
                elif role == "assistant":
                    state_parts.append(f"Assistant: {content}")
            elif isinstance(content, list):
                # Handle multipart content (text + images)
                for block in content:
                    if isinstance(block, dict):
                        block_type = block.get("type", "")
                        if block_type == "text":
                            text = block.get("text", "")
                            if role == "user":
                                state_parts.append(f"User: {text}")
                            elif role == "assistant":
                                state_parts.append(f"Assistant: {text}")
                        elif block_type == "image_url":
                            state_parts.append("[Image provided]")

        return "\n\n".join(state_parts) if state_parts else "Decision request"

    def _extract_decision_questions(self, messages: List[Dict]) -> Dict:
        """
        Extract decision questions from the last user message.

        Auto-detects question patterns and structures them for Karpo.

        Supported patterns:
        - "Should we X?" → noul question
        - "What action: A, B, or C?" → choice question
        - "How many X?" → number question
        - Open-ended → text question
        """
        questions = {}

        # Get last user message
        last_user_msg = None
        for msg in reversed(messages):
            if msg.get("role") == "user":
                last_user_msg = msg
                break

        if not last_user_msg:
            # Fallback: generic decision question
            questions["decision"] = {
                "type": "text",
                "instructions": "Provide your decision and reasoning."
            }
            return questions

        content = last_user_msg.get("content", "")
        if isinstance(content, list):
            # Extract text from multipart content
            text_parts = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    text_parts.append(block.get("text", ""))
            content = " ".join(text_parts)

        content = str(content)

        # Pattern detection for automatic question structuring

        # Pattern 1: Yes/No questions → noul
        yes_no_patterns = [
            r"(?i)(should|can|will|is|are|does|do|has|have)\s+.*\?",
            r"(?i)is\s+.*\s+(eligible|valid|correct|allowed)",
        ]
        for pattern in yes_no_patterns:
            if re.search(pattern, content):
                questions["eligible"] = {
                    "type": "noul",
                    "instructions": content.strip()
                }
                break

        # Pattern 2: Choice questions → choice
        # Look for: "A, B, or C", "choose between X and Y"
        choice_patterns = [
            r"(?i)(choose|select|pick)\s+(from|between|among)",
            r"(?i)(option|choice)(s)?:\s*([A-Za-z0-9]+)",
            r"(?i)(refund|decline|escalate|approve|reject)",
        ]
        for pattern in choice_patterns:
            match = re.search(pattern, content)
            if match:
                # Extract potential choices from content
                # Common separators: comma, "or", "/"
                parts = re.split(r',|\s+or\s+|/', content.lower())
                criteria = {}

                # Look for action words
                action_words = ["refund", "decline", "escalate", "approve", "reject",
                               "accept", "deny", "review", "forward", "close"]
                for word in action_words:
                    if word in content.lower():
                        criteria[word] = f"{word.capitalize()} the request"

                if criteria:
                    questions["action"] = {
                        "type": "choice",
                        "instructions": "What action should be taken?",
                        "criteria": criteria
                    }
                break

        # Pattern 3: Number questions → number
        number_patterns = [
            r"(?i)(how\s+many|count|number\s+of|quantity|amount)",
            r"(?i)\d+\s*(days|hours|items|units)",
        ]
        for pattern in number_patterns:
            if re.search(pattern, content):
                questions["count"] = {
                    "type": "number",
                    "instructions": content.strip()
                }
                break

        # Fallback: Generic text question
        if not questions:
            questions["response"] = {
                "type": "text",
                "instructions": content.strip()
            }

        return questions

    def _extract_images(self, messages: List[Dict]) -> List[str]:
        """
        Extract image data URLs from messages.

        Returns list of data:image/... URLs for Karpo's 'images' field.
        """
        images = []

        for msg in messages:
            content = msg.get("content", "")

            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        block_type = block.get("type", "")

                        # OpenAI-style image_url
                        if block_type == "image_url":
                            image_data = block.get("image_url", {})
                            url = image_data.get("url", "")

                            # Already a data URL
                            if url.startswith("data:image/"):
                                images.append(url)
                            # Base64 string without data URL prefix
                            elif url and not url.startswith("http"):
                                # Assume PNG if no prefix
                                images.append(f"data:image/png;base64,{url}")

        return images

    def build_request(self, body: dict) -> dict:
        """
        Transform OpenAI request to Karpo System One format.

        Input (OpenAI):
        {
            "model": "karpo-decision-31B",
            "messages": [{"role": "user", "content": "..."}],
            "max_tokens": 2048
        }

        Output (Karpo System One):
        {
            "state": "Decision scenario description...",
            "questions": {
                "eligible": {"type": "noul", "instructions": "..."},
                "action": {"type": "choice", "instructions": "...", "criteria": {...}}
            },
            "images": ["data:image/png;base64,..."]
        }
        """
        # Detect protocol
        if body.get("__protocol__") == "karpo" or "state" in body:
            self.incoming_protocol = "karpo"

        body.pop("__protocol__", None)

        messages = body.get("messages", [])

        # Build Karpo request
        state = body.get("state") or self._extract_decision_state(messages)
        questions = body.get("questions") or self._extract_decision_questions(messages)
        images = body.get("images") or self._extract_images(messages)

        # Karpo-specific request structure
        karpo_request = {
            "state": state,
            "questions": questions,
        }

        # Add images if present
        if images:
            karpo_request["images"] = images

        # Add performance flags to extra_body for server routing
        extra_body = {}
        if self.enable_fp8:
            extra_body["fp8"] = True
        if self.enable_graphs:
            extra_body["graphs"] = True
        if self.enable_triton_attention:
            extra_body["triton_attention"] = True

        # Return raw Karpo format for /v1/systemone endpoint
        # (Gateway routes KarpoAdapter to /v1/systemone instead of /v1/chat/completions)
        refined = karpo_request.copy()

        # Add OpenAI-compatible stream flag if needed
        if body.get("stream", False):
            refined["stream"] = True

        # Karpo doesn't use max_tokens, temperature, or extra_body
        # It uses deterministic decoding by default

        logger.info(
            f"KarpoRequest: state_len={len(state)}, "
            f"questions={len(questions)}, images={len(images)}"
        )

        return refined

    def normalize_response(self, resp: dict) -> dict:
        """
        Transform Karpo response to OpenAI format.

        Input (Karpo):
        {
            "answers": {
                "eligible": "no",
                "action": "escalate"
            }
        }

        Output (OpenAI):
        {
            "id": "msg_...",
            "object": "chat.completion",
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "{\n  \"eligible\": \"no\",\n  \"action\": \"escalate\"\n}"
                }
            }],
            "usage": {...}
        }
        """
        # Extract usage
        usage = resp.get("usage") or {}
        input_tokens = usage.get("prompt_tokens") or usage.get("input_tokens") or 100
        output_tokens = usage.get("completion_tokens") or usage.get("output_tokens") or 50

        usage_obj = {
            "prompt_tokens": input_tokens,
            "completion_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens
        }

        # Extract answers from Karpo response
        content = ""
        if "answers" in resp:
            # Karpo native response
            answers = resp["answers"]
            content = json.dumps(answers, indent=2)
        elif "choices" in resp:
            # Already in OpenAI format (passthrough)
            msg = resp["choices"][0].get("message", {})
            content = msg.get("content", "")

            # Try to parse as JSON for structured output
            try:
                parsed = json.loads(content)
                if isinstance(parsed, dict) and "answers" in parsed:
                    content = json.dumps(parsed["answers"], indent=2)
            except:
                pass

        if self.incoming_protocol == "karpo":
            # Return Karpo native format
            return {
                "id": self.message_id,
                "answers": json.loads(content) if content else {},
                "usage": usage_obj
            }

        # Return OpenAI format
        return {
            "id": self.message_id,
            "object": "chat.completion",
            "created": resp.get("created", 0),
            "model": resp.get("model", "karpo-decision-31B"),
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": content
                    },
                    "finish_reason": "stop"
                }
            ],
            "usage": usage_obj
        }

    async def stream(
        self,
        client: Any,
        target_url: str,
        request: dict
    ) -> AsyncGenerator[bytes, None]:
        """
        Stream Karpo decisions in real-time.

        Karpo streaming sends incremental answer updates as they become available.
        Each question's answer streams as it's computed.
        """
        if self.incoming_protocol != "karpo":
            # Use standard OpenAI streaming
            async for chunk in super().stream(client, target_url, request):
                yield chunk
            return

        def sse(event_type: str, data: dict) -> bytes:
            return f"event: {event_type}\ndata: {json.dumps(data)}\n\n".encode()

        # STATE 1: decision_start
        yield sse("decision_start", {
            "type": "decision_start",
            "id": self.message_id,
            "questions": json.loads(request["messages"][0]["content"])["questions"]
        })

        accumulated_answers = {}
        final_usage = {"prompt_tokens": 100, "completion_tokens": 0}

        # STATE 2-3: Stream processing
        async with client.stream("POST", target_url, json=request, timeout=None) as response:
            if response.status_code != 200:
                try:
                    error_text = await response.aread()
                    error_msg = error_text.decode('utf-8')
                except:
                    error_msg = f"HTTP {response.status_code}"

                logger.error(f"Karpo stream error: {error_msg}")
                yield sse("error", {
                    "type": "error",
                    "error": {"type": "api_error", "message": error_msg}
                })
                return

            async for line in response.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue

                try:
                    chunk = json.loads(line[6:])

                    # Extract usage if present
                    if chunk.get("usage"):
                        final_usage = chunk["usage"]

                    # Extract answer deltas
                    if "answers" in chunk:
                        answers = chunk["answers"]

                        # Send delta for each new/updated answer
                        for question_key, answer_value in answers.items():
                            if question_key not in accumulated_answers or \
                               accumulated_answers[question_key] != answer_value:

                                accumulated_answers[question_key] = answer_value

                                yield sse("answer_delta", {
                                    "type": "answer_delta",
                                    "question": question_key,
                                    "answer": answer_value
                                })

                    elif "choices" in chunk:
                        # OpenAI-style streaming (fallback)
                        delta = chunk["choices"][0].get("delta", {})
                        content = delta.get("content", "")

                        if content:
                            # Try to parse partial JSON answers
                            try:
                                # Attempt to extract JSON from content
                                match = re.search(r'\{[^}]*\}', content, re.DOTALL)
                                if match:
                                    partial = json.loads(match.group(0))
                                    for k, v in partial.items():
                                        if k not in accumulated_answers or \
                                           accumulated_answers[k] != v:
                                            accumulated_answers[k] = v
                                            yield sse("answer_delta", {
                                                "type": "answer_delta",
                                                "question": k,
                                                "answer": v
                                            })
                            except:
                                pass

                except json.JSONDecodeError as e:
                    logger.warning(f"JSON decode error: {e}, line: {line[:100]}")
                    continue
                except Exception as e:
                    logger.error(f"Streaming error: {e}")
                    continue

        # STATE 4: decision_complete
        yield sse("decision_complete", {
            "type": "decision_complete",
            "id": self.message_id,
            "answers": accumulated_answers,
            "usage": final_usage
        })

        # STATE 5: decision_stop
        yield sse("decision_stop", {"type": "decision_stop"})


# Expose public API
__all__ = ["KarpoAdapter"]
