"""
ClaudeAdapter for LLM Orchestrator

Protocol Enforcer Claude Adapter:
Guarantees Anthropic Messages API compliance via a state-driven emitter.

Author: Anil Srirangapatna Nagesh
Version: 2.0
"""

import json
import logging
import uuid
import time
from typing import Any, AsyncGenerator, List, Dict, Union, Optional
from .openai_adapter import OpenAIAdapter
from .tool_id_utils import _IdDeduplicationContext, _deduplicate_tool_id, _resolve_tool_result_id

logger = logging.getLogger("claude-adapter")

SYSTEM_GUARD_CONTENT = """You are a direct, action-oriented assistant. Follow these rules strictly:

1. TOOL USE: When tools are available, USE THEM immediately without explaining. Execute tool calls directly.
2. BREVITY: No explanations before tool use. No "I will" or "Let me" - just make the tool call.
3. FAILURE HANDLING: If a tool call fails after 1-2 attempts, report the issue and stop.
4. NO TEXT MIXING: When calling tools, do not mix explanatory text with tool calls. Just call the tool.
5. DIRECT ACTION: Respond with tool calls when tools match the request. Explanation comes after results."""


class ClaudeAdapter(OpenAIAdapter):
    """
    Protocol Enforcer Claude Adapter:
    Guarantees Anthropic Messages API compliance via a state-driven emitter.
    """
    def __init__(self, max_context: int = 900000, default_max_tokens: int = 16384, **kwargs):
        super().__init__(max_context=max_context)
        self.thinking_requested = False
        self.incoming_protocol = "openai"
        self.message_id = f"msg_{uuid.uuid4().hex}"
        self.estimated_input_tokens = 0
        self.default_max_tokens = default_max_tokens

    def is_prefill(self, content: str) -> bool:
        prefill_tokens = ['{', '[', '```', '{"', '[{', '<']
        trimmed = str(content).strip()
        return trimmed in prefill_tokens or len(trimmed) <= 2

    def build_request(self, body: dict) -> dict:
        # 1. Budgeting: Unified clamping happens at end with tool overhead
        self.thinking_requested = body.get("enable_thinking", False) or body.get("include_thinking", False)

        # Estimate input tokens for message_start (improved heuristic)
        # Count actual message content instead of JSON structure
        messages_text = " ".join([
            str(m.get("content", "")) for m in body.get("messages", [])
        ])
        system_text = str(body.get("system", ""))
        total_text = messages_text + system_text

        # Realistic: ~2 chars per token (safety margin in clamp_max_tokens)
        self.estimated_input_tokens = int(len(total_text) / 2.0)

        # 2. Protocol Identification
        if body.get("__protocol__") == "anthropic" or "system" in body:
            self.incoming_protocol = "anthropic"

        body.pop("__protocol__", None)

        # 3. Message Normalization (Chat Template Integrity)
        system_input = body.get("system", "")
        messages = body.get("messages", [])

        final_system_parts = []
        def flatten_system(content):
            if isinstance(content, list):
                return " ".join([str(c.get("text", c.get("content", ""))) for c in content if isinstance(c, dict)])
            return str(content)

        if system_input: final_system_parts.append(flatten_system(system_input))

        other_messages = []
        for m in messages:
            if m.get("role") == "system":
                final_system_parts.append(flatten_system(m.get("content", "")))
            else: other_messages.append(m)

        # Validate: messages array cannot be empty (must have at least one user/assistant message)
        if not other_messages:
            raise ValueError("messages: field required")

        if not self.thinking_requested and not any("No reasoning" in p for p in final_system_parts):
            final_system_parts.insert(0, SYSTEM_GUARD_CONTENT)

        openai_messages = []
        if final_system_parts:
            openai_messages.append({"role": "system", "content": "\n".join(final_system_parts)})

        # CRITICAL: Initialize deduplication context for this request to prevent duplicate tool IDs
        dedup_ctx = _IdDeduplicationContext()

        for m in other_messages:
            role = m.get("role")
            content = m.get("content")

            if role == "assistant" and self.is_prefill(content): continue

            if isinstance(content, list):
                text_parts = []
                tool_calls = []
                for block in content:
                    b_type = block.get("type")
                    if b_type == "text":
                        text_parts.append(block.get("text", ""))
                    elif b_type == "tool_use":
                        # Convert Claude tool_use to OpenAI tool_calls format
                        # CRITICAL FIX: Use deduplication context to prevent duplicate IDs
                        raw_id = block.get("id")
                        sanitized_id = _deduplicate_tool_id(raw_id, dedup_ctx) if raw_id else raw_id
                        tool_calls.append({
                            "id": sanitized_id,
                            "type": "function",
                            "function": {
                                "name": block.get("name"),
                                "arguments": json.dumps(block.get("input", {}))
                            }
                        })
                    elif b_type == "tool_result":
                        # CRITICAL FIX: Use deduplication context to resolve tool_use_id
                        raw_tool_id = block.get("tool_use_id")
                        sanitized_tool_id = _resolve_tool_result_id(raw_tool_id, dedup_ctx) if raw_tool_id else raw_tool_id
                        
                        # Properly parse list content vs string content
                        block_content = block.get("content", "")
                        if isinstance(block_content, list):
                            c_str = "\n".join(
                                part.get("text", "")
                                for part in block_content
                                if isinstance(part, dict) and part.get("type") == "text" and "text" in part
                            )
                        else:
                            c_str = str(block_content)
                            
                        openai_messages.append({
                            "role": "tool",
                            "tool_call_id": sanitized_tool_id,
                            "content": c_str
                        })

                # Build the message based on what we found
                if tool_calls:
                    # Assistant message with tool calls
                    openai_messages.append({
                        "role": "assistant",
                        "content": " ".join(text_parts) if text_parts else None,
                        "tool_calls": tool_calls
                    })
                elif text_parts:
                    # Regular message with text
                    m["content"] = " ".join(text_parts)
                    openai_messages.append(m)
                # else: only tool_result blocks, already added to openai_messages
            elif role != "tool":
                openai_messages.append(m)

        # Validate: Final messages must have at least one user/assistant message (not just system)
        # This catches edge cases where all messages were filtered out during processing
        has_user_or_assistant = any(
            msg.get("role") in ["user", "assistant"]
            for msg in openai_messages
        )
        if not has_user_or_assistant:
            raise ValueError("messages: must contain at least one user or assistant message")

        # 4. Tool Mapping (for Claude Code CLI compatibility)
        tools = body.get("tools")
        openai_tools = []
        if tools:
            for t in tools:
                tool_type = t.get("type", "")

                # Already in OpenAI format (type="function")
                if tool_type == "function":
                    openai_tools.append(t)

                # Anthropic format with input_schema
                elif "input_schema" in t:
                    openai_tools.append({
                        "type": "function",
                        "function": {
                            "name": t.get("name"),
                            "description": t.get("description", ""),
                            "parameters": t.get("input_schema")
                        }
                    })

                # Anthropic built-in tools (web_search_20250305, bash_20241022, etc.)
                elif tool_type.startswith("web_search"):
                    # Note: max_uses, allowed_domains, blocked_domains are Anthropic-specific
                    # and not supported by vLLM - they will be ignored
                    logger.debug(f"Converting Anthropic web_search tool (type: {tool_type})")
                    openai_tools.append({
                        "type": "function",
                        "function": {
                            "name": t.get("name", "web_search"),
                            "description": t.get("description", "Search the web for current information"),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "query": {
                                        "type": "string",
                                        "description": "The search query"
                                    }
                                },
                                "required": ["query"]
                            }
                        }
                    })

                elif tool_type.startswith("bash"):
                    logger.debug(f"Converting Anthropic bash tool (type: {tool_type})")
                    openai_tools.append({
                        "type": "function",
                        "function": {
                            "name": t.get("name", "bash"),
                            "description": t.get("description", "Execute bash commands in a persistent session"),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "command": {
                                        "type": "string",
                                        "description": "The bash command to run"
                                    },
                                    "restart": {
                                        "type": "boolean",
                                        "description": "Set to true to restart the bash session"
                                    }
                                },
                                "required": ["command"]
                            }
                        }
                    })

                elif tool_type.startswith("text_editor"):
                    logger.debug(f"Converting Anthropic text_editor tool (type: {tool_type})")
                    openai_tools.append({
                        "type": "function",
                        "function": {
                            "name": t.get("name", "text_editor"),
                            "description": t.get("description", "Edit text files"),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "command": {
                                        "type": "string",
                                        "description": "The editor command (view, create, str_replace, insert, undo_edit)"
                                    },
                                    "path": {
                                        "type": "string",
                                        "description": "Path to the file"
                                    }
                                },
                                "required": ["command", "path"]
                            }
                        }
                    })

                elif tool_type.startswith("computer"):
                    logger.debug(f"Converting Anthropic computer tool (type: {tool_type})")
                    openai_tools.append({
                        "type": "function",
                        "function": {
                            "name": t.get("name", "computer"),
                            "description": t.get("description", "Computer control tool"),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "action": {
                                        "type": "string",
                                        "description": "The action to perform"
                                    }
                                },
                                "required": ["action"]
                            }
                        }
                    })

                else:
                    # Unknown tool type - log warning and skip to avoid vLLM validation errors
                    logger.warning(f"Unknown tool type '{tool_type}' for tool '{t.get('name')}' - skipping. "
                                   f"If this is a custom tool, ensure it uses 'input_schema' format.")
                    continue

        # 5. TokenGuard: Calculate dynamic tool overhead
        # Dynamic tool overhead: 100 tokens base + 50 per parameter
        if openai_tools:
            tool_overhead = 0
            for tool in openai_tools:
                tool_overhead += 100  # Base overhead
                func = tool.get("function", {})
                params = func.get("parameters", {}).get("properties", {})
                tool_overhead += len(params) * 50
            body["__tool_overhead_tokens__"] = tool_overhead

        # Unified clamping (single pass, 5% safety margin)
        original_max_tokens = body.get("max_tokens")
        body = self.clamp_max_tokens(body, self.max_context)
        clamped_max_tokens = body.get("max_tokens")

        logger.info(f"TokenBudget: original={original_max_tokens}, default={self.default_max_tokens}, clamped={clamped_max_tokens}")

        # Fix message ordering for Mistral's strict role transition validation
        # Mistral enforces: user→assistant, assistant→tool, tool→assistant
        # Problem: Claude format can have user messages with tool_result blocks,
        # which get converted to role='tool'. If previous message was 'user',
        # we get user→tool which is invalid for Mistral.
        # Fix: Insert empty assistant message before tool messages if needed.
        openai_messages = self._fix_mistral_message_order(openai_messages)

        # 6. Tool Choice Conversion (Anthropic → OpenAI)
        tool_choice_param = body.get("tool_choice")
        openai_tool_choice = self._convert_tool_choice(tool_choice_param, openai_tools)

        # Build extra_body
        extra_body = {}
        if self.thinking_requested:
            extra_body["enable_thinking"] = True

        # Log tool choice for debugging
        if openai_tool_choice and openai_tool_choice != "auto":
            if isinstance(openai_tool_choice, dict):
                tool_name = openai_tool_choice.get("function", {}).get("name")
                logger.info(f"Tool choice: forced '{tool_name}'")
            else:
                logger.info(f"Tool choice: {openai_tool_choice}")

        refined = {
            "model": body.get("model"),
            "messages": openai_messages,
            "stream": body.get("stream", False),
            "max_tokens": clamped_max_tokens,
            "temperature": body.get("temperature", 0.7),
            "tools": openai_tools if openai_tools else None,
            "tool_choice": openai_tool_choice,
            "extra_body": extra_body if extra_body else None
        }
        # vLLM only emits a final usage chunk in streams when asked; without it
        # Claude Code never sees real input token counts and mis-tracks context.
        if refined["stream"]:
            refined["stream_options"] = {"include_usage": True}
        return refined

    def _convert_tool_choice(self, tool_choice: Any, openai_tools: list) -> Union[str, Dict, None]:
        """
        Convert Anthropic tool_choice to OpenAI format.

        Anthropic formats:
        - "auto": Let model decide
        - "any": Force any tool use → OpenAI "required"
        - {"type": "tool", "name": "tool_name"}: Force specific tool
        - None or missing: Default to "auto" if tools present

        OpenAI formats:
        - "auto": Model decides
        - "none": Never use tools
        - "required": Must use a tool (OpenAI extension, vLLM supports via guided_decoding)
        - {"type": "function", "function": {"name": "..."}}: Specific tool

        Args:
            tool_choice: Client-provided tool_choice (Anthropic or OpenAI format)
            openai_tools: List of tools in OpenAI format

        Returns:
            OpenAI-compatible tool_choice value
        """
        if not openai_tools:
            return None

        if tool_choice is None:
            return "auto"

        # Already in OpenAI format (string or dict)
        if isinstance(tool_choice, str):
            if tool_choice in ["auto", "none", "required"]:
                return tool_choice
            # Anthropic's "any" → OpenAI's "required"
            if tool_choice == "any":
                return "required"

        # Anthropic format: {"type": "tool", "name": "..."}
        if isinstance(tool_choice, dict):
            if tool_choice.get("type") == "tool":
                tool_name = tool_choice.get("name")
                # Validate tool exists in tools list
                if tool_name:
                    tool_exists = any(
                        t.get("function", {}).get("name") == tool_name
                        for t in openai_tools
                    )
                    if tool_exists:
                        return {
                            "type": "function",
                            "function": {"name": tool_name}
                        }
                    else:
                        logger.warning(f"tool_choice references non-existent tool '{tool_name}', falling back to 'auto'")
                        return "auto"
            # Already OpenAI format: {"type": "function", "function": {...}}
            elif tool_choice.get("type") == "function":
                # Validate for OpenAI format too
                tool_name = tool_choice.get("function", {}).get("name")
                if tool_name:
                    tool_exists = any(
                        t.get("function", {}).get("name") == tool_name
                        for t in openai_tools
                    )
                    if tool_exists:
                        return tool_choice
                    else:
                        logger.warning(f"tool_choice references non-existent tool '{tool_name}', falling back to 'auto'")
                        return "auto"

        # Fallback to auto for unknown formats
        logger.warning(f"Unknown tool_choice format: {tool_choice}, defaulting to 'auto'")
        return "auto"

    def _fix_mistral_message_order(self, messages: list) -> list:
        """
        Fix message ordering for Mistral's strict role transition validation.

        Mistral (via mistral_common validator) enforces these role transitions:
        - user → assistant, system, user (NOT tool)
        - assistant → assistant, user, tool
        - tool → assistant, tool, user
        - system → user, assistant, system

        Problem: In rare edge cases, messages might have invalid transitions.

        Solution: Validate transitions and insert assistant acknowledgment if needed.

        Args:
            messages: List of OpenAI format messages

        Returns:
            Fixed message list with valid role transitions
        """
        if not messages or len(messages) < 2:
            return messages

        fixed = []
        prev_role = None

        for msg in messages:
            current_role = msg.get("role")

            # Check for invalid user→tool transition (should never happen now)
            if prev_role == "user" and current_role == "tool":
                logger.warning("Unexpected user→tool transition detected - inserting assistant acknowledgment")
                fixed.append({
                    "role": "assistant",
                    "content": "Acknowledged."
                })

            fixed.append(msg)
            prev_role = current_role

        return fixed

    def normalize_response(self, resp: dict) -> dict:
        """Standard JSON response normalization."""
        # Ensure usage invariants
        usage = resp.get("usage") or {}
        input_tokens = usage.get("prompt_tokens") or usage.get("input_tokens") or self.estimated_input_tokens
        output_tokens = usage.get("completion_tokens") or usage.get("output_tokens") or 1
        usage_obj = {"input_tokens": input_tokens, "output_tokens": output_tokens}

        if "choices" in resp:
            for choice in resp["choices"]:
                msg = choice.get("message", {})
                content = msg.get("content") or ""
                reasoning = msg.get("reasoning") or msg.get("thinking") or ""
                had_content = bool(content)

                # If no content but reasoning exists, move it
                if not content and reasoning:
                    content = reasoning
                    msg["content"] = content

                msg.pop("reasoning", None)
                msg.pop("thinking", None)

                # Strip <think>...</think> XML tags if thinking not requested
                if had_content and not self.thinking_requested:
                    import re
                    # Remove <think>...</think> tags and their content
                    content = re.sub(r'<think>.*?</think>\s*', '', content, flags=re.DOTALL)
                    # Also handle unclosed </think> tags
                    content = re.sub(r'</think>\s*', '', content)

                    # Remove reasoning patterns (aggressive filtering for Nemotron-3)
                    # Restrict to only run on Nemotron models to prevent destroying long-form responses on Laguna-S and Qwen
                    model_name = resp.get("model", "").lower()
                    if "nemotron" in model_name:
                        # Pattern 1: "User asks/said..." at start
                        content = re.sub(r'^(The user (asks?|said?|wants?|requests?)|User (asks?|said?)):.*?\n\n', '', content, flags=re.DOTALL)
                        content = re.sub(r'^(The user (asks?|said?|wants?|requests?)|User (asks?|said?)):.*?(?=\n[A-Z0-9])', '', content)

                        # Pattern 2: Remove "We need to..." / "We'll..." / "Let's..." thinking
                        content = re.sub(r'^We (need to|must|should|will|\'ll).*?\.\s*', '', content, flags=re.MULTILINE)
                        content = re.sub(r'^Let\'s.*?\.\s*', '', content, flags=re.MULTILINE)
                        content = re.sub(r'^I (will|\'ll|should|must).*?\.\s*', '', content, flags=re.MULTILINE)

                        # Pattern 3: If starts with meta-commentary, extract just the answer after double newline
                        if re.match(r'^(Okay|Hmm|So|The user|User|We|I will|I\'ll|First)', content):
                            if "\n\n" in content:
                                parts = content.split("\n\n")
                                # Get the last substantial part
                                for part in reversed(parts):
                                    if part.strip() and not re.match(r'^(We|I will|I\'ll|Let\'s|The user)', part):
                                        content = part.strip()
                                        break

                    msg["content"] = content.strip()

        if self.incoming_protocol == "anthropic":
            content = []
            stop_reason = "end_turn"

            if "choices" in resp:
                m = resp["choices"][0]["message"]
                choice = resp["choices"][0]

                # Add tool_use blocks
                tool_calls = m.get("tool_calls", [])
                for tc in tool_calls:
                    try:
                        args_str = tc["function"]["arguments"]
                        args = json.loads(args_str)
                    except:
                        args = {}
                    content.append({"type": "tool_use", "id": tc["id"], "name": tc["function"]["name"], "input": args})

                # Add text content ONLY if no tools are present
                # Claude Code CLI has issues when text blocks appear with tool_use
                if not tool_calls and m.get("content"):
                    content.append({"type": "text", "text": m["content"]})

                # Set stop_reason based on finish_reason
                finish_reason = choice.get("finish_reason", "stop")
                if tool_calls or finish_reason == "tool_calls":
                    stop_reason = "tool_use"
                elif finish_reason == "length":
                    stop_reason = "max_tokens"
                elif finish_reason in ["stop", "end_turn"]:
                    stop_reason = "end_turn"

            # Protocol Invariant: Never return empty content
            if not content:
                content = [{"type": "text", "text": " "}]

            return {
                "id": self.message_id,
                "type": "message",
                "role": "assistant",
                "content": content,
                "model": resp.get("model"),
                "stop_reason": stop_reason,
                "stop_sequence": None,
                "usage": usage_obj
            }
        return resp

    async def stream(self, client: Any, target_url: str, request: dict) -> AsyncGenerator[bytes, None]:
        """
        STATE-DRIVEN EMITTER:
        Guarantees the exact SSE sequence required by Anthropic SDKs.
        """
        if self.incoming_protocol != "anthropic":
            async for chunk in super().stream(client, target_url, request): yield chunk
            return

        def sse(event_type, data):
            return f"event: {event_type}\ndata: {json.dumps(data)}\n\n".encode()

        # STATE 1: message_start
        yield sse("message_start", {
            "type": "message_start",
            "message": {
                "id": self.message_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": request.get("model"),
                "usage": {"input_tokens": self.estimated_input_tokens, "output_tokens": 0}
            }
        })

        content_sent = False
        final_usage = {"prompt_tokens": self.estimated_input_tokens, "completion_tokens": 0}
        tool_use_detected = False
        content_block_started = False
        buffered_text_chunks = []  # Buffer text until we know if tools are present
        in_think_block = False  # Track if we're inside <think>...</think> tags

        # Tool call accumulator - maps index to accumulated tool call data
        tool_calls_by_index = {}  # {0: {"id": "...", "name": "...", "arguments": "..."}, ...}

        # STATE 2 & 3: Stream processing (will send content_block_start based on what we see)
        async with client.stream("POST", target_url, json=request, timeout=None) as response:
            # Check HTTP status before processing
            if response.status_code != 200:
                try:
                    error_text = await response.aread()
                    error_msg = error_text.decode('utf-8')
                except:
                    error_msg = f"HTTP {response.status_code}"

                logger.error(f"vLLM stream error: {error_msg}")
                # Send error event for Claude Code CLI compatibility
                yield sse("error", {
                    "type": "error",
                    "error": {
                        "type": "api_error",
                        "message": error_msg
                    }
                })
                return

            async for line in response.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]": continue

                try:
                    chunk = json.loads(line[6:])
                    # Final usage chunk (stream_options.include_usage) has empty
                    # choices; capture it before touching choices[0].
                    if chunk.get("usage"):
                        final_usage = chunk["usage"]
                    if not chunk.get("choices"):
                        continue
                    delta = chunk["choices"][0].get("delta", {})
                    choice = chunk["choices"][0]

                    # Check for tool_calls (vLLM streams them incrementally)
                    tool_calls = delta.get("tool_calls", [])
                    if tool_calls:
                        tool_use_detected = True
                        # Accumulate tool call chunks by index
                        for tc in tool_calls:
                            idx = tc.get("index", 0)
                            if idx not in tool_calls_by_index:
                                tool_calls_by_index[idx] = {
                                    "id": tc.get("id"),
                                    "type": tc.get("type", "function"),
                                    "function": {"name": None, "arguments": ""}
                                }

                            # Accumulate id if present
                            if "id" in tc:
                                tool_calls_by_index[idx]["id"] = tc["id"]

                            # Accumulate function details
                            if "function" in tc:
                                func = tc["function"]
                                if "name" in func and func["name"] is not None:
                                    tool_calls_by_index[idx]["function"]["name"] = func["name"]
                                if "arguments" in func:
                                    tool_calls_by_index[idx]["function"]["arguments"] += func["arguments"]

                        continue  # Don't send text, accumulate tools

                    if "text" in delta and "content" not in delta: delta["content"] = delta.pop("text")

                    # CRITICAL: Don't process text if we've already detected tool calls
                    # This happens when tool_calls appear in earlier chunks
                    if tool_use_detected or choice.get("finish_reason") == "tool_calls":
                        tool_use_detected = True
                        continue

                    # Process text content
                    if not self.thinking_requested:
                        if "reasoning" in delta or "thinking" in delta: continue
                        if content_sent == False and delta.get("content", "").startswith("Okay,"): continue

                    text = delta.get("content", "")
                    if text:
                        # CRITICAL FIX: Properly handle <think>...</think> blocks
                        # For Qwen models that wrap reasoning in think tags before tool calls,
                        # we need to skip ALL content inside these blocks (not just the tags)
                        if not self.thinking_requested:
                            import re
                            # Track state across chunks
                            if "<think>" in text:
                                in_think_block = True

                            # If we're in a think block, skip this content entirely
                            if in_think_block:
                                # Check if this chunk closes the think block
                                if "</think>" in text:
                                    in_think_block = False
                                    # Extract any text AFTER the closing tag
                                    import re
                                    match = re.search(r'</think>\s*(.*)', text, re.DOTALL)
                                    if match:
                                        text = match.group(1).strip()
                                        if not text:
                                            continue
                                    else:
                                        continue
                                else:
                                    # Still inside think block, skip this entire chunk
                                    continue
                            elif "</think>" in text:
                                # Safeguard: if </think> is in text but in_think_block was False,
                                # strip it and extract text after it.
                                import re
                                match = re.search(r'</think>\s*(.*)', text, re.DOTALL)
                                if match:
                                    text = match.group(1).strip()
                                    if not text:
                                        continue
                                else:
                                    continue

                        if text:
                            # Buffer text (will be sent only if no tools detected)
                            buffered_text_chunks.append(text)

                    if "usage" in chunk and chunk["usage"]:
                        final_usage = chunk["usage"]

                except json.JSONDecodeError as e:
                    logger.warning(f"JSON decode error in stream chunk: {e}, line: {line[:100]}")
                    continue
                except (KeyError, IndexError) as e:
                    logger.warning(f"Missing field in chunk: {e}")
                    continue
                except Exception as e:
                    logger.error(f"Unexpected streaming error: {e}")
                    # Don't silently continue - log and potentially fail
                    continue

        # STATE 4: Decide what to send based on tool detection
        if tool_use_detected and tool_calls_by_index:
            # Tool calls detected - send ONLY tool_use blocks with proper streaming format
            for idx in sorted(tool_calls_by_index.keys()):
                tc = tool_calls_by_index[idx]
                try:
                    # Extract tool call details with proper error handling
                    tool_id = tc.get("id")
                    if not tool_id:
                        # vLLM doesn't always send IDs in streaming mode for some models (e.g., Mistral)
                        # Generate a deterministic ID based on index and function name
                        function = tc.get("function", {})
                        tool_name = function.get("name", "unknown")
                        tool_id = f"call_{tool_name}_{idx}"
                        logger.debug(f"Generated tool_call_id for streaming: {tool_id}")
                        tc["id"] = tool_id  # Update the dict so we have it for later

                    function = tc.get("function", {})
                    tool_name = function.get("name")
                    if not tool_name:
                        logger.error(f"Tool call missing 'name' at index {idx}")
                        continue

                    # CRITICAL FIX: Send empty input in content_block_start
                    # per Anthropic SSE spec: https://docs.anthropic.com/en/api/streaming
                    yield sse("content_block_start", {
                        "type": "content_block_start",
                        "index": idx,
                        "content_block": {
                            "type": "tool_use",
                            "id": tool_id,
                            "name": tool_name,
                            "input": {}  # MUST be empty - actual input comes via input_json_delta
                        }
                    })

                    # Send accumulated arguments as input_json_delta event
                    # Claude Code CLI expects this incremental format
                    args_str = function.get("arguments", "")
                    if args_str:
                        yield sse("content_block_delta", {
                            "type": "content_block_delta",
                            "index": idx,
                            "delta": {
                                "type": "input_json_delta",
                                "partial_json": args_str
                            }
                        })

                    yield sse("content_block_stop", {"type": "content_block_stop", "index": idx})

                except Exception as e:
                    logger.error(f"Failed to process tool call at index {idx}: {e}")
                    continue

            # Set stop_reason to tool_use
            stop_reason_final = "tool_use"
            content_sent = True
        else:
            # No tools - send buffered text
            if buffered_text_chunks:
                # Send content_block_start
                yield sse("content_block_start", {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""}
                })
                content_block_started = True

                # Send all buffered text as deltas
                for text in buffered_text_chunks:
                    yield sse("content_block_delta", {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": text}
                    })

                content_sent = True

            # STATE 4b: Protocol Invariant Enforcement (text mode fallback)
            if not content_sent:
                if not content_block_started:
                    yield sse("content_block_start", {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "text", "text": ""}
                    })
                    content_block_started = True
                yield sse("content_block_delta", {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": " "}
                })

            # STATE 5: Termination sequence (text mode)
            if content_block_started:
                yield sse("content_block_stop", {"type": "content_block_stop", "index": 0})
            stop_reason_final = "end_turn"

        # STATE 6: Final message_delta and message_stop
        
        output_tokens = final_usage.get("completion_tokens") or 1
        delta_usage = {"output_tokens": output_tokens}
        real_input = final_usage.get("prompt_tokens") or final_usage.get("input_tokens")
        if real_input:
            delta_usage["input_tokens"] = real_input
        yield sse("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason_final, "stop_sequence": None},
            "usage": delta_usage
        })

        yield sse("message_stop", {"type": "message_stop"})
