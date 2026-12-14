"""
Adapter Factory for LLM Orchestrator

Dynamically selects and instantiates the appropriate adapter based on
model name patterns from configuration.

Supported Adapters:
- ClaudeAdapter: For Claude-style requests
- QwenAdapter: For Qwen models with thinking mode
- NemotronAdapter: For NVIDIA Nemotron models
- OpenAIAdapter: Fallback for standard OpenAI-compatible requests

Author: Anil Srirangapatna Nagesh
Version: 2.0
"""

import logging
import re
from pathlib import Path
from typing import Union

from .claude_adapter import ClaudeAdapter
from .gemma_adapter import GemmaAdapter
from .openai_adapter import OpenAIAdapter
from .nemotron_adapter import NemotronAdapter
from .qwen_adapter import QwenAdapter
from .mistral_adapter import MistralAdapter
from .laguna_adapter import LagunaAdapter
from .k2_horizon_adapter import K2HorizonAdapter
from .gguf_adapter import GGUFAdapter
from .karpo_adapter import KarpoAdapter

from llm_adapter.utils.config_loader import load_config, ConfigError

PROJECT_ROOT = Path(__file__).parent.parent.parent.parent

logger = logging.getLogger("adapter-factory")

# Load configuration at module level
try:
    config = load_config(project_root=PROJECT_ROOT, validate=False)  # Skip validation for speed
    RULES = config.get("model_rules", [])
    MAX_CONTEXT = config.get("inference", {}).get("max_model_len", 900000)

    # Global inference defaults (fallback for all adapters)
    INFERENCE_DEFAULT_MAX_TOKENS = config.get("inference", {}).get("default_max_tokens", 32768)
    INFERENCE_MAX_OUTPUT_TOKENS = config.get("inference", {}).get("max_output_tokens", 32768)

    # Extract adapter-specific settings
    QWEN_ADAPTER_CONFIG = config.get("qwen_adapter", {})
    NEMOTRON_ADAPTER_CONFIG = config.get("nemotron_adapter", {})
    CLAUDE_ADAPTER_CONFIG = config.get("claude_adapter", {})
    GEMMA_ADAPTER_CONFIG = config.get("gemma_adapter", {})
    MISTRAL_ADAPTER_CONFIG = config.get("mistral_adapter", {})
    LAGUNA_ADAPTER_CONFIG = config.get("laguna_adapter", {})
    FALCON_MAMBA_ADAPTER_CONFIG = config.get("falcon_mamba_adapter", {})
    GGUF_ADAPTER_CONFIG = config.get("gguf_adapter", {})
    KARPO_ADAPTER_CONFIG = config.get("karpo_adapter", {})

    logger.info(f"Adapter factory initialized with {len(RULES)} routing rules")
    logger.info(f"Max context: {MAX_CONTEXT:,} tokens")
    logger.info(f"Default max tokens: {INFERENCE_DEFAULT_MAX_TOKENS:,}")

except ConfigError as e:
    logger.error(f"Failed to load config: {e}")
    # Fallback to defaults
    RULES = []
    MAX_CONTEXT = 32768
    INFERENCE_DEFAULT_MAX_TOKENS = 32768
    INFERENCE_MAX_OUTPUT_TOKENS = 32768
    QWEN_ADAPTER_CONFIG = {}
    NEMOTRON_ADAPTER_CONFIG = {}
    CLAUDE_ADAPTER_CONFIG = {}
    GEMMA_ADAPTER_CONFIG = {}
    MISTRAL_ADAPTER_CONFIG = {}
    LAGUNA_ADAPTER_CONFIG = {}
    FALCON_MAMBA_ADAPTER_CONFIG = {}
    GGUF_ADAPTER_CONFIG = {}
    KARPO_ADAPTER_CONFIG = {}
    logger.warning("Using default adapter configuration")


def get_adapter(
    model_id: str
) -> Union[ClaudeAdapter, NemotronAdapter, OpenAIAdapter]:
    """
    Dynamically select and instantiate the appropriate adapter.

    Pattern-based routing uses regex matching against model_id.
    First matching rule wins.

    Args:
        model_id: Model identifier from client request

    Returns:
        Instantiated adapter object

    Examples:
        >>> adapter = get_adapter("claude-opus-4")
        >>> assert isinstance(adapter, ClaudeAdapter)

        >>> adapter = get_adapter("qwen-3.5-122b")
        >>> assert isinstance(adapter, QwenAdapter)  # When implemented

        >>> adapter = get_adapter("nemotron-3-super")
        >>> assert isinstance(adapter, NemotronAdapter)
    """
    selected_type = "openai"  # Default fallback

    # Match against routing rules
    for rule in RULES:
        pattern = rule.get("pattern", "")
        if re.search(pattern, model_id, re.IGNORECASE):
            selected_type = rule.get("adapter", "openai")
            logger.debug(f"Model '{model_id}' matched pattern '{pattern}' → {selected_type}")
            break

    # Instantiate the selected adapter with configuration
    if selected_type == "claude":
        adapter = ClaudeAdapter(
            max_context=MAX_CONTEXT,
            **CLAUDE_ADAPTER_CONFIG  # Pass adapter-specific settings
        )

    elif selected_type == "qwen":
        # Extract Qwen-specific settings
        sampling_profiles = QWEN_ADAPTER_CONFIG.get("sampling_profiles")
        # Use adapter-specific config, falling back to inference defaults
        default_max_tokens = QWEN_ADAPTER_CONFIG.get("default_max_tokens", INFERENCE_DEFAULT_MAX_TOKENS)
        max_output_tokens = QWEN_ADAPTER_CONFIG.get("max_output_tokens", INFERENCE_MAX_OUTPUT_TOKENS)

        adapter = QwenAdapter(
            max_context=MAX_CONTEXT,
            sampling_profiles=sampling_profiles,
            default_max_tokens=default_max_tokens,
            max_output_tokens=max_output_tokens
        )

    elif selected_type == "gemma":
        # Extract Gemma-specific settings
        default_max_tokens = GEMMA_ADAPTER_CONFIG.get("default_max_tokens", 16384)
        max_output_tokens = GEMMA_ADAPTER_CONFIG.get("max_output_tokens", 65536)

        adapter = GemmaAdapter(
            max_context=MAX_CONTEXT,
            default_max_tokens=default_max_tokens,
            max_output_tokens=max_output_tokens
        )

    elif selected_type == "nemotron":
        adapter = NemotronAdapter(
            max_context=MAX_CONTEXT,
            **NEMOTRON_ADAPTER_CONFIG
        )

    elif selected_type == "mistral":
        default_max_tokens = MISTRAL_ADAPTER_CONFIG.get("default_max_tokens", 16384)
        max_output_tokens = MISTRAL_ADAPTER_CONFIG.get("max_output_tokens", 65536)
        autonomous_system_prompt = MISTRAL_ADAPTER_CONFIG.get("autonomous_system_prompt")

        adapter = MistralAdapter(
            max_context=MAX_CONTEXT,
            default_max_tokens=default_max_tokens,
            max_output_tokens=max_output_tokens,
            autonomous_system_prompt=autonomous_system_prompt
        )

    elif selected_type == "laguna":
        default_max_tokens = LAGUNA_ADAPTER_CONFIG.get("default_max_tokens", 16384)
        max_output_tokens = LAGUNA_ADAPTER_CONFIG.get("max_output_tokens", 65536)

        adapter = LagunaAdapter(
            max_context=MAX_CONTEXT,
            default_max_tokens=default_max_tokens,
            max_output_tokens=max_output_tokens
        )

    elif selected_type == "falcon_mamba":
        # Falcon-Mamba's vLLM slot has an 8,192-token total context.  This
        # keeps TokenGuard's input-aware clamp local to the adapter instead
        # of inheriting the much larger gateway-wide model context.
        adapter = OpenAIAdapter(
            max_context=FALCON_MAMBA_ADAPTER_CONFIG.get("max_context", 8192),
            default_max_tokens=FALCON_MAMBA_ADAPTER_CONFIG.get("default_max_tokens", 2048),
        )

    elif selected_type in {"k2_horizon", "k2-horizon", "k2"}:
        adapter = K2HorizonAdapter(
            max_context=MAX_CONTEXT,
            default_reasoning_effort=config.get("inference", {}).get("default_chat_template_kwargs", {}).get("reasoning_effort", "low"),
        )

    elif selected_type == "gguf":
        default_max_tokens = GGUF_ADAPTER_CONFIG.get("default_max_tokens", 2048)
        max_output_tokens = GGUF_ADAPTER_CONFIG.get("max_output_tokens", 4096)
        n_ctx = GGUF_ADAPTER_CONFIG.get("n_ctx", MAX_CONTEXT)
        n_gpu_layers = GGUF_ADAPTER_CONFIG.get("n_gpu_layers", -1)
        n_threads = GGUF_ADAPTER_CONFIG.get("n_threads")
        rope_freq_base = GGUF_ADAPTER_CONFIG.get("rope_freq_base")
        rope_freq_scale = GGUF_ADAPTER_CONFIG.get("rope_freq_scale")

        adapter = GGUFAdapter(
            max_context=MAX_CONTEXT,
            default_max_tokens=default_max_tokens,
            n_ctx=n_ctx,
            n_gpu_layers=n_gpu_layers,
            n_threads=n_threads,
            rope_freq_base=rope_freq_base,
            rope_freq_scale=rope_freq_scale
        )

    elif selected_type == "karpo":
        default_max_tokens = KARPO_ADAPTER_CONFIG.get("default_max_tokens", 2048)
        enable_fp8 = KARPO_ADAPTER_CONFIG.get("enable_fp8", False)
        enable_graphs = KARPO_ADAPTER_CONFIG.get("enable_graphs", False)
        enable_triton_attention = KARPO_ADAPTER_CONFIG.get("enable_triton_attention", False)
        checkpoint_path = KARPO_ADAPTER_CONFIG.get("checkpoint_path")

        adapter = KarpoAdapter(
            max_context=MAX_CONTEXT,
            default_max_tokens=default_max_tokens,
            enable_fp8=enable_fp8,
            enable_graphs=enable_graphs,
            enable_triton_attention=enable_triton_attention,
            checkpoint_path=checkpoint_path
        )

    else:  # openai or unknown
        adapter = K2HorizonAdapter(
            max_context=MAX_CONTEXT,
            default_reasoning_effort=config.get("inference", {}).get("default_chat_template_kwargs", {}).get("reasoning_effort", "low"),
        ) if re.search(
            r"(?:^|[-_/])k2[-_]?horizon", model_id, re.IGNORECASE
        ) else OpenAIAdapter(max_context=MAX_CONTEXT)

    logger.info(f"Request routed: '{model_id}' → {adapter.__class__.__name__}")
    return adapter


def reload_config() -> None:
    """
    Reload configuration from disk.

    Useful for dynamic config updates without restarting the gateway.

    Raises:
        ConfigError: If config reload fails
    """
    global config, RULES, MAX_CONTEXT
    global QWEN_ADAPTER_CONFIG, NEMOTRON_ADAPTER_CONFIG, CLAUDE_ADAPTER_CONFIG, GEMMA_ADAPTER_CONFIG, MISTRAL_ADAPTER_CONFIG, LAGUNA_ADAPTER_CONFIG, FALCON_MAMBA_ADAPTER_CONFIG, GGUF_ADAPTER_CONFIG, KARPO_ADAPTER_CONFIG

    logger.info("Reloading adapter factory configuration...")

    try:
        config = load_config(project_root=PROJECT_ROOT, validate=False)
        RULES = config.get("model_rules", [])
        MAX_CONTEXT = config.get("inference", {}).get("max_model_len", 32768)

        QWEN_ADAPTER_CONFIG = config.get("qwen_adapter", {})
        NEMOTRON_ADAPTER_CONFIG = config.get("nemotron_adapter", {})
        CLAUDE_ADAPTER_CONFIG = config.get("claude_adapter", {})
        GEMMA_ADAPTER_CONFIG = config.get("gemma_adapter", {})
        MISTRAL_ADAPTER_CONFIG = config.get("mistral_adapter", {})
        LAGUNA_ADAPTER_CONFIG = config.get("laguna_adapter", {})
        FALCON_MAMBA_ADAPTER_CONFIG = config.get("falcon_mamba_adapter", {})
        GGUF_ADAPTER_CONFIG = config.get("gguf_adapter", {})
        KARPO_ADAPTER_CONFIG = config.get("karpo_adapter", {})

        logger.info(f"Configuration reloaded: {len(RULES)} rules, {MAX_CONTEXT:,} max context")

    except ConfigError as e:
        logger.error(f"Failed to reload config: {e}")
        raise


# Expose public API
__all__ = [
    "get_adapter",
    "reload_config",
]
