#!/usr/bin/env python3
"""
LLM Orchestrator: High-Performance Hugging Face Downloader

Uses Hugging Face Xet for maximum throughput on large LLM models.

Author: Anil Srirangapatna Nagesh
Version: 1.0
Created: 2026-04-27
"""

import os
import sys
import shutil
import argparse
from pathlib import Path

# Enable Hugging Face's current high-performance Xet transfer path before
# importing huggingface_hub.  setdefault preserves an operator's explicit
# choice to disable or tune it in the environment.
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

from huggingface_hub import snapshot_download, hf_hub_download

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from llm_adapter.utils.config_loader import load_config, ConfigError

def get_config():
    """Load configuration using the config loader."""
    try:
        return load_config(project_root=PROJECT_ROOT, validate=False)
    except ConfigError as e:
        print(f"Error loading config: {e}")
        print("\nTip: Set LLM_CONFIG environment variable to specify model config:")
        print("  LLM_CONFIG=config/config-qwen.yaml python3 scripts/setup/hf_downloader.py")
        sys.exit(1)

def check_disk_space(path, required_gb=100):
    """Ensure there's enough space before starting a 70GB+ download."""
    # Hugging Face creates its cache lazily.  The preflight check runs before
    # ``snapshot_download()``, so create the selected cache/download directory
    # first rather than failing when this is the first model on the host.
    download_path = Path(path).expanduser()
    download_path.mkdir(parents=True, exist_ok=True)
    stat = shutil.disk_usage(download_path)
    free_gb = stat.free / (1024**3)
    if free_gb < required_gb:
        print(f"Warning: Only {free_gb:.1f}GB free. Model may require ~{required_gb}GB.")
        return False
    return True

def download_gguf_file(model_id, filename, token=None):
    """
    Downloads a single GGUF file from a HuggingFace repo.
    """
    print(f"--- Starting GGUF Download ---")
    print(f"Repo: {model_id}")
    print(f"File: {filename}")
    print(f"Engine: Hugging Face Hub")
    print(f"Resume: Enabled (safe to interrupt and restart)")

    # Estimate size based on quantization
    size_estimates = {
        "Q2_K": "~25-30GB",
        "Q3_K": "~30-35GB",
        "Q4_K": "~38-45GB",
        "Q5_K": "~45-50GB",
        "Q6_K": "~50-55GB",
        "Q8_0": "~65-70GB",
    }
    quant = next((q for q in size_estimates.keys() if q in filename), "Unknown")
    estimated_size = size_estimates.get(quant, "Unknown")
    print(f"Quantization: {quant}")
    print(f"Estimated Size: {estimated_size}")
    print(f"\nDownloading single file (GGUF)...")
    print(f"Download location: ~/.cache/huggingface/hub/")
    print()

    try:
        path = hf_hub_download(
            repo_id=model_id,
            filename=filename,
            token=token,
            resume_download=True,
        )
        print(f"\n{'='*70}")
        print(f"✓ Success! GGUF file downloaded to:")
        print(f"  {path}")
        print(f"{'='*70}\n")
        print("You can now start the model with:")
        print(f"  LLM_CONFIG=config/config-ripple-65b-gguf.yaml uv run python scripts/setup/llm_manager.py start")
        print()
        return path
    except Exception as e:
        print(f"\n{'='*70}")
        print(f"✗ Error downloading GGUF file: {e}")
        print(f"{'='*70}\n")

        if "401" in str(e) or "403" in str(e):
            print("Authentication error. Try setting HF_TOKEN:")
            print("  export HF_TOKEN=hf_your_token_here")

        sys.exit(1)


def download_model(model_id, local_dir=None, token=None, filename=None):
    """
    Downloads the model using Hugging Face Xet for maximum speed.
    If filename is specified, downloads only that GGUF file.
    """
    # If filename specified, this is a GGUF single-file download
    if filename:
        return download_gguf_file(model_id, filename, token)

    print(f"--- Starting Download ---")
    print(f"Model: {model_id}")
    print(f"Engine: Hugging Face Xet high-performance mode (16 workers)")
    print(f"Resume: Enabled (safe to interrupt and restart)")

    # Estimate size
    size_estimates = {
        "Qwen/Qwen3.5-122B-A10B": "~200GB",
        "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8": "~70GB",
        "LiquidAI/LFM2.5-24B-A2B": "~48GB (BF16)",
    }
    estimated_size = size_estimates.get(model_id, "Large")
    print(f"Estimated Size: {estimated_size}")
    print(f"\nThis may take 30-60 minutes depending on network speed...")
    print(f"Download location: {local_dir or '~/.cache/huggingface/hub'}")
    print()

    try:
        path = snapshot_download(
            repo_id=model_id,
            local_dir=local_dir,
            token=token,
            max_workers=16,  # Optimized for high-bandwidth connections
            resume_download=True,
            # Ignore files that aren't needed for vLLM
            ignore_patterns=["*.msgpack", "*.h5", "*.ot", "onnx/*"],
        )
        print(f"\n{'='*70}")
        print(f"✓ Success! Model downloaded to: {path}")
        print(f"{'='*70}\n")
        print("You can now start the model with:")
        print(f"  LLM_CONFIG=config/config-qwen.yaml python3 scripts/setup/llm_manager.py start")
        print()
        return path
    except Exception as e:
        print(f"\n{'='*70}")
        print(f"✗ Error downloading model: {e}")
        print(f"{'='*70}\n")

        if "401" in str(e) or "403" in str(e):
            print("Authentication error. Try setting HF_TOKEN:")
            print("  export HF_TOKEN=hf_your_token_here")
            print("  python3 scripts/setup/hf_downloader.py --model \"Qwen/Qwen3.5-122B-A10B\"")
        elif "LocalEntryNotFoundError" in str(type(e)):
            print("Model not found locally. Download may have been interrupted.")
            print("Resume with the same command - downloads will continue from where they stopped.")

        sys.exit(1)

def main():
    parser = argparse.ArgumentParser(
        description="High-Speed HF Model Downloader for LLM Orchestrator",
        epilog="""
Examples:
  # Download model from current config (uses LLM_CONFIG env var):
  LLM_CONFIG=config/config-qwen.yaml python3 scripts/setup/hf_downloader.py

  # Download specific model (override config):
  python3 scripts/setup/hf_downloader.py --model "Qwen/Qwen3.5-122B-A10B"

  # Download with HF token:
  HF_TOKEN=hf_xxx python3 scripts/setup/hf_downloader.py --model "Qwen/Qwen3.5-122B-A10B"
        """
    )
    parser.add_argument("--model", help="Hugging Face model ID (overrides config)")
    parser.add_argument("--token", help="HF Access Token (or set HF_TOKEN env var)")
    parser.add_argument("--path", help="Local download path (default: ~/.cache/huggingface)")
    parser.add_argument("--force", action="store_true", help="Skip disk space check")

    args = parser.parse_args()
    config = get_config()

    # Priority: CLI Arg > Config
    model_id = args.model or config["model"]["id"]
    local_path = args.path or config["model"].get("path")
    token = args.token or os.environ.get("HF_TOKEN")
    filename = config["model"].get("filename")  # For GGUF files

    print(f"\n{'='*70}")
    print("LLM Orchestrator - Model Downloader")
    print(f"{'='*70}")
    print(f"Model: {model_id}")
    if filename:
        print(f"File: {filename} (GGUF)")
    if os.environ.get("LLM_CONFIG"):
        print(f"Config: {os.environ.get('LLM_CONFIG')}")
    print(f"{'='*70}\n")

    # Safety check (GGUF files are typically smaller)
    download_root = local_path if local_path else os.path.expanduser("~/.cache/huggingface")
    if not args.force:
        required_space = 50 if filename else 200  # GGUF files ~50GB, full models ~200GB
        check_disk_space(download_root, required_gb=required_space)

    download_model(model_id, local_dir=local_path, token=token, filename=filename)

if __name__ == "__main__":
    main()
