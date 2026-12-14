# GGUF Model Setup Guide

The project manager launches the shared `llama-server` executable from `PATH`.
Set `LLAMA_SERVER` to an executable path to use a different installation. A
model requiring a custom architecture needs a server built with that support.

This guide covers setting up and using GGUF quantized models with llm_adapter through llama.cpp or llama-cpp-python.

## What is GGUF?

GGUF (GPT-Generated Unified Format) is a file format for storing models optimized for efficient inference with llama.cpp. Benefits include:

- **Efficient Quantization**: 2-8 bit quantization (vs 16-bit standard)
- **Fast CPU Inference**: Optimized for CPU-only setups
- **GPU Acceleration**: Offload layers to GPU for hybrid inference
- **Small File Sizes**: 4-bit models are ~4× smaller than FP16
- **Wide Compatibility**: Works with llama.cpp, llama-cpp-python, LM Studio, etc.

## Prerequisites

### Hardware Requirements

**Minimum (CPU-only):**
- CPU: Modern x86_64 with AVX2
- RAM: 8GB minimum (16GB+ recommended)
- Storage: 5-50GB (depending on model size)

**Recommended (GPU-accelerated):**
- GPU: NVIDIA with 8GB+ VRAM (RTX 3060, RTX 4060, etc.)
- RAM: 16GB+
- CUDA 11.7+ installed

### Software Requirements

```bash
# Python 3.12+
python --version

# CUDA Toolkit (for GPU acceleration)
nvcc --version  # Should be 11.7 or higher
```

## Installation

### Option 1: Install with pip (Recommended)

```bash
# Install llm_adapter with GGUF support
cd llm_adapter
pip install -e ".[gguf]"

# Verify installation
python -c "from llama_cpp import Llama; print('llama-cpp-python installed')"
```

### Option 2: Install with UV

```bash
cd llm_adapter
uv sync --extra gguf
```

### Option 3: Manual Installation

```bash
# Install llama-cpp-python with GPU support
CMAKE_ARGS="-DGGML_CUDA=on" pip install llama-cpp-python

# Or CPU-only
pip install llama-cpp-python
```

## Downloading GGUF Models

### From HuggingFace

Many models are available in GGUF format on HuggingFace, often from TheBloke:

```bash
# Using huggingface-cli
huggingface-cli download TheBloke/Llama-2-13B-chat-GGUF \
  llama-2-13b-chat.Q4_K_M.gguf \
  --local-dir models/llama-2-13b

# Or using Python
from huggingface_hub import hf_hub_download

model_path = hf_hub_download(
    repo_id="TheBloke/Llama-2-13B-chat-GGUF",
    filename="llama-2-13b-chat.Q4_K_M.gguf",
    local_dir="models/llama-2-13b"
)
```

### Popular GGUF Models

| Model | Repo | Recommended Quant | VRAM |
|-------|------|-------------------|------|
| Llama 2 7B | TheBloke/Llama-2-7B-Chat-GGUF | Q4_K_M | ~5GB |
| Llama 2 13B | TheBloke/Llama-2-13B-chat-GGUF | Q4_K_M | ~8GB |
| Mistral 7B | TheBloke/Mistral-7B-Instruct-v0.2-GGUF | Q5_K_M | ~6GB |
| CodeLlama 13B | TheBloke/CodeLlama-13B-Instruct-GGUF | Q4_K_M | ~8GB |
| Mixtral 8x7B | TheBloke/Mixtral-8x7B-Instruct-v0.1-GGUF | Q4_K_M | ~26GB |

## Configuration

### 1. Create GGUF Config File

```bash
# Copy example config
cp config/config-gguf-example.yaml config/config-gguf-llama2-13b.yaml

# Edit for your model
nano config/config-gguf-llama2-13b.yaml
```

### 2. Configure Model Settings

```yaml
inference_backend: "llama_cpp"

model:
  # Local path to GGUF file
  id: "models/llama-2-13b/llama-2-13b-chat.Q4_K_M.gguf"
  served_model_name: "llama-2-13b-chat"

gguf_adapter:
  n_ctx: 4096              # Context window size
  n_gpu_layers: -1         # -1 = all layers to GPU, 0 = CPU only
  default_max_tokens: 2048
  max_output_tokens: 4096

model_rules:
  - pattern: "llama.*2.*13b"
    adapter: "gguf"
```

### 3. Quantization Selection

Choose quantization based on quality vs size tradeoff:

| Quantization | Bits/Weight | Quality | Use Case |
|--------------|-------------|---------|----------|
| Q2_K | ~2.5 | Lowest | Maximum compression |
| Q3_K_M | ~3-4 | Decent | Small deployments |
| **Q4_K_M** | ~4-5 | **Balanced** | **Recommended default** |
| Q5_K_M | ~5-6 | High | Quality-focused |
| Q6_K | ~6 | Very High | Near full precision |
| Q8_0 | ~8 | Excellent | Minimal quality loss |

## Starting the Backend

### Option 1: Using llama-cpp-python Server

```bash
# GPU-accelerated (recommended)
python -m llama_cpp.server \
  --model models/llama-2-13b/llama-2-13b-chat.Q4_K_M.gguf \
  --n_ctx 4096 \
  --n_gpu_layers -1 \
  --host 0.0.0.0 \
  --port 8000

# CPU-only
python -m llama_cpp.server \
  --model models/llama-2-13b/llama-2-13b-chat.Q4_K_M.gguf \
  --n_ctx 4096 \
  --n_gpu_layers 0 \
  --n_threads 8 \
  --host 0.0.0.0 \
  --port 8000
```

### Option 2: Using llama.cpp Binary

```bash
# Build llama.cpp
git clone https://github.com/ggerganov/llama.cpp
cd llama.cpp
make GGML_CUDA=1  # For GPU support, or just 'make' for CPU

# Run server
./server \
  -m /path/to/model.gguf \
  -c 4096 \
  -ngl -1 \
  --host 0.0.0.0 \
  --port 8000
```

## Starting the Gateway

```bash
# Set config
export LLM_CONFIG=config/config-gguf-llama2-13b.yaml

# Start gateway
python scripts/setup/llm_manager.py start

# Or manually
uvicorn llm_adapter.gateway.server:app \
  --host 0.0.0.0 \
  --port 8888 \
  --reload
```

## Testing

### Basic Health Check

```bash
# Check models endpoint
curl http://localhost:8888/v1/models

# Simple completion
curl http://localhost:8888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-2-13b-chat",
    "messages": [
      {"role": "user", "content": "Hello! How are you?"}
    ],
    "max_tokens": 100
  }'
```

### Python Client

```python
import requests

response = requests.post(
    "http://localhost:8888/v1/chat/completions",
    json={
        "model": "llama-2-13b-chat",
        "messages": [
            {"role": "user", "content": "Explain quantum computing in simple terms."}
        ],
        "max_tokens": 500,
        "temperature": 0.7
    }
)

print(response.json()["choices"][0]["message"]["content"])
```

### Streaming Example

```python
import requests

response = requests.post(
    "http://localhost:8888/v1/chat/completions",
    json={
        "model": "llama-2-13b-chat",
        "messages": [{"role": "user", "content": "Write a short story."}],
        "stream": True,
        "max_tokens": 500
    },
    stream=True
)

for line in response.iter_lines():
    if line:
        print(line.decode('utf-8'))
```

## Performance Tuning

### GPU Layer Offloading

Experiment with `n_gpu_layers` for optimal performance:

```bash
# All layers on GPU (fastest, most VRAM)
--n_gpu_layers -1

# Partial offloading (balanced)
--n_gpu_layers 32

# CPU only (slowest, no VRAM)
--n_gpu_layers 0
```

### CPU Threads

For CPU inference, adjust threads based on your CPU:

```bash
# Use all cores
--n_threads $(nproc)

# Leave some cores free
--n_threads $(($(nproc) - 2))
```

### Batch Size

For better throughput with multiple requests:

```bash
# Increase batch size
--n_batch 512

# Increase concurrent requests
--parallel 4
```

## Extended Context (RoPE Scaling)

To use context beyond the model's native size:

```yaml
gguf_adapter:
  n_ctx: 8192              # 2x native 4096
  rope_freq_scale: 2.0     # Scale factor
  rope_freq_base: 10000.0  # Usually leave default
```

**Note:** Quality may degrade with aggressive scaling (>4x).

## Troubleshooting

### Out of Memory

```bash
# Reduce GPU layers
--n_gpu_layers 20

# Reduce context
--n_ctx 2048

# Use more aggressive quantization (Q3 instead of Q4)
```

### Slow CPU Inference

```bash
# Increase threads
--n_threads 16

# Enable optimizations
--mlock  # Lock model in RAM
```

### Model Not Loading

```bash
# Check file path
ls -lh models/llama-2-13b/llama-2-13b-chat.Q4_K_M.gguf

# Verify GGUF format
file models/llama-2-13b/llama-2-13b-chat.Q4_K_M.gguf

# Check llama-cpp-python version
python -c "import llama_cpp; print(llama_cpp.__version__)"
```

## Advanced: Multi-Model Setup

Run multiple GGUF models simultaneously:

```bash
# Start first model on port 8000
python -m llama_cpp.server \
  --model models/llama-2-7b/model.Q4_K_M.gguf \
  --port 8000 &

# Start second model on port 8001
python -m llama_cpp.server \
  --model models/mistral-7b/model.Q4_K_M.gguf \
  --port 8001 &

# Configure gateway to route to both
```

## References

- [llama.cpp GitHub](https://github.com/ggerganov/llama.cpp)
- [llama-cpp-python Docs](https://llama-cpp-python.readthedocs.io/)
- [TheBloke's GGUF Models](https://huggingface.co/TheBloke)
- [GGUF Specification](https://github.com/ggerganov/ggml/blob/master/docs/gguf.md)

## Next Steps

1. Try different quantization levels to balance quality and size
2. Experiment with context extension using RoPE scaling
3. Set up multiple models for different use cases
4. Monitor performance with `nvidia-smi` (GPU) or `htop` (CPU)
5. Consider using LM Studio or text-generation-webui as alternative backends
