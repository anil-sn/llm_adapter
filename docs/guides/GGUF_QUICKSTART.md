# GGUF Models Quick Start - Ripple-65B Example

This guide shows you how to run GGUF quantized models using llama.cpp backend with the llm_adapter framework.

## Prerequisites

```bash
# Install llama-cpp-python support
pip install -e ".[gguf]"

# Or with uv
uv sync --extra gguf
```

## Step 1: Download the Model

The config file contains all the knowledge about the model. Just run:

```bash
LLM_CONFIG=config/config-ripple-65b-gguf.yaml uv run python scripts/setup/llm_manager.py download
```

This will:
- Read the model repo (`AtomicChat/Ripple-65B-Preview-GGUF`)
- Download the specific quantization (`ripple-65b-preview.Q4_K_M.gguf`)
- Save to `~/.cache/huggingface/hub/`
- Auto-discover the path when starting

### Available Quantizations

Edit `model.filename` in the config to choose a different quantization:

| Quantization | File Size | VRAM | Quality |
|--------------|-----------|------|---------|
| Q2_K | ~27GB | Lowest | Lowest |
| Q3_K_M | ~33GB | Low | Decent |
| **Q4_K_M** | **~40GB** | **Medium** | **Balanced (default)** |
| Q5_K_M | ~47GB | High | High |
| Q6_K | ~54GB | Very High | Very High |
| Q8_0 | ~68GB | Highest | Near-perfect |

## Step 2: Start the Model

```bash
LLM_CONFIG=config/config-ripple-65b-gguf.yaml uv run python scripts/setup/llm_manager.py start
```

This will:
- Auto-discover the downloaded GGUF file
- Start llama.cpp server on port 8000
- Start gateway on port 8888
- Use all 4 GPUs (configured in `replicas.gpu_groups`)

## Step 3: Test the Model

```bash
# Check model is available
curl http://localhost:8888/v1/models

# Send a chat request
curl http://localhost:8888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "ripple-65b-preview",
    "messages": [
      {"role": "user", "content": "Explain quantum computing in simple terms"}
    ],
    "max_tokens": 500
  }'
```

### Python Client

```python
import requests

response = requests.post(
    "http://localhost:8888/v1/chat/completions",
    json={
        "model": "ripple-65b-preview",
        "messages": [
            {"role": "user", "content": "Write a short story about AI"}
        ],
        "max_tokens": 1000,
        "temperature": 0.7
    }
)

print(response.json()["choices"][0]["message"]["content"])
```

## Management Commands

All commands use the same pattern:

```bash
# Download model
LLM_CONFIG=config/config-ripple-65b-gguf.yaml uv run python scripts/setup/llm_manager.py download

# Start model
LLM_CONFIG=config/config-ripple-65b-gguf.yaml uv run python scripts/setup/llm_manager.py start

# Check status
LLM_CONFIG=config/config-ripple-65b-gguf.yaml uv run python scripts/setup/llm_manager.py status

# Stop model
LLM_CONFIG=config/config-ripple-65b-gguf.yaml uv run python scripts/setup/llm_manager.py stop

# Restart model
LLM_CONFIG=config/config-ripple-65b-gguf.yaml uv run python scripts/setup/llm_manager.py restart
```

## Configuration Tuning

The config file (`config/config-ripple-65b-gguf.yaml`) contains all tunable parameters:

### GPU Acceleration

```yaml
gguf_adapter:
  n_gpu_layers: -1  # -1 = all layers on GPU (fastest)
  # n_gpu_layers: 40  # Partial offload (if VRAM limited)
  # n_gpu_layers: 0   # CPU only (slowest)
```

### Context Size

```yaml
gguf_adapter:
  n_ctx: 8192  # 8K context (native)
  # n_ctx: 16384  # 16K with RoPE scaling
```

### Extended Context (RoPE Scaling)

```yaml
gguf_adapter:
  n_ctx: 16384           # 2x native context
  rope_freq_scale: 2.0   # 2x scaling factor
```

### Output Limits

```yaml
gguf_adapter:
  default_max_tokens: 2048  # Default completion length
  max_output_tokens: 8192   # Maximum completion length
```

## Hardware Requirements

### Ripple-65B Q4_K_M (~40GB model)

**Recommended:**
- 4x RTX 6000 Ada (196GB VRAM total) ✓ Plenty of headroom
- 2x RTX 6000 Ada (98GB VRAM total) ✓ Should fit

**Minimum:**
- 1x RTX 6000 Ada (49GB VRAM) ⚠ Tight - reduce context or use partial offload
- 64GB RAM for CPU-only mode

**Alternatives:**
- Use Q3_K_M quantization (~33GB) for lower VRAM
- Use Q2_K quantization (~27GB) for minimal VRAM
- Partial GPU offload: `n_gpu_layers: 35`

## Troubleshooting

### Out of VRAM

```yaml
# Option 1: Reduce GPU layers (partial offload)
n_gpu_layers: 35  # Instead of -1

# Option 2: Reduce context size
n_ctx: 4096  # Instead of 8192

# Option 3: Download smaller quantization
# Edit model.filename to use Q3_K_M or Q2_K
```

### Slow Inference

```yaml
# Increase GPU layers if VRAM available
n_gpu_layers: -1

# Ensure using GPU (check nvidia-smi)
# Check n_threads is auto (should be optimal)
```

### Model Not Found

```bash
# Download the model first
LLM_CONFIG=config/config-ripple-65b-gguf.yaml uv run python scripts/setup/llm_manager.py download

# Check logs for details
tail -f logs/llama_cpp_replica_0_ripple-65b-preview.log
```

### Server Won't Start

```bash
# Ensure llama-cpp-python installed
pip install -e ".[gguf]"

# Check port not in use
lsof -i :8000

# Verify CUDA available
python -c "import torch; print(torch.cuda.is_available())"

# Check logs
tail -f logs/llama_cpp_replica_0_ripple-65b-preview.log
```

## Using Different GGUF Models

To use a different GGUF model:

1. Copy the config template:
   ```bash
   cp config/config-ripple-65b-gguf.yaml config/config-mymodel-gguf.yaml
   ```

2. Edit the new config:
   ```yaml
   model:
     id: "YourOrg/YourModel-GGUF"
     filename: "your-model.Q4_K_M.gguf"
     served_model_name: "your-model"

   model_rules:
     - pattern: "your.*model"
       adapter: "gguf"
   ```

3. Download and start:
   ```bash
   LLM_CONFIG=config/config-mymodel-gguf.yaml uv run python scripts/setup/llm_manager.py download
   LLM_CONFIG=config/config-mymodel-gguf.yaml uv run python scripts/setup/llm_manager.py start
   ```

## Performance Tips

1. **Max GPU Offload:** Use `n_gpu_layers: -1` for best performance
2. **Reduce Context:** If not using long contexts, set `n_ctx: 4096`
3. **Quantization Choice:** Q4_K_M offers best quality/performance balance
4. **Multiple GPUs:** The config uses all 4 GPUs automatically
5. **Batch Size:** llama.cpp auto-optimizes batch size

## Logs and Debugging

```bash
# View llama.cpp server logs
tail -f logs/llama_cpp_replica_0_ripple-65b-preview.log

# View gateway logs
tail -f logs/nemo_gateway.log

# Check process status
LLM_CONFIG=config/config-ripple-65b-gguf.yaml uv run python scripts/setup/llm_manager.py status

# Monitor GPU usage
watch -n 1 nvidia-smi
```

## Next Steps

- See [GGUF setup](gguf-setup.md) for comprehensive GGUF documentation
- Try different quantization levels (edit `model.filename`)
- Experiment with context extension (RoPE scaling)
- Test with your own prompts and applications

## Support

For issues or questions:
- Check logs: `logs/llama_cpp_replica_0*.log`
- See full GGUF guide: `docs/guides/gguf-setup.md`
- Review config: `config/config-ripple-65b-gguf.yaml`
