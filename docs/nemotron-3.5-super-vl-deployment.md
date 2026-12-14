# Nemotron 3.5 Super VL Deployment Guide

## Model Overview

**NVIDIA Nemotron 3.5 Super VL 120B-A12B-NVFP4**
- 120B total parameters, 12B active (MoE)
- NVFP4 4-bit quantization (~75GB VRAM minimum)
- Up to 1M token context
- Multimodal: Text + Vision
- Mamba-2–Transformer hybrid with 512 experts

---

## Hardware Requirements

**Your Setup**: 4× RTX 6000 Ada (48GB each = 192GB total)

**Deployment Options**:
1. **TP=4** (single replica): Uses all 4 GPUs, ~75GB model + KV cache
2. **TP=2×2** (2 replicas): Better throughput, more complex setup

**Recommended**: Start with TP=4 (single replica)

---

## Quick Start

### 1. Download Model

```bash
export LLM_CONFIG=config/config-nemotron-3.5-super-vl.yaml
python3 scripts/setup/llm_manager.py download
```

**Expected download**: ~75GB (NVFP4 weights)

### 2. Start Serving

```bash
export LLM_CONFIG=config/config-nemotron-3.5-super-vl.yaml
python3 scripts/setup/llm_manager.py start
```

**Startup time**: ~90-120 seconds (MoE initialization)

### 3. Verify

```bash
# Check model is loaded
curl http://127.0.0.1:8000/v1/models

# Test text completion
curl -X POST http://10.172.249.149:8888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-admin" \
  -d '{
    "model": "nemotron-3.5-super-vl",
    "messages": [{"role": "user", "content": "Explain quantum computing in 2 sentences."}],
    "max_tokens": 100
  }'
```

### 4. Test Vision (Multimodal)

```bash
curl -X POST http://10.172.249.149:8888/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-admin" \
  -d '{
    "model": "nemotron-3.5-super-vl",
    "messages": [{
      "role": "user", 
      "content": [
        {"type": "text", "text": "What is in this image?"},
        {"type": "image_url", "image_url": {"url": "https://example.com/image.jpg"}}
      ]
    }],
    "max_tokens": 200
  }'
```

---

## Configuration Tuning

### Memory Optimization

If you see **OOM errors** during startup:

1. **Reduce context window**:
   ```yaml
   max_model_len: 32768  # Down from 65536
   ```

2. **Lower batch size**:
   ```yaml
   max_num_seqs: 4  # Down from 8
   ```

3. **Reduce GPU memory utilization**:
   ```yaml
   gpu_memory_utilization: 0.85  # Down from 0.90
   ```

### Performance Tuning

If model is **stable and underutilized**:

1. **Increase batch size**:
   ```yaml
   max_num_seqs: 12  # Up from 8
   max_num_batched_tokens: 24576  # Up from 16384
   ```

2. **Increase context window**:
   ```yaml
   max_model_len: 131072  # 128k context
   # Or 262144 (256k), or 1048576 (1M)
   ```

3. **Try 2 replicas** (better throughput):
   ```yaml
   replicas:
     count: 2
     gpu_groups: ["0,1", "2,3"]
   
   hardware:
     tensor_parallel_size: 2
   ```

---

## Expected Performance

### Throughput Estimates

| Config | Context | Batch | Expected RPS | Latency (P50) |
|--------|---------|-------|--------------|---------------|
| TP=4, 64k ctx, batch=8 | 65,536 | 8 | ~8-12 | 150-250ms |
| TP=4, 128k ctx, batch=12 | 131,072 | 12 | ~10-15 | 200-300ms |
| TP=2×2, 64k ctx, batch=8 | 65,536 | 8 | ~15-20 | 180-280ms |

**Note**: 12B active (not 120B) means lower latency than full dense models.

### Resource Usage

- **GPU Memory**: ~75-85GB across 4 GPUs (TP=4)
- **GPU Utilization**: 60-90% under load
- **CPU**: Low (inference is GPU-bound)

---

## Monitoring

### Check GPU Memory

```bash
nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
```

**Healthy**: 18-22GB per GPU with TP=4

### Check vLLM Logs

```bash
tail -f logs/vllm_replica_0_nemotron-3.5-super-vl.log
```

**Look for**:
- "INFO: Application startup complete"
- No OOM errors
- Triton kernel JIT compilation (normal during first requests)

### Benchmark

```bash
# Create benchmark script
python3 scripts/benchmark_nemotron.py
```

---

## Troubleshooting

### OOM During Startup

**Symptom**: `expandable_segments: memory mapping failed with OOM`

**Solutions**:
1. Reduce `max_model_len` to 32768
2. Set `gpu_memory_utilization: 0.85`
3. Reduce `max_num_seqs` to 4

### Slow First Request

**Symptom**: First request takes 5-10 seconds

**Cause**: CUDA graph capture + Triton kernel JIT compilation (normal)

**Solution**: Warmup with dummy request after startup

### Model Not Responding

**Symptom**: Gateway timeout or connection refused

**Check**:
```bash
# Is vLLM running?
ps aux | grep vllm | grep nemotron

# Check health
curl http://127.0.0.1:8000/health

# Check logs
tail -50 logs/vllm_replica_0_nemotron-3.5-super-vl.log
```

---

## Advanced: 2-Replica Setup

For **higher throughput** at cost of complexity:

```yaml
replicas:
  count: 2
  base_port: 8000
  gpu_groups: ["0,1", "2,3"]
  core_ranges: ["0-55", "56-111"]

hardware:
  tensor_parallel_size: 2
  max_num_seqs: 8  # Per replica
```

**Expected**: ~30-40% higher RPS, gateway auto-load-balances.

---

## Production Checklist

- [ ] Download completed (~75GB)
- [ ] Model starts without OOM
- [ ] Text completion works
- [ ] Vision input works (if needed)
- [ ] GPU memory usage <90% per GPU
- [ ] Latency meets requirements
- [ ] Gateway load balancing verified (if 2 replicas)
- [ ] Monitoring in place (nvidia-smi, logs)
- [ ] Benchmark baseline recorded

---

## Support

**Model Issues**: Check [NVIDIA NIM documentation](https://build.nvidia.com/nvidia/nemotron-3.5-super-vl-120b-a12b/modelcard)

**vLLM Issues**: Check [vLLM GitHub](https://github.com/vllm-project/vllm/issues)

**Config Issues**: Review `config-nemotron-3.5-super-vl.yaml` comments
