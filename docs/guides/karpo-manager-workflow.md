# Karpo Decision - llm_manager.py Workflow

Standard workflow for running Karpo Decision models using llm_manager.py with unified port 8888.

## Overview

Karpo Decision integrates seamlessly into the llm_manager.py workflow:

```bash
# Standard pattern for all backends (vllm, karpo, llama_cpp, etc.)
LLM_CONFIG=config/config-<model>.yaml python scripts/setup/llm_manager.py <command>
```

## Commands

### Download

Download model checkpoint from HuggingFace:

```bash
LLM_CONFIG=config/config-karpo-31b-ultra.yaml python scripts/setup/llm_manager.py download
```

This downloads `MachinePulseAI/karpo-decision-31B` to your HuggingFace cache.

### Start

Launch Karpo server + gateway on port 8888:

```bash
LLM_CONFIG=config/config-karpo-31b-ultra.yaml python scripts/setup/llm_manager.py start
```

**What happens:**
1. Auto-discovers checkpoint path
2. Launches `torchrun` with performance optimizations (FP8 + CUDA graphs)
3. Starts Karpo server on port 18440 (or configured `base_port`)
4. Starts gateway on port 8888 with KarpoAdapter

**Output:**
```
Launching Karpo Decision replica 0 | Port 18440
  Checkpoint: /home/user/.cache/huggingface/hub/models--MachinePulseAI--karpo-decision-31B/snapshots/abc123
  GPUs: 0 (1 GPU)
  Performance: FP8+CUDA-graphs
  Max length: 32,768 tokens
[Start] Karpo Decision and gateway started.
```

### Stop

Stop Karpo server + gateway:

```bash
LLM_CONFIG=config/config-karpo-31b-ultra.yaml python scripts/setup/llm_manager.py stop
```

Gracefully terminates both processes (SIGTERM → SIGKILL if needed).

### Restart

Full restart (stop + start):

```bash
LLM_CONFIG=config/config-karpo-31b-ultra.yaml python scripts/setup/llm_manager.py restart
```

### Status

Check running status:

```bash
LLM_CONFIG=config/config-karpo-31b-ultra.yaml python scripts/setup/llm_manager.py status
```

**Output:**
```
--- Nemo-Orchestrator Cluster Status ---
karpo replica 0: ACTIVE
Gateway: ACTIVE (Port: 8888)
```

## Configuration

### Model Selection

Switch between Karpo models by changing `LLM_CONFIG`:

```bash
# 31B Ultra (FP8 + graphs, 77ms, 400 dec/s)
export LLM_CONFIG=config/config-karpo-31b-ultra.yaml

# 31B Blackwell (Triton attention, long-context)
export LLM_CONFIG=config/config-karpo-31b-blackwell.yaml

# 12B Ultra (31ms, 1,200 dec/s)
export LLM_CONFIG=config/config-karpo-12b-ultra.yaml

# 9B Ultra (21ms, 2,500 dec/s)
export LLM_CONFIG=config/config-karpo-9b-ultra.yaml
```

### GPU Selection

Multi-GPU or specific GPU:

```bash
# Use GPU 1
LLM_CONFIG=config/config-karpo-31b-ultra.yaml python scripts/setup/llm_manager.py start

# Config override in YAML:
replicas:
  gpu_groups: ["1"]  # Use GPU 1 instead of 0
```

For multi-GPU:
```yaml
replicas:
  gpu_groups: ["0,1,2,3"]  # 4 GPUs via torchrun
```

The start_karpo function auto-detects GPU count and sets `--nproc_per_node` accordingly.

### Performance Tuning

Edit config file to adjust optimizations:

```yaml
# config-karpo-31b-ultra.yaml
serving:
  optimization:
    enable_fp8: true           # 20-30% speedup
    enable_graphs: true        # +10-15% with FP8
    enable_triton_attention: false
    max_length: 32768

inference:
  max_model_len: 32768
```

## Usage Examples

### OpenAI-Compatible API

```python
import httpx

# Via gateway port 8888
response = httpx.post("http://localhost:8888/v1/chat/completions", json={
    "model": "karpo-decision-31B-ultra",
    "messages": [{
        "role": "user",
        "content": "Order #123: Customer wants return after 45 days. Policy: 30 days. Action?"
    }],
    "max_tokens": 512
})

decision = response.json()["choices"][0]["message"]["content"]
print(decision)
# {"action": "escalate", "eligible": "no"}
```

### Direct System One API

```python
# Direct to Karpo port 18440
response = httpx.post("http://localhost:18440/v1/systemone", json={
    "state": "Order #123: Customer wants return after 45 days. Policy: 30-day returns.",
    "questions": {
        "eligible": {
            "type": "noul",
            "instructions": "Is return eligible?"
        },
        "action": {
            "type": "choice",
            "instructions": "What action?",
            "criteria": {
                "refund": "Issue refund",
                "decline": "Decline politely",
                "escalate": "Escalate to supervisor"
            }
        }
    }
})

answers = response.json()["answers"]
print(answers)
# {"eligible": "no", "action": "escalate"}
```

## Logs

Check logs if issues occur:

```bash
# Karpo server logs
tail -f logs/karpo_replica_0_karpo-decision-31B-ultra.log

# Gateway logs
tail -f logs/nemo_gateway.log
```

## Troubleshooting

### "Karpo checkpoint not found"

**Problem**: Checkpoint path not auto-discovered

**Solution**: 
```bash
# Download first
LLM_CONFIG=config/config-karpo-31b-ultra.yaml python scripts/setup/llm_manager.py download

# Or set explicit path in config
model:
  path: "/path/to/checkpoint"
```

### "Module 'karpo_decision' not found"

**Problem**: karpo-decision not installed

**Solution**:
```bash
pip install "karpo-decision[qwen] @ git+https://github.com/machinepulse-ai/karpo-decision"
```

### Port already in use

**Problem**: Port 18440 or 8888 already bound

**Solution**:
```bash
# Stop existing processes
LLM_CONFIG=config/config-karpo-31b-ultra.yaml python scripts/setup/llm_manager.py stop

# Or change port in config
replicas:
  base_port: 18450  # Different port
```

### Low throughput

**Check**:
1. FP8 + graphs enabled? (`logs/karpo_replica_0_*.log`)
2. First warmup request completed? (kernels compile on first use)
3. Batch size optimal? (see configs)

## Comparison: llm_manager vs Direct Launch

| Feature | llm_manager (Recommended) | Direct torchrun |
|---------|---------------------------|-----------------|
| **Gateway** | ✅ Auto-started on 8888 | ❌ Manual setup |
| **Port** | Unified 8888 | Direct 18440 |
| **Auto-discovery** | ✅ Checkpoint, GPUs | ❌ Manual paths |
| **Logs** | ✅ Organized logs/ | ❌ Terminal only |
| **Process mgmt** | ✅ PID tracking, graceful stop | ❌ Manual kill |
| **Config** | ✅ Single YAML | ❌ CLI flags |

**Use llm_manager for production** - it handles process lifecycle, logging, and gateway integration.

## Fleet Deployment

Run multiple Karpo models simultaneously:

```yaml
# config/karpo-fleet.yaml
models:
  - name: karpo-31b
    config: config/config-karpo-31b-ultra.yaml
    gpus: "0"
    port: 18440
  
  - name: karpo-12b
    config: config/config-karpo-12b-ultra.yaml
    gpus: "1"
    port: 18442
```

```bash
python scripts/setup/llm_manager.py start-multi --fleet config/karpo-fleet.yaml
```

Access via gateway:
```bash
curl http://localhost:8888/v1/models
# ["karpo-decision-31B-ultra", "karpo-decision-12B-ultra"]
```

---

**Standard workflow = maximum simplicity + production reliability** 🚀
