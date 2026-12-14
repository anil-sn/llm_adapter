# Karpo Decision Integration Guide

Complete guide to integrating MachinePulse Karpo Decision models for structured decision-making with maximum performance.

## Table of Contents

1. [Overview](#overview)
2. [Installation](#installation)
3. [Quick Start](#quick-start)
4. [Performance Modes](#performance-modes)
5. [API Usage](#api-usage)
6. [Production Deployment](#production-deployment)
7. [Performance Tuning](#performance-tuning)
8. [Benchmarks](#benchmarks)

---

## Overview

Karpo Decision models are specialized for **structured decision-making** tasks:

- **Input**: State description + typed questions
- **Output**: Typed JSON answers (yes/no, choice, number, text)
- **Performance**: 20-2500 decisions/second (model dependent)
- **Accuracy**: Top-1 on Decision Index benchmark

### Model Family

| Model | Backbone | Speed (median) | Throughput* | Decision Index |
|-------|----------|----------------|-------------|----------------|
| 31B   | Gemma 4  | 77ms (ultra)   | 400/s       | 100% (best)    |
| 12B   | Gemma 4  | 31ms (ultra)   | 1,200/s     | 95%            |
| 9B    | Qwen3.5  | 21ms (ultra)   | 2,500/s     | 88%            |
| 4B    | Qwen3.5  | 14ms (ultra)   | 3,500/s     | 82%            |

*Single GPU, batch=optimal

---

## Installation

### 1. Install Karpo Decision

```bash
# Standard installation
pip install "karpo-decision @ git+https://github.com/machinepulse-ai/karpo-decision"

# With Qwen support (for 9B, 4B, 2B, 0.8B models)
pip install "karpo-decision[qwen] @ git+https://github.com/machinepulse-ai/karpo-decision"

# With Blackwell optimizations (H100, B100, B200)
pip install "karpo-decision[blackwell] @ git+https://github.com/machinepulse-ai/karpo-decision"
```

### 2. Download Model Checkpoints

```bash
# 31B flagship
huggingface-cli download MachinePulseAI/karpo-decision-31B --local-dir /models/karpo-decision-31B

# 12B balanced
huggingface-cli download MachinePulseAI/karpo-decision-12B --local-dir /models/karpo-decision-12B

# 9B efficient
huggingface-cli download MachinePulseAI/karpo-decision-9B --local-dir /models/karpo-decision-9B
```

### 3. Configure llm_adapter

```bash
# Copy config template
cp config/config-karpo-31b-ultra.yaml config/config.yaml

# Update checkpoint path
sed -i 's|/models/karpo-decision-31B|/path/to/your/checkpoint|' config/config.yaml
```

---

## Quick Start

### Direct Python Usage

```python
from huggingface_hub import snapshot_download
from karpo_decision.decider import Decider

# Load model
checkpoint = snapshot_download("MachinePulseAI/karpo-decision-31B")
decider = Decider.from_pretrained(checkpoint, device="cuda")

# Make a decision
response = decider.decide({
    "state": """
        Order #1182: Customer purchased a blender 45 days ago.
        They're requesting a return due to quality issues.
        Company policy: returns accepted within 30 days of purchase.
    """,
    "questions": {
        "eligible": {
            "type": "noul",
            "instructions": "Is the return eligible under company policy?"
        },
        "action": {
            "type": "choice",
            "instructions": "What action should customer service take?",
            "criteria": {
                "refund": "Issue a full refund immediately",
                "decline": "Politely decline the return request",
                "escalate": "Escalate to supervisor for review"
            }
        },
        "confidence": {
            "type": "number",
            "instructions": "Confidence level in this decision (0-100)"
        }
    }
})

print(response["answers"])
# {
#   "eligible": "no",
#   "action": "escalate",
#   "confidence": 85
# }
```

### Via llm_adapter Gateway

```python
import httpx

response = httpx.post("http://localhost:8000/v1/chat/completions", json={
    "model": "karpo-decision-31B-ultra",
    "messages": [{
        "role": "user",
        "content": """
        Order #1182: Customer purchased blender 45 days ago, wants return.
        Policy: 30-day returns only.
        
        Should we: refund, decline, or escalate?
        """
    }],
    "max_tokens": 512
})

decision = response.json()["choices"][0]["message"]["content"]
print(decision)
# {"action": "escalate", "eligible": "no"}
```

---

## Performance Modes

### Standard Mode (Baseline)

```bash
torchrun --standalone --nproc_per_node 1 \
    -m karpo_decision.serve.server \
    --checkpoint /models/karpo-decision-31B \
    --port 18440
```

**31B Performance**: 114ms median, 100% accuracy baseline

### Ultra Mode (FP8 + CUDA Graphs)

```bash
torchrun --standalone --nproc_per_node 1 \
    -m karpo_decision.serve.server \
    --checkpoint /models/karpo-decision-31B \
    --port 18440 \
    --fp8 \
    --graphs
```

**31B Performance**: 77ms median (32% faster), 99.4% same answers

### Blackwell Mode (Triton Attention)

```bash
# Requires sm_120 GPU (H100, B100, B200)
torchrun --standalone --nproc_per_node 1 \
    -m karpo_decision.serve.server \
    --checkpoint /models/karpo-decision-31B \
    --port 18440 \
    --triton-attention \
    --max-length 131072
```

**31B Performance**: 114ms @ 4K, 460ms @ 32K (2x faster on long contexts)

### Multi-GPU Scaling

```bash
# 4 GPUs, load-balanced
torchrun --standalone --nproc_per_node 4 \
    -m karpo_decision.serve.server \
    --checkpoint /models/karpo-decision-31B \
    --port 18440 \
    --fp8 \
    --graphs
```

**31B Throughput**: ~1,600 decisions/second (4x GPU)

---

## API Usage

### TypeSafe System One Compatible

```python
# Full System One format
request = {
    "state": "Customer service scenario...",
    "questions": {
        "q1": {"type": "noul", "instructions": "..."},
        "q2": {"type": "choice", "instructions": "...", "criteria": {...}}
    },
    "images": ["data:image/png;base64,..."]  # Optional
}

# Post to /v1/systemone
response = httpx.post("http://localhost:18440/v1/systemone", json=request)
answers = response.json()["answers"]
```

### Question Types

#### 1. NOUL (Yes/No/Unclear)

```python
{
    "type": "noul",
    "instructions": "Is the transaction fraudulent?"
}
# Response: "yes" | "no" | "unclear"
```

#### 2. Choice (Multi-option)

```python
{
    "type": "choice",
    "instructions": "What is the sentiment?",
    "criteria": {
        "positive": "Customer is satisfied",
        "neutral": "Customer is indifferent",
        "negative": "Customer is dissatisfied"
    }
}
# Response: "positive" | "neutral" | "negative"
```

#### 3. Number

```python
{
    "type": "number",
    "instructions": "How many items were damaged?"
}
# Response: 3
```

#### 4. Text (Free-form)

```python
{
    "type": "text",
    "instructions": "Summarize the customer's main concern."
}
# Response: "Customer received wrong product size"
```

### Image Support

```python
import base64

# Load image
with open("screenshot.png", "rb") as f:
    img_b64 = base64.b64encode(f.read()).decode()

request = {
    "state": "Review this UI screenshot for accessibility issues.",
    "questions": {
        "has_issues": {
            "type": "noul",
            "instructions": "Are there accessibility violations?"
        },
        "severity": {
            "type": "choice",
            "instructions": "What is the severity?",
            "criteria": {
                "critical": "Blocks primary functionality",
                "major": "Affects user experience",
                "minor": "Cosmetic issue"
            }
        }
    },
    "images": [f"data:image/png;base64,{img_b64}"]
}
```

---

## Production Deployment

### Docker Deployment

```dockerfile
FROM nvidia/cuda:12.1.0-runtime-ubuntu22.04

# Install dependencies
RUN apt-get update && apt-get install -y python3.11 python3-pip
RUN pip install "karpo-decision[qwen] @ git+https://github.com/machinepulse-ai/karpo-decision"

# Copy checkpoint
COPY ./checkpoints/karpo-decision-31B /checkpoint

# Expose port
EXPOSE 18440

# Launch with optimizations
CMD ["torchrun", "--standalone", "--nproc_per_node", "1", \
     "-m", "karpo_decision.serve.server", \
     "--checkpoint", "/checkpoint", \
     "--host", "0.0.0.0", \
     "--port", "18440", \
     "--fp8", "--graphs"]
```

```bash
docker build -t karpo-decision-31b .
docker run --gpus all -p 18440:18440 karpo-decision-31b
```

### Kubernetes Deployment

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: karpo-decision-31b
spec:
  replicas: 3
  selector:
    matchLabels:
      app: karpo-decision
  template:
    metadata:
      labels:
        app: karpo-decision
    spec:
      containers:
      - name: karpo
        image: karpo-decision-31b:latest
        resources:
          limits:
            nvidia.com/gpu: 1
            memory: 48Gi
        ports:
        - containerPort: 18440
        env:
        - name: CUDA_VISIBLE_DEVICES
          value: "0"
---
apiVersion: v1
kind: Service
metadata:
  name: karpo-decision
spec:
  selector:
    app: karpo-decision
  ports:
  - port: 80
    targetPort: 18440
  type: LoadBalancer
```

### Health Checks

```python
# Health endpoint
response = httpx.get("http://localhost:18440/healthz")
assert response.status_code == 200

# Warmup request (compile kernels)
warmup = {
    "state": "warmup",
    "questions": {"test": {"type": "noul", "instructions": "test"}}
}
httpx.post("http://localhost:18440/v1/systemone", json=warmup, timeout=120)
```

---

## Performance Tuning

### Latency Optimization (p50)

```yaml
# config-karpo-31b-ultra.yaml
inference:
  max_num_seqs: 1          # Single request at a time
  max_num_batched_tokens: 8192

karpo_adapter:
  enable_fp8: true
  enable_graphs: true
  batch_size: 1
```

**Result**: 77ms median latency (31B)

### Throughput Optimization (decisions/sec)

```yaml
# config-karpo-12b-ultra.yaml
inference:
  max_num_seqs: 128        # Large batch
  max_num_batched_tokens: 131072

karpo_adapter:
  enable_fp8: true
  enable_graphs: true
  batch_size: 128
```

**Result**: 1,200+ decisions/second (12B)

### Memory Optimization

```yaml
serving:
  gpu_memory_utilization: 0.85  # Leave headroom
  num_gpus: 1

inference:
  max_model_len: 16384     # Reduce context if not needed
  enforce_eager: false     # Enable CUDA graphs
```

---

## Benchmarks

### Decision Index Performance

| Model | Full Score | Latency (p50) | Throughput | Cost/M dec |
|-------|------------|---------------|------------|------------|
| 31B Ultra | 100% | 77ms | 400/s | $12 |
| 12B Ultra | 95% | 31ms | 1,200/s | $4 |
| 9B Ultra | 88% | 21ms | 2,500/s | $2 |

### Real-World Use Cases

**Customer Support Routing** (12B Ultra):
- 1.2M decisions/hour
- 31ms median latency
- 97% routing accuracy

**Fraud Detection** (9B Ultra):
- 2.5M transactions/hour
- 21ms p50, 93ms p99
- 94% fraud catch rate

**Content Moderation** (31B Ultra):
- 400K reviews/hour
- 77ms median
- 99.1% policy compliance

---

## Troubleshooting

### Kernel Compilation (First Request Slow)

**Problem**: First request takes 2-7 minutes (Qwen models)

**Solution**: Send warmup request during deployment
```python
# After server start, before serving traffic
warmup_request = {...}
httpx.post("/v1/systemone", json=warmup_request, timeout=600)
```

### GPU Memory OOM

**Problem**: `CUDA out of memory` errors

**Solution**: Reduce batch size or context length
```yaml
inference:
  max_num_seqs: 16  # Reduce from 32
  max_model_len: 16384  # Reduce from 32768
```

### Low Throughput

**Problem**: Not reaching expected decisions/second

**Check**:
1. `--fp8 --graphs` flags enabled?
2. Batch size optimal? (see configs)
3. Network bottleneck? (increase workers)
4. First warmup request completed?

---

## Examples

See `scripts/karpo_examples/` for:
- Customer service routing
- Fraud detection
- Content moderation
- Document review
- Multi-image decisions

---

## References

- [Karpo GitHub](https://github.com/machinepulse-ai/karpo-decision)
- [Decision Index Leaderboard](https://huggingface.co/spaces/multimodalart/jev-decision-index)
- [TypeSafe System One API](https://docs.typesafe.ai)
- [Model Cards](https://huggingface.co/MachinePulseAI)
