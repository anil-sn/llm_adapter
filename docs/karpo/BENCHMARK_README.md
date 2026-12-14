# Karpo Decisions API - Benchmark Guide

## Quick Start

### Basic Benchmark (100 sequential, 50 concurrent)
```bash
python3 benchmark_decisions.py
```

### Quick Test (20 requests each)
```bash
python3 benchmark_decisions.py --sequential 20 --concurrent 20 --workers 5
```

### High Load Test (500 requests, 50 workers)
```bash
python3 benchmark_decisions.py --sequential 500 --concurrent 500 --workers 50
```

---

## Command Line Options

```bash
python3 benchmark_decisions.py [OPTIONS]

Options:
  --sequential N    Number of sequential requests (default: 100)
  --concurrent N    Number of concurrent requests (default: 50)
  --workers N       Number of concurrent workers (default: 10)
  --warmup N        Number of warmup requests (default: 5)
  --skip-simple     Skip simple payload tests
  --skip-complex    Skip complex payload tests
  --save FILE       Save results to JSON file
```

---

## Example Results

### Sequential Performance
```
📈 Simple Payload (Sequential) Results
============================================================
Total Requests:    20
Successful:        20 (100.0%)
Failed:            0
Total Time:        1.00s

Latency (ms):
  Min:             44.5
  P50 (median):    49.2
  P95:             59.9
  Max:             59.9
  Mean:            49.8

Throughput:        20.0 req/s
Avg Tokens:        128
```

### Concurrent Performance
```
📈 Simple Payload (Concurrent, 5 workers) Results
============================================================
Total Requests:    20
Successful:        20 (100.0%)
Total Time:        0.24s

Latency (ms):
  Min:             45.1
  P50 (median):    49.5
  P95:             84.6
  Max:             84.6
  Mean:            54.3

Throughput:        82.7 req/s
```

### Simple vs Complex Comparison
```
⚖️  Simple vs Complex Comparison
============================================================
Metric                        Simple         Complex       Diff
------------------------------------------------------------
P50 (ms)                        49.2            79.2      61.2%
Mean (ms)                       49.8            79.4      59.6%
Tokens                           128             236      84.4%
```

---

## Metrics Explained

### Latency
- **Min**: Fastest request
- **P50 (median)**: 50% of requests faster than this
- **P95**: 95% of requests faster than this
- **P99**: 99% of requests faster than this
- **Max**: Slowest request
- **Mean**: Average latency
- **Std Dev**: Variation in latency

### Throughput
- **req/s**: Requests per second
- **Tokens/sec**: Input tokens processed per second

### Success Rate
- **Successful**: Percentage of successful requests
- **Failed**: Number of failed requests with error details

---

## Test Scenarios

### Simple Payload
- Single Yes/No question
- Minimal input text
- ~128 tokens
- Tests baseline performance

### Complex Payload
- Multiple questions (predicate + choice)
- Longer input text
- ~236 tokens
- Tests realistic workload

---

## Performance Tuning

### Sequential vs Concurrent

**Sequential (1 worker):**
- Lower throughput (~20 req/s)
- Consistent latency
- Best for: single-threaded clients

**Concurrent (10+ workers):**
- Higher throughput (80+ req/s)
- Some latency variance
- Best for: production workloads

### Worker Count

```bash
# Low concurrency (safe)
python3 benchmark_decisions.py --workers 5

# Medium concurrency (recommended)
python3 benchmark_decisions.py --workers 10

# High concurrency (stress test)
python3 benchmark_decisions.py --workers 50
```

**Recommendations:**
- Start with 5-10 workers
- Monitor latency P95/P99
- Increase workers if P99 < 200ms
- Decrease if error rate > 1%

---

## Save Results

```bash
# Save to JSON for analysis
python3 benchmark_decisions.py --save benchmark_results.json

# View saved results
jq . benchmark_results.json
```

**JSON Structure:**
```json
{
  "simple_sequential": {
    "results": [...],
    "total_time": 1.0
  },
  "complex_concurrent": {
    "results": [...],
    "total_time": 0.4,
    "workers": 10
  }
}
```

---

## Specific Test Cases

### Only Simple Payload
```bash
python3 benchmark_decisions.py --skip-complex
```

### Only Complex Payload
```bash
python3 benchmark_decisions.py --skip-simple
```

### Only Sequential
```bash
python3 benchmark_decisions.py --concurrent 0
```

### Only Concurrent
```bash
python3 benchmark_decisions.py --sequential 0
```

---

## Stress Test Examples

### Light Load
```bash
python3 benchmark_decisions.py --sequential 50 --concurrent 50 --workers 5
```

### Medium Load
```bash
python3 benchmark_decisions.py --sequential 200 --concurrent 200 --workers 20
```

### Heavy Load
```bash
python3 benchmark_decisions.py --sequential 1000 --concurrent 1000 --workers 50
```

---

## Expected Performance

Based on typical results:

| Metric | Simple Payload | Complex Payload |
|--------|---------------|-----------------|
| **P50 Latency** | ~50ms | ~80ms |
| **P95 Latency** | ~60ms | ~90ms |
| **P99 Latency** | ~80ms | ~150ms |
| **Sequential Throughput** | ~20 req/s | ~12 req/s |
| **Concurrent Throughput** | ~80 req/s | ~50 req/s |

**System:** 4× RTX 6000 Ada (48GB), Intel Xeon (64 cores)

---

## Troubleshooting

### High Error Rate

```bash
# Reduce concurrent workers
python3 benchmark_decisions.py --workers 5

# Increase timeout in script (edit benchmark_decisions.py)
# Line ~40: response = requests.post(..., timeout=60)
```

### Inconsistent Latency

```bash
# More warmup requests
python3 benchmark_decisions.py --warmup 10

# Run sequential first to stabilize
python3 benchmark_decisions.py --skip-concurrent
```

### Out of Memory

```bash
# Reduce concurrent requests
python3 benchmark_decisions.py --concurrent 100 --workers 10
```

---

## Comparison with Other Tests

```bash
# Compare against shell test
time ./run_decision_tests_plain.sh

# Compare against curl
time for i in {1..100}; do
  curl -s -X POST http://10.172.249.149:8888/v1/decisions \
    -H "Authorization: Bearer sk-admin" \
    -H "X-User-Name: test" \
    -d '{"model":"karpo-decision-12B-ultra",...}' > /dev/null
done
```

---

## CI/CD Integration

```bash
#!/bin/bash
# performance_check.sh

THRESHOLD_P95=100  # milliseconds
THRESHOLD_SUCCESS=95  # percent

python3 benchmark_decisions.py --sequential 100 --save results.json

P95=$(jq -r '.simple_sequential.results | map(select(.success) | .latency_ms) | sort | .[95]' results.json)
SUCCESS_RATE=$(jq -r '.simple_sequential.results | map(select(.success)) | length' results.json)

if (( $(echo "$P95 > $THRESHOLD_P95" | bc -l) )); then
  echo "FAIL: P95 latency ${P95}ms exceeds threshold ${THRESHOLD_P95}ms"
  exit 1
fi

if (( SUCCESS_RATE < THRESHOLD_SUCCESS )); then
  echo "FAIL: Success rate ${SUCCESS_RATE}% below threshold ${THRESHOLD_SUCCESS}%"
  exit 1
fi

echo "PASS: Performance within thresholds"
```

---

## Advanced Usage

### Custom Test Duration
```bash
# Run for approximately 60 seconds
DURATION=60
RATE=20  # req/s target
TOTAL=$((DURATION * RATE))

python3 benchmark_decisions.py --sequential $TOTAL
```

### Gradual Load Increase
```bash
for WORKERS in 1 5 10 20 50; do
  echo "Testing with $WORKERS workers..."
  python3 benchmark_decisions.py \
    --concurrent 100 \
    --workers $WORKERS \
    --save results_${WORKERS}w.json
done
```

### Custom Payloads
Edit `benchmark_decisions.py` and modify:
```python
CUSTOM_PAYLOAD = {
    "model": "karpo-decision-12B-ultra",
    "input": "Your custom input",
    "questions": [...]
}
```

---

## Files

- **`benchmark_decisions.py`** - Main benchmark script
- **`BENCHMARK_README.md`** - This guide

Location: `/home/asrirang/Coding/llm_adapter/`

---

## See Also

- **API Documentation:** `QUICK_START_DECISIONS.md`
- **Test Suite:** `run_decision_tests_plain.sh`
- **Python Examples:** `decision_classifier_corrected.py`
