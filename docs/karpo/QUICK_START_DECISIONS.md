# Karpo Decisions API - Quick Start Guide

**TL;DR:** Get structured Yes/No or multi-choice decisions from AI in ~100ms

---

## 🔗 Endpoint

```
POST http://10.172.249.149:8888/v1/decisions
```

**Authentication:**
```
Authorization: Bearer sk-admin
```

---

## 📋 Basic Usage

### Yes/No Decision (Predicate)

```bash
curl -X POST http://10.172.249.149:8888/v1/decisions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-admin" \
  -d '{
    "model": "karpo-decision-12B-ultra",
    "input": "Customer bought item 45 days ago, wants refund. Store policy: 30-day returns.",
    "questions": [
      {
        "name": "eligible",
        "type": "predicate",
        "predicate": "Is the return eligible under the policy?"
      }
    ]
  }'
```

**Response:**
```json
{
  "id": "decision-abc123...",
  "decisions": [
    {
      "name": "eligible",
      "type": "predicate",
      "probability": 0.003
    }
  ]
}
```

**Interpretation:**
- `probability > 0.5` = **YES** (true)
- `probability < 0.5` = **NO** (false)
- `probability ≈ 0.5` = **UNCLEAR**

---

### Multi-Choice Decision

```bash
curl -X POST http://10.172.249.149:8888/v1/decisions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-admin" \
  -d '{
    "model": "karpo-decision-12B-ultra",
    "input": "ONT ABC-123: optical power -28 dBm, packet loss 15%",
    "questions": [
      {
        "name": "severity",
        "type": "choice",
        "question": "What is the severity level?",
        "choices": [
          {"value": "normal"},
          {"value": "warning"},
          {"value": "critical"}
        ]
      }
    ]
  }'
```

**Response:**
```json
{
  "decisions": [
    {
      "name": "severity",
      "type": "choice",
      "choice": "warning",
      "probabilities": {
        "normal": 0.017,
        "warning": 0.627,
        "critical": 0.356
      },
      "confidence": 0.44
    }
  ]
}
```

---

## 🎯 Question Types

| Type | Use Case | Returns |
|------|----------|---------|
| **predicate** | Yes/No decisions | `probability` (0-1) |
| **choice** | Pick from 2-7 options | `choice` + `probabilities` |
| **score** | Ordered levels | `score` (0-based index) |

---

## 🚀 Use Cases

✅ **Policy Compliance** - Return eligibility, SLA checks  
✅ **Fault Classification** - ONT diagnostics, severity levels  
✅ **Risk Assessment** - Fraud detection, credit approval  
✅ **Priority Routing** - Support tickets, incident classification  
✅ **Content Moderation** - Safety checks, guideline compliance  

---

## ⚡ Performance

- **Latency:** ~100ms average (P50: 85ms, P99: 153ms)
- **Throughput:** 1,200 decisions/sec (4 GPU replicas)
- **Deterministic:** `temperature: 0.0` - same input = same output

---

## 🧪 Test It Locally

```bash
# Clone or access the test scripts
cd /home/asrirang/Coding/llm_adapter

# Run 15 decision tests
./run_decision_tests_plain.sh
```

**Sample output:**
```
[1] Math Verification | 2+2=4
  Q: Is 2+2 equal to 4? -> YES (100.0%)

[2] Return Policy | 45 days vs 30-day limit
  Q: What should the agent do? -> decline (95.0%) [*decline:96.6% escalate:3.2% refund:0.1%]

[3] ONT Fault Classification | Optical power -28 dBm, 15% loss
  Q: Is critical fault? -> YES (73.2%)
  Q: Severity level? -> warning (44.0%) [critical:35.6% normal:1.7% *warning:62.7%]
```

---

## 📚 Integration Examples

### Python

```python
import requests

response = requests.post(
    "http://10.172.249.149:8888/v1/decisions",
    headers={"Authorization": "Bearer sk-admin"},
    json={
        "model": "karpo-decision-12B-ultra",
        "input": "Server CPU 95%, memory 92%, error rate 0.5%",
        "questions": [
            {
                "name": "attention",
                "type": "predicate",
                "predicate": "Requires immediate attention?"
            }
        ]
    }
)

data = response.json()
probability = data['decisions'][0]['probability']
needs_attention = probability > 0.5

print(f"Needs attention: {needs_attention} ({probability*100:.1f}% confident)")
```

### JavaScript/TypeScript

```javascript
const response = await fetch('http://10.172.249.149:8888/v1/decisions', {
  method: 'POST',
  headers: {
    'Authorization': 'Bearer sk-admin',
    'Content-Type': 'application/json'
  },
  body: JSON.stringify({
    model: 'karpo-decision-12B-ultra',
    input: 'Credit card: $5000, new device, different country',
    questions: [{
      name: 'fraud',
      type: 'predicate',
      predicate: 'Is this likely fraudulent?'
    }]
  })
});

const data = await response.json();
const isFraud = data.decisions[0].probability > 0.5;
```

### Bash/cURL

```bash
#!/bin/bash

RESPONSE=$(curl -s -X POST http://10.172.249.149:8888/v1/decisions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-admin" \
  -d '{
    "model": "karpo-decision-12B-ultra",
    "input": "Email: You won $1M!!! Click here now!!!",
    "questions": [{
      "name": "spam",
      "type": "predicate",
      "predicate": "Is this spam?"
    }]
  }')

PROBABILITY=$(echo "$RESPONSE" | jq -r '.decisions[0].probability')
IS_SPAM=$(echo "$PROBABILITY > 0.5" | bc -l)

if [ "$IS_SPAM" -eq 1 ]; then
  echo "SPAM detected (${PROBABILITY})"
else
  echo "NOT spam (${PROBABILITY})"
fi
```

---

## 🎓 Best Practices

1. **Provide context** - More context = better decisions
   - ❌ `"Customer wants refund"`
   - ✅ `"Customer bought item 45 days ago, wants refund. Policy: 30-day returns"`

2. **Ask clear questions**
   - ❌ `"What about this?"`
   - ✅ `"Is the return eligible under the policy?"`

3. **Use confidence thresholds**
   ```python
   if probability > 0.95:
       auto_approve()
   elif probability > 0.70:
       auto_approve_with_audit()
   else:
       escalate_to_human()
   ```

4. **Optimal choice count** - 2-7 options (3-5 ideal)

5. **Batch related questions** - Ask multiple in one call
   ```json
   {
     "questions": [
       {"name": "eligible", "type": "predicate", ...},
       {"name": "action", "type": "choice", ...}
     ]
   }
   ```

---

## 🔧 Troubleshooting

**HTTP 401 Unauthorized**
- Check API key: `Authorization: Bearer sk-admin`

**HTTP 404 Not Found**
- Verify endpoint: `http://10.172.249.149:8888/v1/decisions`
- Verify model: `"model": "karpo-decision-12B-ultra"`

**Low confidence (<70%)**
- Add more context to `input` field
- Rephrase question more clearly
- Question may be genuinely ambiguous

**Unexpected answer**
- Verify all relevant facts are in `input`
- Check if question is too vague
- Try rephrasing the question

---

## 📖 Documentation

- **Full API Spec:** `KARPO_DECISIONS_API.md`
- **Complete Guide:** `karpo-decision-guide.md`
- **Testing Guide:** `README_TESTING.md`

---

## 📞 Support

**System:** slcx-p7960 (10.172.249.149)  
**Model:** Karpo Decision 12B (Ultra Mode)  
**Health Check:** `curl http://10.172.249.149:8888/v1/models`

---

## 🎯 Ready-to-Share Examples

### For Slack/Teams

```
🚀 New: Karpo Decisions API is live!

Get AI-powered yes/no or multi-choice decisions in ~100ms:

📍 Endpoint: http://10.172.249.149:8888/v1/decisions
🔑 API Key: sk-admin

Quick test:
curl -X POST http://10.172.249.149:8888/v1/decisions \
  -H "Authorization: Bearer sk-admin" \
  -H "Content-Type: application/json" \
  -d '{"model":"karpo-decision-12B-ultra","input":"2+2","questions":[{"name":"correct","type":"predicate","predicate":"Is 2+2 equal to 4?"}]}'

Use cases: Policy compliance, fault classification, fraud detection, priority routing

📚 Docs: docs/karpo/KARPO_DECISIONS_API.md
```

---

**Last Updated:** 2026-11-24  
**Version:** 1.0
