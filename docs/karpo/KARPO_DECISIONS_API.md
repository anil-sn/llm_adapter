# Karpo Decisions API - OpenAI Decisions Format

**Direct decision-making API without chat wrapper**

---

## Overview

The `/v1/decisions` endpoint provides a **purpose-built API for decision models**, following the OpenAI Decisions specification. This is cleaner than wrapping decisions in chat completions.

### Key Differences

| Feature | `/v1/chat/completions` | `/v1/decisions` |
|---------|----------------------|-----------------|
| **Format** | Chat messages | Direct input + questions |
| **Question extraction** | Automatic (NLP) | Explicit structured format |
| **Response** | Nested JSON string | Structured decisions array |
| **Use case** | General compatibility | Decision-specific workloads |

---

## Endpoint

```
POST http://10.172.249.149:8888/v1/decisions
```

### Authentication

```
Authorization: Bearer sk-admin
```

---

## Request Format

```json
{
  "model": "karpo-decision-12B-ultra",
  "input": "Context or scenario description",
  "questions": [
    {
      "name": "question_id",
      "type": "predicate|choice|score",
      ...type-specific fields
    }
  ]
}
```

### Request Fields

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `model` | string | Yes | Model identifier |
| `input` | string | Yes | Context/scenario (maps to Karpo `state`) |
| `questions` | array | Yes | List of decision questions |

---

## Question Types

### 1. Predicate (Yes/No Decision)

Returns a **probability** (0-1) that the predicate is true.

**Request:**
```json
{
  "name": "eligible",
  "type": "predicate",
  "predicate": "Is the return eligible under policy?"
}
```

**Response:**
```json
{
  "name": "eligible",
  "type": "predicate",
  "probability": 0.003
}
```

**Interpretation:**
- `probability > 0.5` = YES (true)
- `probability < 0.5` = NO (false)
- Close to 0.5 = UNCLEAR

---

### 2. Choice (Multi-Option Selection)

Picks the best option from a list of choices.

**Request:**
```json
{
  "name": "action",
  "type": "choice",
  "question": "What should the agent do?",
  "choices": [
    {"value": "approve"},
    {"value": "deny"},
    {"value": "escalate"}
  ]
}
```

**Response:**
```json
{
  "name": "action",
  "type": "choice",
  "choice": "deny",
  "probabilities": {
    "approve": 0.02,
    "deny": 0.95,
    "escalate": 0.03
  },
  "confidence": 0.95
}
```

---

### 3. Score (Ordered Levels)

Evaluates along an ordered scale (2-10 levels).

**Request:**
```json
{
  "name": "risk",
  "type": "score",
  "question": "What is the risk level?",
  "levels": [
    {"label": "low"},
    {"label": "medium"},
    {"label": "high"}
  ]
}
```

**Response:**
```json
{
  "name": "risk",
  "type": "score",
  "score": 2.8
}
```

**Interpretation:**
- Scale: 0-based index (0 = low, 1 = medium, 2 = high)
- Fractional values indicate probability-weighted average

---

## Complete Example

### Request

```bash
curl -X POST http://10.172.249.149:8888/v1/decisions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-admin" \
  -d '{
    "model": "karpo-decision-12B-ultra",
    "input": "Order 1182: customer asks to return a blender bought 45 days ago. Store policy: returns within 30 days.",
    "questions": [
      {
        "name": "eligible",
        "type": "predicate",
        "predicate": "Is the return eligible under the policy?"
      },
      {
        "name": "action",
        "type": "choice",
        "question": "What should the agent do?",
        "choices": [
          {"value": "refund"},
          {"value": "decline"},
          {"value": "escalate"}
        ]
      },
      {
        "name": "priority",
        "type": "score",
        "question": "Priority level?",
        "levels": [
          {"label": "low"},
          {"label": "medium"},
          {"label": "high"}
        ]
      }
    ]
  }'
```

### Response

```json
{
  "id": "decision-abc123def456",
  "object": "decision",
  "created": 1795520000,
  "model": "karpo-decision-12B-ultra",
  "decisions": [
    {
      "name": "eligible",
      "type": "predicate",
      "probability": 0.003
    },
    {
      "name": "action",
      "type": "choice",
      "choice": "decline",
      "probabilities": {
        "refund": 0.02,
        "decline": 0.95,
        "escalate": 0.03
      },
      "confidence": 0.95
    },
    {
      "name": "priority",
      "type": "score",
      "score": 0.8
    }
  ],
  "usage": {
    "input_tokens": 143,
    "output_tokens": 0
  }
}
```

### Interpretation

1. **Return eligibility**: 0.3% → **NOT ELIGIBLE**
2. **Recommended action**: "decline" with 95% confidence
3. **Priority level**: 0.8 (between low and medium, closer to low)

---

## Code Examples

### Python

```python
import requests

def make_decision(input_text, questions):
    response = requests.post(
        "http://10.172.249.149:8888/v1/decisions",
        headers={"Authorization": "Bearer sk-admin"},
        json={
            "model": "karpo-decision-12B-ultra",
            "input": input_text,
            "questions": questions
        }
    )
    return response.json()

# Example usage
result = make_decision(
    input_text="Customer bought item 45 days ago. Policy: 30-day returns.",
    questions=[
        {
            "name": "eligible",
            "type": "predicate",
            "predicate": "Is refund eligible?"
        },
        {
            "name": "action",
            "type": "choice",
            "question": "What action?",
            "choices": [
                {"value": "approve"},
                {"value": "deny"}
            ]
        }
    ]
)

for decision in result['decisions']:
    if decision['type'] == 'predicate':
        answer = "YES" if decision['probability'] > 0.5 else "NO"
        print(f"{decision['name']}: {answer} ({decision['probability']*100:.1f}%)")
    elif decision['type'] == 'choice':
        print(f"{decision['name']}: {decision['choice']} ({decision['confidence']*100:.1f}% confident)")
```

### JavaScript

```javascript
async function makeDecision(input, questions) {
  const response = await fetch('http://10.172.249.149:8888/v1/decisions', {
    method: 'POST',
    headers: {
      'Authorization': 'Bearer sk-admin',
      'Content-Type': 'application/json'
    },
    body: JSON.stringify({
      model: 'karpo-decision-12B-ultra',
      input,
      questions
    })
  });

  return response.json();
}

// Usage
const result = await makeDecision(
  "Customer return scenario...",
  [
    {name: "eligible", type: "predicate", predicate: "Is eligible?"},
    {name: "action", type: "choice", question: "What to do?", choices: [{value: "approve"}, {value: "deny"}]}
  ]
);

result.decisions.forEach(d => {
  if (d.type === 'predicate') {
    console.log(`${d.name}: ${d.probability > 0.5 ? 'YES' : 'NO'}`);
  } else if (d.type === 'choice') {
    console.log(`${d.name}: ${d.choice}`);
  }
});
```

---

## Comparison with /v1/chat/completions

### Chat Completions (Current)

```bash
curl ... /v1/chat/completions -d '{
  "messages": [{"role": "user", "content": "Is water wet?"}]
}'
# Returns: nested JSON string in content field
# Requires: jq -r '.choices[0].message.content | fromjson'
```

### Decisions API (New)

```bash
curl ... /v1/decisions -d '{
  "input": "Water properties",
  "questions": [{"name": "wet", "type": "predicate", "predicate": "Is water wet?"}]
}'
# Returns: structured array directly
# No JSON parsing needed
```

---

## Advantages

1. **Cleaner API** - No chat wrapper overhead
2. **Multi-question** - Ask multiple decisions in one call
3. **Structured output** - Direct JSON, no nested parsing
4. **Type safety** - Explicit question types
5. **Standard format** - Compatible with OpenAI Decisions spec

---

## Migration Guide

### From Chat to Decisions

**Before (Chat):**
```python
response = requests.post(
    url + "/v1/chat/completions",
    json={
        "messages": [{"role": "user", "content": "Is 2+2=4?"}],
        "temperature": 0.0
    }
)
content = json.loads(response.json()['choices'][0]['message']['content'])
probability = content['eligible']['noul']
```

**After (Decisions):**
```python
response = requests.post(
    url + "/v1/decisions",
    json={
        "input": "2+2=4",
        "questions": [
            {"name": "correct", "type": "predicate", "predicate": "Is this equation correct?"}
        ]
    }
)
probability = response.json()['decisions'][0]['probability']
```

**Benefits:**
- 2 lines of parsing → 1 line
- No nested JSON decoding
- Explicit question structure

---

## Testing

**Test script:**
```bash
curl -s -X POST http://10.172.249.149:8888/v1/decisions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer sk-admin" \
  -d '{
    "model": "karpo-decision-12B-ultra",
    "input": "Math check: 2+2",
    "questions": [
      {
        "name": "correct",
        "type": "predicate",
        "predicate": "Is 2+2 equal to 4?"
      }
    ]
  }' | jq
```

**Expected output:**
```json
{
  "id": "decision-...",
  "object": "decision",
  "decisions": [
    {
      "name": "correct",
      "type": "predicate",
      "probability": 0.9997
    }
  ],
  "usage": {...}
}
```

---

## Error Handling

**Common errors:**

1. **No questions provided**
```json
{"error": {"message": "At least one question is required"}}
```

2. **Invalid question type**
```json
{"error": {"message": "Unsupported question type: invalid"}}
```

3. **Model not available**
```json
{"error": {"message": "Model karpo-... not available"}}
```

---

## Best Practices

1. **Use specific question names** - Helps with debugging
2. **Provide clear input context** - More context = better decisions
3. **Choice type**: 2-7 options optimal
4. **Score type**: 2-10 levels (3-5 most common)
5. **Batch related questions** - Single API call for efficiency

---

**See Also:**
- Main guide: `README.md`
- System One format: Native Karpo `/v1/systemone` endpoint
- Examples: `EXAMPLES.md`
