# Karpo Decisions API - Python Common Fixes

## Original Code Issues

Your original code had **6 issues** that prevented it from working:

---

### ❌ Issue 1: Missing Required Header

**Original:**
```python
HEADERS = {
    "Authorization": "Bearer sk-admin",
    "Content-Type": "application/json"
}
```

**Fixed:**
```python
HEADERS = {
    "Authorization": "Bearer sk-admin",
    "Content-Type": "application/json",
    "X-User-Name": "asrirang"  # ✅ Required for user tracking
}
```

---

### ❌ Issue 2: Missing "question" Field

**Original:**
```python
{
    "name": "category",
    "type": "choice",
    "options": [...]  # Missing question field
}
```

**Fixed:**
```python
{
    "name": "category",
    "type": "choice",
    "question": "What is the primary category?",  # ✅ Required
    "choices": [...]
}
```

---

### ❌ Issue 3: Wrong Field Name ("options" vs "choices")

**Original:**
```python
{
    "type": "choice",
    "options": ["STEM_Math", "STEM_CS", ...]  # Wrong field name
}
```

**Fixed:**
```python
{
    "type": "choice",
    "choices": [  # ✅ Correct field name
        {"value": "STEM_Math"},
        {"value": "STEM_CS"},
        ...
    ]
}
```

---

### ❌ Issue 4: Wrong Choice Format

**Original:**
```python
"choices": ["STEM_Math", "STEM_CS", ...]  # Bare strings
```

**Fixed:**
```python
"choices": [
    {"value": "STEM_Math"},  # ✅ Must be objects with "value" key
    {"value": "STEM_CS"},
    ...
]
```

---

### ❌ Issue 5: Score Type Format Issues

**Original:**
```python
{
    "type": "score",
    "levels": ["poor", "below_avg", "average", "good", "excellent"]
}
```

**Issue:** The `score` type requires a specific format that's not fully implemented yet.

**Workaround:** Use `choice` type instead:
```python
{
    "type": "choice",  # ✅ Use choice instead of score
    "question": "What is the quality level?",
    "choices": [
        {"value": "poor"},
        {"value": "below_avg"},
        {"value": "average"},
        {"value": "good"},
        {"value": "excellent"}
    ]
}
```

---

### ❌ Issue 6: Wrong Response Field Names

**Original:**
```python
category = data['decisions'][0]['selected']  # Field doesn't exist
quality_idx = data['decisions'][1]['index']  # Field doesn't exist
```

**Fixed:**
```python
category = data['decisions'][0]['choice']  # ✅ Correct field
quality_level = data['decisions'][1]['choice']  # ✅ Correct field
quality_confidence = data['decisions'][1]['confidence']
```

---

## Complete Working Example

```python
import requests
import json

API_URL = "http://10.172.249.149:8888/v1/decisions"
HEADERS = {
    "Authorization": "Bearer sk-admin",
    "Content-Type": "application/json",
    "X-User-Name": "asrirang"
}

def classify_content(text):
    payload = {
        "model": "karpo-decision-12B-ultra",
        "input": text,
        "questions": [
            {
                "name": "category",
                "type": "choice",
                "question": "What is the primary category?",
                "choices": [
                    {"value": "STEM_Math"},
                    {"value": "STEM_CS"},
                    {"value": "STEM_Science"},
                    {"value": "STEM_Health"},
                    {"value": "Humanities_Lit"},
                    {"value": "Other"}
                ]
            }
        ]
    }
    
    response = requests.post(API_URL, headers=HEADERS, json=payload)
    response.raise_for_status()
    data = response.json()
    
    return {
        "category": data['decisions'][0]['choice'],
        "confidence": data['decisions'][0]['confidence'],
        "probabilities": data['decisions'][0]['probabilities']
    }

# Usage
result = classify_content("Machine learning algorithms use neural networks.")
print(f"Category: {result['category']} ({result['confidence']*100:.1f}% confident)")
```

**Output:**
```
Category: STEM_CS (99.9% confident)
```

---

## Response Structure

The API returns:

```json
{
  "id": "decision-...",
  "object": "decision",
  "created": 1795525605,
  "model": "karpo-decision-12B-ultra",
  "decisions": [
    {
      "name": "category",
      "type": "choice",
      "choice": "STEM_CS",              // ← Selected choice
      "probabilities": {                // ← All probabilities
        "STEM_Math": 0.001,
        "STEM_CS": 0.999,
        ...
      },
      "confidence": 0.999              // ← Confidence score
    }
  ],
  "usage": {
    "input_tokens": 123,
    "output_tokens": 0
  }
}
```

**Key Response Fields:**
- `choice`: The selected option (string)
- `probabilities`: Dict of all options and their probabilities
- `confidence`: Confidence in the selected choice (0-1)

---

## Quick Reference

### Request Format
```python
{
  "model": "karpo-decision-12B-ultra",
  "input": "Text to classify",
  "questions": [
    {
      "name": "question_id",           # Unique identifier
      "type": "choice",                # or "predicate"
      "question": "What is X?",        # Required
      "choices": [                     # For choice type
        {"value": "option1"},
        {"value": "option2"}
      ]
    }
  ]
}
```

### Response Access
```python
data = response.json()

# For choice questions
selected = data['decisions'][0]['choice']
confidence = data['decisions'][0]['confidence']
all_probs = data['decisions'][0]['probabilities']

# For predicate questions (yes/no)
probability = data['decisions'][0]['probability']
is_yes = probability > 0.5
```

---

## Common Patterns

### Multi-Classification
```python
questions = [
    {
        "name": "category",
        "type": "choice",
        "question": "What is the main topic?",
        "choices": [{"value": cat} for cat in categories]
    },
    {
        "name": "subcategory",
        "type": "choice",
        "question": "What is the subtopic?",
        "choices": [{"value": sub} for sub in subcategories]
    }
]
```

### Yes/No Decision
```python
{
    "name": "is_spam",
    "type": "predicate",
    "predicate": "Is this spam?"
}

# Response
is_spam = data['decisions'][0]['probability'] > 0.5
```

---

## Files Available

- **`decision_classifier_corrected.py`** - Full working example with 3 test cases
- **`test_decision_python.py`** - Minimal working example

Both files in: `/home/asrirang/Coding/llm_adapter/`

---

## Testing

```bash
cd /home/asrirang/Coding/llm_adapter
python3 decision_classifier_corrected.py
```

**Expected Output:**
- 3 test cases (Literature, Science, Technology)
- Correct categorization with confidence scores
- Visual probability distributions

---

## Need Help?

- **API Spec:** `KARPO_DECISIONS_API.md`
- **Quick Start:** `QUICK_START_DECISIONS.md`
- **Share with Team:** `backup/docs/SHARE_ON_SLACK.txt` or `backup/docs/SHARE_ON_TEAMS.txt`
