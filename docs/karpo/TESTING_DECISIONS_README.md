# Karpo Decisions API - Testing Framework

Clean, library-based testing framework for the Karpo Decisions API.

## Quick Start

Run all predefined tests:

```bash
./run_decision_tests.sh
```

## Files

- **`test_decisions_lib.sh`** - Core library with formatting and display functions
- **`run_decision_tests.sh`** - Main test suite (5 predefined tests)
- **`test_decisions_api.sh`** - Original standalone version (enhanced formatting)

## Adding Custom Tests

Edit `run_decision_tests.sh` and add your test at the bottom:

### Example: Simple Yes/No Question

```bash
print_test_header 6 "Credit Approval" "Credit score 720, income $85K"

RESPONSE=$(run_decision_test \
    "Applicant has credit score 720, annual income $85K, debt ratio 25%" \
    '[{"name": "approve", "type": "predicate", "predicate": "Should we approve the loan?"}]')

display_predicate "$RESPONSE" "Should we approve the loan?"
separator
```

### Example: Multiple Choice Question

```bash
print_test_header 7 "Support Ticket Priority" "Server CPU at 95%"

RESPONSE=$(run_decision_test \
    "Server CPU usage 95%, memory 80%, no errors in logs" \
    '[{
        "name": "priority",
        "type": "choice",
        "question": "What priority level?",
        "choices": [
            {"value": "low"},
            {"value": "medium"},
            {"value": "high"},
            {"value": "critical"}
        ]
    }]')

display_choice "$RESPONSE" "What priority level?"
separator
```

### Example: Compound Decision (Multiple Questions)

```bash
print_test_header 8 "Fraud Detection" "Transaction $5000 from new location"

RESPONSE=$(run_decision_test \
    "Credit card transaction: $5000, new device, different country, unusual time" \
    '[
        {
            "name": "fraud_risk",
            "type": "predicate",
            "predicate": "Is this likely fraudulent?"
        },
        {
            "name": "action",
            "type": "choice",
            "question": "What action should be taken?",
            "choices": [
                {"value": "approve"},
                {"value": "decline"},
                {"value": "review_manual"},
                {"value": "request_verification"}
            ]
        }
    ]')

display_predicate "$RESPONSE" "Is this likely fraudulent?" 0
echo ""
display_choice "$RESPONSE" "What action should be taken?" 1
separator
```

## Library Functions

### Core Functions

- **`print_test_header <num> <title> <context>`** - Print formatted test header
- **`run_decision_test <input> <questions_json>`** - Run decision API call, returns JSON
- **`display_predicate <response> <question> [index]`** - Display Yes/No result
- **`display_choice <response> <question> [index]`** - Display choice result with probabilities
- **`display_tokens <response>`** - Show token usage
- **`separator`** - Print section divider
- **`header`** / **`footer`** - Print suite header/footer

### Question Types

#### 1. Predicate (Yes/No)

```json
{
  "name": "question_id",
  "type": "predicate",
  "predicate": "Your yes/no question?"
}
```

Returns `probability` (0-1):
- > 0.5 = YES
- < 0.5 = NO

#### 2. Choice (Multi-Option)

```json
{
  "name": "question_id",
  "type": "choice",
  "question": "What to do?",
  "choices": [
    {"value": "option1"},
    {"value": "option2"},
    {"value": "option3"}
  ]
}
```

Returns:
- `choice`: selected option
- `confidence`: 0-1
- `probabilities`: {option: probability}

#### 3. Score (Ordered Levels)

```json
{
  "name": "question_id",
  "type": "score",
  "question": "What level?",
  "levels": [
    {"label": "low"},
    {"label": "medium"},
    {"label": "high"}
  ]
}
```

Returns `score`: 0-based index (fractional values indicate weighted average)

## Output Format

### Predicate Result
```
Question: Is 2+2 equal to 4?
Answer:
  ✓ YES (99.98% confident)
  Tokens: 140
```

### Choice Result
```
Question: What should the agent do?
Decision:
  → decline (95.0% confident)
  Options breakdown:
    decline: 96.6%
    escalate: 3.2%
    refund: 0.1%
```

## Configuration

Set environment variables before running:

```bash
export GATEWAY="http://10.172.249.149:8888"
export API_KEY="sk-admin"
export MODEL="karpo-decision-12B-ultra"
export USER="your-username"

./run_decision_tests.sh
```

## Tips

1. **Keep questions clear** - Direct yes/no or specific choices
2. **Provide context** - More context = better decisions
3. **Choice count** - 2-7 options optimal
4. **Score levels** - 2-10 levels (3-5 most common)
5. **Batch related questions** - Single API call for efficiency

## Example Use Cases

- **Policy compliance**: Return eligibility, SLA checks
- **Risk assessment**: Fraud detection, credit approval
- **Classification**: Support ticket priority, severity levels
- **Operational automation**: Server health, fault diagnosis
- **Content moderation**: Safety checks, guideline compliance

## Troubleshooting

**No response:**
- Check gateway is running: `curl http://10.172.249.149:8888/v1/models`
- Verify API key is correct

**Low confidence (<70%):**
- Add more context to input
- Rephrase question more clearly
- Question may be ambiguous

**Wrong answer:**
- Check if input contains all relevant facts
- Try rephrasing the question
- Model may need domain-specific examples

## See Also

- **Main guide**: `karpo-decision-guide.md`
- **API spec**: `KARPO_DECISIONS_API.md`
- **Gateway docs**: `README.md`
