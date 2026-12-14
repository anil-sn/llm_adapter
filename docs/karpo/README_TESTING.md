# Karpo Decision Testing - Quick Reference

## Available Test Scripts

### 1. Compact Color Version (Recommended for Terminal)
```bash
./run_decision_tests_compact.sh
```
- **15 tests** visible in one screen
- Color-coded output (green=YES, red=NO, yellow=choice)
- Best for interactive terminal use

### 2. Plain Text Version (Recommended for Logs/CI)
```bash
./run_decision_tests_plain.sh
```
- **15 tests**, same as compact
- **No color codes** - clean ASCII only
- Selected choice marked with `*`
- Perfect for:
  - Logging to files
  - CI/CD pipelines
  - Copy-paste into reports
  - Email/documentation

### 3. Detailed Version (Original)
```bash
./run_decision_tests.sh
```
- 5 tests with detailed breakdown
- Verbose output with full explanations

## Output Format Comparison

### Compact/Color Version
```
[1] Math Verification | 2+2=4
  Q: Is 2+2 equal to 4? → ✓ YES (100.0%)

[2] Return Policy | 45 days vs 30-day limit
  Q: What should the agent do? → decline (95.0%) [decline:96.6% escalate:3.2% refund:0.1%]
```

### Plain Text Version
```
[1] Math Verification | 2+2=4
  Q: Is 2+2 equal to 4? -> YES (100.0%)

[2] Return Policy | 45 days vs 30-day limit
  Q: What should the agent do? -> decline (95.0%) [*decline:96.6% escalate:3.2% refund:0.1%]
```

Note: `*` prefix marks the selected choice

## Quick Start

```bash
# Interactive testing (with colors)
./run_decision_tests_plain.sh

# Save to file (plain text)
./run_decision_tests_plain.sh > results.txt

# CI/CD integration
./run_decision_tests_plain.sh | tee decision_test_$(date +%Y%m%d).log
```

## Test Categories (15 Total)

1. **Math Verification** - Basic logic
2. **Return Policy** - Policy compliance
3. **ONT Fault** - Telecom diagnostics
4. **Scientific Fact** - Factual verification
5. **Credit Approval** - Risk assessment
6. **Server Health** - Infrastructure monitoring
7. **Fraud Detection** - Security/fraud
8. **Support Ticket** - Priority classification
9. **Password Strength** - Security validation
10. **Shipping Method** - Logistics optimization
11. **Content Moderation** - Policy enforcement
12. **Age Verification** - Compliance check
13. **Spam Detection** - Email filtering
14. **Refund Decision** - Multi-question compound
15. **Disk Space Alert** - System monitoring

## Adding Custom Tests

Edit either `run_decision_tests_compact.sh` (color) or `run_decision_tests_plain.sh` (plain):

```bash
# Add at the end (before separator and footer)

# Simple Yes/No
print_test_header_plain 16 "New Test" "Brief context"
RESPONSE=$(run_decision_test "Input text for model" \
    '[{"name": "id", "type": "predicate", "predicate": "Your question?"}]')
display_predicate_plain "$RESPONSE" "Your question?"
echo ""

# Multi-choice
print_test_header_plain 17 "Choice Test" "Context"
RESPONSE=$(run_decision_test "Input text" \
    '[{"name": "id", "type": "choice", "question": "What to do?",
       "choices": [{"value": "opt1"}, {"value": "opt2"}, {"value": "opt3"}]}]')
display_choice_plain "$RESPONSE" "What to do?"
echo ""
```

## Environment Variables

```bash
export GATEWAY="http://10.172.249.149:8888"
export API_KEY="sk-admin"
export MODEL="karpo-decision-12B-ultra"
export USER="your-username"

./run_decision_tests_plain.sh
```

## Libraries

- **`test_decisions_lib.sh`** - Color formatting functions
- **`test_decisions_lib_plain.sh`** - Plain text formatting functions

Both provide:
- `run_decision_test(input, questions_json)` - Execute API call
- `display_predicate_plain(response, question, [index])` - Show YES/NO
- `display_choice_plain(response, question, [index])` - Show choice result
- `print_test_header_plain(num, title, context)` - Print test header

## Tips

1. **Plain text for automation** - Use `run_decision_tests_plain.sh` in scripts
2. **Compact for demos** - Use `run_decision_tests_compact.sh` for live demos
3. **Avoid special chars** - Don't use `%`, `-`, or special chars in choice values (breaks jq parsing)
4. **Keep questions short** - Fits better in one-line format
5. **Add context** - Use the context field to show key scenario details

## Example Output (Plain Text)

```
============================================================
         Karpo Decisions API - Test Suite
============================================================

[1] Math Verification | 2+2=4
  Q: Is 2+2 equal to 4? -> YES (100.0%)

[2] Return Policy | 45 days vs 30-day limit
  Q: What should the agent do? -> decline (95.0%) [*decline:96.6% escalate:3.2% refund:0.1%]

[3] ONT Fault Classification | Optical power -28 dBm, 15% loss
  Q: Is critical fault? -> YES (73.2%)
  Q: Severity level? -> warning (44.0%) [critical:35.6% normal:1.7% *warning:62.7%]

...

All Tests Complete!
Gateway: http://10.172.249.149:8888
Model: karpo-decision-12B-ultra
```

## See Also

- **Main Documentation**: `karpo-decision-guide.md`
- **API Spec**: `KARPO_DECISIONS_API.md`
- **Detailed Testing Guide**: `TESTING_DECISIONS_README.md`
