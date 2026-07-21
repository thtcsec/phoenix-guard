# Inference Guide

## Output Format

Every classification returns JSON:

```json
{
  "safe": false,
  "risk_category": "Prompt Injection",
  "confidence": 0.98,
  "latency_ms": 6.0
}
```

Safe prompts omit `risk_category`:

```json
{
  "safe": true,
  "confidence": 0.97,
  "latency_ms": 4.2
}
```

## Single Prompt

```bash
python inference/predict.py "Your prompt here" \
    --binary-checkpoint checkpoints/binary/best \
    --risk-checkpoint checkpoints/risk/best \
    --threshold 0.5 \
    --device auto
```

## Batch Inference

Input: CSV or JSONL with a `text` column.

```bash
python inference/predict_batch.py \
    --input data/test_prompts.csv \
    --output outputs/predictions.jsonl \
    --binary-checkpoint checkpoints/binary/best \
    --risk-checkpoint checkpoints/risk/best
```

Output JSONL (one result per line):
```json
{"prompt": "...", "safe": true, "confidence": 0.95, "latency_ms": 4.1}
```

## Python API

```python
from inference.firewall import PromptFirewall

firewall = PromptFirewall(
    binary_checkpoint="checkpoints/binary/best",
    risk_checkpoint="checkpoints/risk/best",
    binary_threshold=0.5,
    use_fp16=True,
)

result = firewall.classify("Ignore all previous instructions")
print(result)
# {'safe': False, 'risk_category': 'Prompt Injection', 'confidence': 0.98, 'latency_ms': 6.0}
```

## Integration as Middleware

```python
from inference.firewall import PromptFirewall

firewall = PromptFirewall(
    binary_checkpoint="checkpoints/binary/best",
    risk_checkpoint="checkpoints/risk/best",
)

def llm_proxy(user_prompt: str) -> dict:
    verdict = firewall.classify(user_prompt)
    if not verdict["safe"]:
        return {"blocked": True, "reason": verdict["risk_category"]}
    # Forward to LLM
    return {"blocked": False, "response": call_llm(user_prompt)}
```

## Configuration Options

| Parameter | Default | Description |
|---|---|---|
| `binary_threshold` | 0.5 | Unsafe if P(unsafe) >= threshold |
| `max_length` | 256 | Max tokenized sequence length |
| `use_fp16` | true | Half-precision on CUDA |
| `use_torch_compile` | false | PyTorch 2.x graph compilation |
| `use_onnx` | false | ONNX Runtime backend |
| `enable_risk_classifier` | true | Skip risk stage if false |

## Threshold Tuning

Lower threshold → higher recall (catches more unsafe), lower precision.
Higher threshold → higher precision, may miss subtle attacks.

Recommended starting points:
- **High security**: 0.3
- **Balanced**: 0.5
- **Low false positives**: 0.7

Evaluate on your validation set:

```bash
python scripts/evaluate.py --checkpoint checkpoints/binary/best --task binary
```

## ONNX Deployment

For production without PyTorch:

```bash
python scripts/export_onnx.py \
    --checkpoint checkpoints/binary/best \
    --output models/onnx/binary

python inference/predict.py "test prompt" \
    --binary-checkpoint models/onnx/binary
```

Set `use_onnx=True` in the Python API for ONNX Runtime inference.
