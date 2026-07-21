# Training Guide

## Prerequisites

- Python 3.11
- CUDA-capable GPU (6 GB VRAM minimum)
- HuggingFace account (for gated datasets)

## Step 1: Install Dependencies

```bash
pip install -r requirements.txt
pip install -e .
```

## Step 2: Configure Training

Edit or override configs in `configs/`:

```yaml
# configs/training/default.yaml
epochs: 5
batch_size: 8
gradient_accumulation_steps: 4
learning_rate: 2.0e-5
fp16: true
early_stopping:
  enabled: true
  patience: 3
```

## Step 3: Train Binary Classifier

```bash
python scripts/train.py \
    model=phobert_base \
    dataset=beavertails \
    training.task=binary \
    training.epochs=5
```

Checkpoints saved to `checkpoints/binary/best/`.

## Step 4: Train Risk Classifier

```bash
python scripts/train.py \
    model=phobert_base \
    dataset=beavertails \
    training.task=risk \
    training.epochs=5
```

Only unsafe samples are used for risk training. Checkpoints saved to `checkpoints/risk/best/`.

## Step 5: Train Both (Sequential)

```bash
python scripts/train.py model=phobert_base dataset=beavertails training.task=both
```

## Step 6: Monitor Training

TensorBoard logs are written to `runs/`:

```bash
tensorboard --logdir runs/
```

For Weights & Biases:

```bash
python scripts/train.py logging.use_wandb=true training.report_to=wandb
```

## VRAM Optimization Tips

If you hit OOM on 6 GB:

```bash
# Reduce batch size, increase accumulation
python scripts/train.py training.batch_size=4 training.gradient_accumulation_steps=8

# Shorter sequences
python scripts/train.py pipeline.max_length=128

# Smaller model
python scripts/train.py model=minilm
```

## Multi-Dataset Training

Combine datasets by creating a merged config or training sequentially:

```bash
python scripts/train.py dataset=toxicchat training.epochs=3
python scripts/train.py dataset=wildchat training.epochs=2
```

## LoRA Training (Optional)

For Qwen 0.5B with limited VRAM:

```bash
pip install peft bitsandbytes
python scripts/train.py model=qwen_lora dataset=beavertails training.batch_size=4
```

## Expected Metrics (BeaverTails, PhoBERT)

| Metric | Binary | Risk |
|---|---|---|
| F1 Macro | ~0.85+ | ~0.75+ |
| Accuracy | ~0.90+ | ~0.80+ |

*Actual results depend on hardware, hyperparameters, and data preprocessing.*
