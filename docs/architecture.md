# Architecture Guide

## System Overview

Phoenix Guard implements a **two-stage cascade classifier** designed for minimum latency on safe prompts while maintaining high recall on unsafe ones.

```mermaid
flowchart TD
    A[Raw Prompt] --> B[TextCleaner]
    B --> C[LanguageDetector]
    C --> D[Tokenizer]
    D --> E{Binary Classifier}
    E -->|Safe| F[Return safe=true]
    E -->|Unsafe| G[Risk Classifier]
    G --> H[Return safe=false + category]
```

## Module Responsibilities

### preprocessing/
- **TextCleaner** — Unicode normalization, URL stripping, whitespace collapse
- **LanguageDetector** — Fast VI/EN heuristic (underthesea optional)
- **PreprocessingPipeline** — Chains cleaner + detector

### data/
- **BaseDatasetLoader** — Abstract interface for all datasets
- **DatasetRegistry** — Plugin registry for loader discovery
- **Loaders** — BeaverTails, WildChat, ToxicChat, SafetyBenchmark

### models/
- **PhoenixGuardClassifier** — HuggingFace sequence classification wrapper
- **ModelFactory** — Creates models from config, applies LoRA if configured
- **onnx_export** — ONNX Runtime export via Optimum

### training/
- **PhoenixTrainer** — HuggingFace Trainer with early stopping, FP16, class weights, TensorBoard

### evaluation/
- **Evaluator** — Batch inference + full metric computation
- **metrics** — Accuracy, Precision, Recall, F1 (macro/micro/weighted), ROC-AUC, confusion matrix

### inference/
- **InferencePipeline** — Two-stage predict with latency tracking
- **PromptFirewall** — High-level API returning JSON output

### benchmark/
- **BenchmarkRunner** — P50/P95/P99 latency, throughput, memory at batch sizes 1/8/32

## Data Flow

```
DatasetSample(text, binary_label, risk_label)
    → samples_to_hf_dataset()
    → tokenize
    → Trainer.train()
    → checkpoint/best/
    → Evaluator.evaluate()
    → InferencePipeline.predict()
    → ClassificationResult.to_json()
```

## Hardware Constraints

Target: RTX 4050 Laptop (6 GB VRAM), i7-13620H, 16 GB RAM

| Setting | Value | Rationale |
|---|---|---|
| batch_size | 8 | Fits PhoBERT in 6 GB with FP16 |
| gradient_accumulation | 4 | Effective batch = 32 |
| max_length | 256 | Covers 99%+ of prompts |
| fp16 | true | Halves VRAM, minimal F1 impact |

## Extension Points

1. **New dataset** — Subclass `BaseDatasetLoader`, add `@DatasetRegistry.register`, create YAML in `configs/dataset/`
2. **New model** — Add YAML in `configs/model/`, optionally extend `ModelFactory`
3. **New risk category** — Add to `RiskCategory` enum + all model configs
4. **New optimization** — Extend `models/onnx_export.py` or `inference/pipeline.py`
