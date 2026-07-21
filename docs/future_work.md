# Future Work

## Model Improvements

- [ ] **Ensemble classifier** — Combine PhoBERT + MiniLM predictions via weighted voting for higher F1
- [ ] **Distillation** — Distill XLM-R knowledge into MiniLM for speed + accuracy
- [ ] **Contrastive pre-training** — Fine-tune on hard negatives from WildChat
- [ ] **QLoRA on Qwen2.5-0.5B** — Evaluate small LLM as classifier with 4-bit quantization

## Data

- [ ] **Multi-dataset merging** — Unified training pipeline combining BeaverTails + ToxicChat + WildChat
- [ ] **Hard negative mining** — Identify false negatives and augment training set
- [ ] **Vietnamese-specific dataset** — Collect or translate VI prompt injection examples
- [ ] **Active learning loop** — Flag uncertain predictions for human review

## Optimization

- [ ] **INT8 dynamic quantization** — Further reduce model size and latency
- [ ] **TensorRT export** — NVIDIA-optimized inference for RTX GPUs
- [ ] **Batched risk classification** — Vectorize the second stage for batch APIs
- [ ] **Model pruning** — Structured pruning on attention heads

## Infrastructure

- [ ] **FastAPI serving endpoint** — REST API with `/classify` and `/health`
- [ ] **Docker container** — Reproducible deployment with GPU support
- [ ] **CI/CD pipeline** — Auto-evaluate on PR, regression tests for F1
- [ ] **Prometheus metrics** — Latency histograms, block rate dashboards

## Evaluation

- [ ] **Adversarial test suite** — Obfuscated prompts, unicode tricks, multi-language attacks
- [ ] **Calibration analysis** — Reliability diagrams for confidence scores
- [ ] **Cross-dataset generalization** — Train on BeaverTails, test on ToxicChat
- [ ] **A/B model comparison dashboard** — W&B or custom UI

## Competition Strategy

- [ ] Benchmark all four model configs and pick best F1/latency tradeoff
- [ ] Tune binary threshold on validation set for max F1
- [ ] Profile end-to-end latency including preprocessing
- [ ] Prepare ONNX-optimized submission artifact
