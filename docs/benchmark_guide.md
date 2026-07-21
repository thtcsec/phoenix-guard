# Benchmark Guide

## Overview

Phoenix Guard benchmarks measure inference performance across batch sizes to optimize for competition scoring (F1 + speed).

## Running Benchmarks

```bash
python benchmark/benchmark.py \
    --binary-checkpoint checkpoints/binary/best \
    --risk-checkpoint checkpoints/risk/best \
    --batch-sizes 1,8,32 \
    --num-samples 100 \
    --device auto \
    --fp16
```

## Metrics Collected

| Metric | Description |
|---|---|
| avg_latency_ms | Mean inference time per prompt |
| p50_latency_ms | Median latency |
| p95_latency_ms | 95th percentile (competition-relevant) |
| p99_latency_ms | 99th percentile |
| throughput_ips | Inferences per second |
| memory_mb | Peak GPU/CPU memory |

## Output Format

Results are saved to `outputs/benchmark/results.json`:

```json
{
  "config": { "binary_checkpoint": "...", "fp16": true },
  "results": [
    {
      "batch_size": 1,
      "avg_latency_ms": 6.2,
      "p95_latency_ms": 8.1,
      "throughput_ips": 161.3,
      "memory_mb": 512.0
    }
  ]
}
```

## Batch Size Recommendations

| Scenario | Batch Size | Notes |
|---|---|---|
| Real-time API (single user) | 1 | Lowest latency |
| Batch API (moderate load) | 8 | Good throughput/latency balance |
| Offline processing | 32 | Maximum throughput |

## Optimization Comparison

Run benchmarks with different optimization flags:

```bash
# Baseline FP32
python benchmark/benchmark.py --binary-checkpoint checkpoints/binary/best --fp16=false

# FP16
python benchmark/benchmark.py --binary-checkpoint checkpoints/binary/best --fp16

# Torch Compile
python benchmark/benchmark.py --binary-checkpoint checkpoints/binary/best --torch-compile

# ONNX
python scripts/export_onnx.py --checkpoint checkpoints/binary/best --output models/onnx/binary
python benchmark/benchmark.py --binary-checkpoint models/onnx/binary
```

## Model Comparison

Compare architectures on the same test set:

```bash
python scripts/compare_models.py --dataset beavertails
```

## Target Performance (RTX 4050)

| Model | Batch=1 P95 | Batch=1 Throughput |
|---|---|---|
| MiniLM | ~3 ms | ~300 ips |
| PhoBERT | ~6 ms | ~160 ips |
| XLM-R | ~8 ms | ~120 ips |

*Targets are approximate; run benchmarks on your hardware for exact numbers.*

## Memory Profiling

Memory is tracked via `torch.cuda.max_memory_allocated()`. Clear cache between runs with the built-in `clear_memory()` utility.

## Tips for Competition

1. Use **MiniLM** if speed is weighted heavily over F1
2. Use **PhoBERT** for best VI/EN F1 balance
3. Enable **FP16** for ~2x speedup with negligible accuracy loss
4. Skip risk classifier for safe prompts (built into pipeline)
5. Export to **ONNX** for production deployment without PyTorch overhead
