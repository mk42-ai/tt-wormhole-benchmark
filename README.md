# AIREV Qwen-0.8B-AgentJSON — Tenstorrent Wormhole Benchmark

First sub-1B tool-calling model deployed on Tenstorrent Wormhole hardware.

## Results

| Metric | Value |
|--------|-------|
| **Throughput** | **272.5 tokens/sec** |
| **Speedup vs CPU** | **60.6x** |
| **Latency per token** | **3.7 ms** |
| **Model** | Qwen 3.5-0.8B GDN (752M params) |
| **Hardware** | Tenstorrent Wormhole B0 |
| **Precision** | bfloat16 |

## Quick Start

```bash
# 1. Setup (run once)
chmod +x setup.sh
./setup.sh

# 2. Run benchmark
python3 benchmark.py

# 3. Results saved to benchmark_results.json
```

## Requirements

- Tenstorrent Wormhole B0 hardware (Quiet Box / n300 / Galaxy)
- SFPI 7.31.0 (`/opt/tenstorrent/sfpi`)
- ttnn >= 0.67.0
- PyTorch (CPU)
- Python 3.10+

## Model

The model is automatically downloaded from HuggingFace:
[airev-ae/Qwen-0.8B-AgentJSON](https://huggingface.co/airev-ae/Qwen-0.8B-AgentJSON)

### Architecture
- **Base:** Qwen 3.5 with Gated Delta Networks (GDN)
- **Layers:** 24 (18 linear_attention + 6 full_attention)
- **Training:** Progressive Curriculum GRPO (novel technique)
- **Capability:** Agentic tool calling / function orchestration

### Training Pipeline
1. SFT on 90K curated samples (BFCL + OnDemand real plugins)
2. Progressive Curriculum GRPO with 4-phase reward:
   - Phase 1: JSON validity
   - Phase 2: Field presence
   - Phase 3: Plugin ID matching (prompt-grounded)
   - Phase 4: Parameter quality
3. Achieved 0.905 sustained reward — first sub-1B model with reliable tool calling

## Per-Operation Benchmarks

| Operation | Dimensions | Latency |
|-----------|-----------|---------|
| QKV Projection | [1,1024]×[1024,6144] | 78 µs |
| Output Projection | [1,2048]×[2048,1024] | 44 µs |
| Z Projection | [1,1024]×[1024,2048] | 32 µs |
| A/B Projection | [1,1024]×[1024,16] | 20 µs |
| MLP Gate | [1,1024]×[1024,3584] | 47 µs |
| MLP Up | [1,1024]×[1024,3584] | 45 µs |
| MLP Down | [1,3584]×[3584,1024] | 70 µs |
| LM Head | [1,1024]×[1024,248320] | 3,335 µs |

## About

Built by [AIREV](https://airev.ae) for the [OnDemand](https://on-demand.io) Agentic AI Platform.

Abu Dhabi, UAE | mk@airev.ae
