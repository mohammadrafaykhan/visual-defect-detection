# ADR 0004: One ONNX graph, and INT8 for CPUs without VNNI

- **Status:** Accepted
- **Date:** 2026-12-28

## Context

PyTorch takes 145 ms per photo on the target laptop CPU and is a large dependency to serve.

## Decision

- **Export the whole method as one ONNX graph:** backbone, nearest-patch search, and heatmap. The
  same file runs on ONNX Runtime and OpenVINO, and the serving code imports neither PyTorch nor the
  training code.
- **Quantise only the backbone to INT8.** The distance search decides the score and stays in float.
- **Use 7-bit weights** (`reduce_range`). CPUs without VNNI instructions add INT8 products in 16
  bits, and full-range weights overflow them.
- **Pin OpenVINO's float precision to 32 bits.** Its default depends on the CPU, and a threshold must
  mean the same on every machine.
- **Calibrate a separate threshold for each model file,** because quantisation shifts the scores.

| INT8 weights | Synthetic AUROC | Test AUROC | Missed of 100 |
|---|---|---|---|
| 8-bit range | 0.849 | 0.891 | 51 |
| **7-bit range** | **0.962** | **0.982** | **19** |

*ONNX Runtime. The synthetic scores use 60 held-out boards; the float model scores 0.979 on them.*

- **Benchmark one engine at a time.** In the first version the engines took turns, and OpenVINO
  measured 132 ms instead of 59 ms, because idle ONNX Runtime threads kept the CPU busy.

## Consequences

- OpenVINO with INT8 is 3.3 times as fast as PyTorch, and the file shrinks from 14.2 to 6.0 MB.
- INT8 heatmaps are slightly less precise: AUPRO falls from 0.905 to 0.885.
- Float ONNX is the default. INT8 is a choice for speed.
