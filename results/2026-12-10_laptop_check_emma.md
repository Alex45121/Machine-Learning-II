# Laptop check: Emma's laptop (10 December 2026)

Run of `scripts/check_laptop.py` in WSL2 (Ubuntu) on Windows 11.

## GPU
- GPU: NVIDIA GeForce RTX 4070 Laptop GPU, 8.0 GB VRAM
- Compute capability: 8.9 (2:4 supported)
- PyTorch 2.15.0+cu132, CUDA build 13.2, Linux 6.6.87.2-microsoft-standard-WSL2

## 2:4 sparsity (single fp16 linear layer, median of 200 runs)
In native Windows both backends failed ("cuSPARSELt not supported", "CUTLASS not supported"). In WSL2 both run and give the same output as the dense layer.

| Backend | Width | Batch | Dense (ms) | 2:4 (ms) | Speedup |
|---|---|---|---|---|---|
| cuSPARSELt | 256 | 1 | 0.0769 | 0.8980 | 0.09x |
| cuSPARSELt | 256 | 256 | 0.0881 | 0.7793 | 0.11x |
| cuSPARSELt | 1024 | 1 | 0.1219 | 0.9718 | 0.13x |
| cuSPARSELt | 1024 | 256 | 0.1997 | 0.8591 | 0.23x |
| cuSPARSELt | 4096 | 256 | 0.4362 | 0.9370 | 0.47x |
| CUTLASS | 256 | 1 | 0.1393 | 0.3635 | 0.38x |
| CUTLASS | 256 | 256 | 0.2652 | 0.2436 | 1.09x |
| CUTLASS | 1024 | 1 | 0.1126 | 0.2785 | 0.40x |
| CUTLASS | 1024 | 256 | 0.0605 | 0.2775 | 0.22x |
| CUTLASS | 4096 | 256 | 0.3091 | 0.2877 | 1.07x |

## Energy (NVML)
- Power at rest: 21.8 W
- Energy counter works: 253.9 J over 3.0 s = 85 W average under load
- Temperature 69 C, SM clock 1845 MHz

## Conclusions
- All measurements run in WSL2 on this laptop; it is the timing laptop.
- Use the CUTLASS backend for 2:4 (much less overhead than cuSPARSELt here).
- At these sizes 2:4 is mostly slower than dense; the 2:4 time is roughly constant, so fixed per-call overhead dominates.
- Timings of single small calls are noisy (same dense layer 0.06-0.20 ms across runs). The real benchmark should time many calls in a loop, and the width sweep should include larger sizes.
