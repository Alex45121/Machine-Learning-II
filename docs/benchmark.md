# Benchmark: how speed, energy, memory and FLOPs are measured (task 5)

Airidas, 23 Dec 2026. Code: `src/measure.py`, tests in `tests/test_measure.py`.

`src/run.py` calls `measure(model, x, device)` once per result row. It returns the seven measurement columns of `docs/interface.md`. The signature and the column names are the same as in Nick's stub, so nothing else in the pipeline changed.

To try it on one checkpoint:

```bash
python -m src.measure checkpoints/FordA_transformer_seed0.pt            # batch 1, 32, 256
python -m src.measure checkpoints/FordA_transformer_seed0.pt --fp16
```

## Latency

Each forward pass is timed on its own, from calling the model until the output is ready. On the GPU that is a pair of CUDA events around the call, followed by a synchronise. On the CPU it is `perf_counter`.

| Setting | Value | Why |
|---|---|---|
| Warm-up | 50 calls, or 0.5 s once 5 calls are done | The first calls are slow (kernel selection, caches, clock ramp-up). Emma's laptop check used 50. |
| Timed calls | 200 | Same as the laptop check. With 200 calls the median moves little between repeats. |
| Time budget | 5 s on the GPU, 1 s on the CPU, but at least 10 calls | Keeps slow CPU runs (quick mode) short. On the GPU the budget is only reached by very slow models. |
| Reported | median and IQR (Q3 − Q1) in ms per batch | The median ignores the odd slow call; the IQR shows how stable the run was. |

We time single calls with a synchronise after each, so the number is what one inference costs, including the time the CPU needs to start the GPU kernels. At batch size 1 that start-up time is most of the cost for our small models. That is the effect we want to show: fewer FLOPs do not make a call faster when the launch overhead dominates.

## Energy

The NVML energy counter (`nvmlDeviceGetTotalEnergyConsumption`) is read before and after a separate loop of forward passes. The loop runs for at least 1 s, and longer (up to 5 s) until the counter has moved. The counter only updates every few ms, so in Nick's stub a fast model could read 0 J, which `validate_row` rejects. The result is joules per sample: energy ÷ (calls × batch size).

This is the energy of the whole GPU board, idle power included (Emma's laptop idles at about 22 W). For small models at batch size 1 the idle part is a large share. We report the total because that is what the laptop really uses, and the idle power is the same for every method. If the group wants energy above idle, measure the idle power once per run and subtract it in the analysis; the raw number stays as it is.

If the counter never moves in 5 s, `measure` stops with an error, so a wrong 0 never reaches the results.

## GPU clock and temperature

Sampled every 0.1 s during the energy loop, when the GPU is busy, and reported as the median. On 11 Dec the same training run took 39 s once and 64 s later on Airidas's laptop. These two columns let us spot such a run afterwards: a low clock or a high temperature explains a slow row.

## Peak memory

`torch.cuda.max_memory_allocated` over the timed calls, after a reset: weights plus the activations of one forward pass. On the CPU it is only the size of the parameters and buffers, as in the stub. The CPU rows go to `results/quick/` and are only for testing.

## FLOPs

FLOPs of one sample (2 × multiply-adds), counted from the shapes of a real forward pass with hooks. That way pruned heads, smaller layers and removed blocks are counted as they are, and nothing is worked out from the config.

| Part | Counted as |
|---|---|
| `nn.Linear` (dense, masked or 2:4) | 2 × rows × non-zero weights. Rows = vectors the layer sees, e.g. 32 patches per sample. |
| SNACK layer | the same, with the non-zero weights in its `values` |
| Attention | Q Kᵀ and A V: 2 × (2 × n × n × d), with n tokens and d the width of q |
| Not counted | softmax, GELU, LayerNorm, adding, biases |

So FLOPs here means the multiplications a sparse kernel would really need. That is the number the proposal compares with the measured time: masking at 90% gets 10% of the FLOPs of the dense layers but runs the same dense matrix multiply.

A 2:4 weight is stored compressed, so its non-zero count is taken from its dense form. SNACK is recognised by its class name, so `src/measure.py` never imports SNACK and still works on a computer without it.

The unpruned FordA Transformer does 52.6 MFLOPs per sample; a test checks this against a count by hand. Of those, attention matmuls are 2.1 MFLOPs (4%).

## First quick-mode numbers (CPU, 64 samples, not real results)

Transformer, seed 0. These only show that the columns are filled and make sense:

| Method | Target | MFLOPs | Latency (ms, batch 32, CPU) |
|---|---|---|---|
| no pruning | 0 | 52.6 | 11.8 |
| masking | 0.9 | 7.3 | 10.5 |
| neurons | 0.9 | 6.1 | 2.5 |
| layers | 0.9 (reaches 0.75) | 13.2 | 3.0 |

Masking removes 86% of the FLOPs and is barely faster, while removing neurons or layers is several times faster. The real comparison is the GPU run.

## Open points for the group

1. Energy with or without idle power (see above). The proposal does not say.
2. 2:4 runs in fp16 and the other methods in fp32. A dense fp16 reference row is needed to separate the gain from fp16 from the gain from sparsity.
3. Cool-down between measurements. Not built in. If the clock and temperature columns show drift in Run 1, add a pause in `src/run.py`.
