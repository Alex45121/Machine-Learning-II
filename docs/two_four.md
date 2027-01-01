# 2:4 sparsity and the width sweep (tasks 8 and 12)

Airidas, 1 Jan 2027. Code: `src/methods/two_four.py`, `src/width_sweep.py`, `no_pruning.prune_fp16`.

Status: tested on a CPU, including PyTorch's own packing of our layer shapes. Not run on a GPU yet. Run the check below in WSL2 before Run 1.

## Check it on a GPU (WSL2, about 5 minutes)

```bash
cd ~/Machine-Learning-II && source .venv/bin/activate
python -m pytest -q tests/test_two_four.py tests/test_measure.py tests/test_width_sweep.py
python -m src.run --methods two_four --seeds 0 --out /tmp/two_four_check
python -m src.width_sweep --widths 128 1024 --rows 32 --out /tmp/sweep_check
```

No test may fail, and none of the `test_compressed_...` tests may be skipped. The second command needs the FordA checkpoints in `checkpoints/`.

## What the method does

1. In every group of 4 neighbouring weights in a row, set the 2 with the smallest absolute value to zero. This is done per group, while masking ranks the weights of all layers together.
2. Fine-tune in fp32 with the shared `finetune()`, with the mask in place.
3. Cast the whole model to fp16.
4. Compress every layer in `prunable_linears()` with PyTorch's CUTLASS backend. Only the 2 kept weights of each group are stored, plus their positions.

| Choice | Reason |
|---|---|
| Only at target 0.5 | The pattern always removes half of the weights. At 0.75 and 0.9 it would be the same model again. |
| Fine-tuning in fp32 | Every method gets the same training. Training directly in fp16 can also lose small gradients. The plan said "retraining in fp16", so the report must say that only inference is fp16. |
| CUTLASS backend | On Emma's laptop (10 Dec) cuSPARSELt reached only 0.09 to 0.47 times the dense speed. |
| fp16 | Same precision as PyTorch's 2:4 tutorial. Needs `out_features` divisible by 32 and `in_features` by 64, which all our layers have. |

## The fp16 reference

fp16 makes a model faster without any pruning. Comparing 2:4 with the fp32 model would give 2:4 the credit for that. So the run script adds `no_pruning_fp16`, the unpruned model in fp16, whenever 2:4 runs. Speedup of 2:4 = latency of `no_pruning_fp16` / latency of `two_four`.

## Width sweep

`src/width_sweep.py` times one square layer at widths 128 to 4096: dense, SNACK at 50, 75 and 90%, and 2:4. SNACK is compared with dense fp32, 2:4 with dense fp16. It uses `measure()`, the same timing as for the models.

The number of rows is the number of vectors the layer multiplies at once: 1, 32, 256 and 8192. In the Transformer, one FordA series is 32 rows (32 patches) and batch size 256 is 8192 rows.

Before timing, the output of each sparse layer is compared with the same layer with its zeros stored. If it differs too much, the row is not saved and the sweep reports an error.

It runs at the end of `--preset run1`, after the methods, so a problem in the sweep cannot cost us those results. `--no-width-sweep` leaves it out. Results: `results/raw/width_sweep/width_sweep.csv` and `summary.md`.
