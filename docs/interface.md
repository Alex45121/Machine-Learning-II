# Interface for the pruning methods (task 5)

Nick, 17 Dec 2026. Code: `src/interface.py`, example method `src/methods/no_pruning.py`, shared fine-tuning `src/finetune.py`, tests in `tests/test_interface.py`.

All five methods start from the same checkpoints, prune the same layers, get the same fine-tuning budget and write results in the same format. This file says how. If a method cannot follow a rule, tell the group before working around it, because then its numbers are no longer comparable.

## Input: the trained checkpoint

`src/train.py` saves the epoch with the best validation accuracy as `checkpoints/<dataset>_<model>_seed<k>.pt` (gitignored, so copy them from whoever trained them). The file holds the model config, the weights, and `dataset`, `seed` and `epoch`.

```python
from src.interface import checkpoint_paths
from src.models import load_checkpoint

for seed, path in checkpoint_paths("FordA", "transformer").items():  # {0: ..., 1: ..., 2: ...}
    model, ckpt = load_checkpoint(path)  # model on the CPU; call model.to(device) yourself
```

The data comes from `load_dataset(name, pad_to_multiple=ckpt["config"]["patch_len"])` with the default validation split, so every method sees the same train, val and test sets as the baseline.

## The method plug

Every method is one function in its own file in `src/methods/`, with this signature (`PruneMethod` in `src/interface.py`):

```python
def prune(model, sparsity, train_loader, val_loader, finetune_epochs) -> PrunedResult:
```

- `sparsity` is 0.5, 0.75 or 0.9: the fraction of weights removed from the layers in `prunable_linears(model)`. Every method must use `prunable_linears`, so all of them prune the same layers. `embed` and `head` stay dense.
- `finetune_epochs` is the fine-tuning budget after pruning. The runner passes `FINETUNE_EPOCHS` (10, to be confirmed by the group) to every method, so no method gets more training than another.
- `val_loader` is for choosing things during fine-tuning (for example the best epoch). Never use the test set inside a method.
- Call `check_prune_args(sparsity, finetune_epochs)` first; it rejects values outside the plan.

## Fine-tuning

Every method fine-tunes with the shared helper in `src/finetune.py`, never with its own loop, so the only difference between the methods is how they prune:

```python
from src.finetune import finetune

finetune(pruned_model, train_loader, val_loader, finetune_epochs)  # in place
```

- All parameters are trained, including `embed`, `head`, biases and norms. Only the pruned weights stay zero, and that is up to the method: a `torch.nn.utils.prune` mask keeps them zero (masking), removing them does too (structured pruning).
- Everyone uses the same optimizer and schedule: AdamW with lr `FINETUNE_LR` = 1e-3 (to be confirmed by the group) and weight decay `FINETUNE_WEIGHT_DECAY` = 0.05, both taken from the defaults of `src/train.py`, and a cosine decay without warmup. One training epoch is `train_epoch` from `src/train.py`, with gradient clipping at 1.0.
- After every epoch the model is checked on the validation set, and the epoch with the best accuracy is kept. Epoch 0 is the model right after pruning, so when fine-tuning does not help, the pruned model comes back unchanged.

## Output: PrunedResult

| Field | Meaning |
|---|---|
| `model` | the pruned model, called as `model(x) -> logits` like before |
| `actual_sparsity` | the fraction of prunable weights actually removed |
| `precision` | `"fp32"` or `"fp16"`, the precision the model runs in |
| `nonzero_params` | non-zero weights left in the prunable layers |

Both counts are over the weights (not biases) of `prunable_linears` of the model before pruning:

```python
dense = count_params(model, only_prunable=True)            # before pruning
...
nonzero = count_nonzero_weights(pruned_model)              # after pruning
actual = sparsity_from_counts(nonzero, dense)
```

The denominator is taken before pruning because removing neurons shrinks layers and removing layers deletes blocks; counting the pruned model alone would give a smaller total. `count_nonzero_weights` works for masked, shrunk and removed `nn.Linear` layers. SNACK replaces `nn.Linear` by its own module, so that method counts its own non-zero weights.

`actual_sparsity` can differ from the target: removing whole neurons or blocks rarely lands exactly on 0.75, and 2:4 cannot go above 0.5. Report what was reached.

## Runs

One run = one method x one sparsity x one checkpoint (seed). Use every seed that has a checkpoint (now 3 per dataset and model). Seeds alone move FordA test accuracy by about 2 points, so compare each pruned model with its own unpruned seed and report the mean and spread over seeds.

`src/methods/no_pruning.py` gives the unpruned reference rows (target sparsity 0). Copy that file to start a new method.

## Accuracy

Accuracy always means test accuracy, measured once on the final pruned model. Validation is only used during training and fine-tuning.

## Results format

One CSV row per measurement. A run measured at batch sizes 1, 32 and 256 gives three rows.

| Column | Meaning |
|---|---|
| `dataset`, `model`, `method` | e.g. `FordA`, `transformer`, `no_pruning` (method: lowercase, digits, `_`) |
| `target_sparsity` | 0, 0.5, 0.75 or 0.9 |
| `actual_sparsity`, `nonzero_params` | from `PrunedResult` |
| `seed` | seed of the checkpoint |
| `precision` | `fp32` or `fp16` |
| `device` | `cpu` or `cuda` |
| `batch_size` | batch size of this measurement |
| `test_accuracy` | between 0 and 1 |
| `latency_ms_median`, `latency_ms_iqr` | per batch, over the timed repeats |
| `energy_j_per_inference` | joules per sample, from NVML |
| `peak_memory_mb` | peak memory during inference |
| `flops` | FLOPs of one forward pass of one sample |
| `gpu_clock_mhz`, `gpu_temp_c` | read during the measurement, so a slow run can be explained later |
| `timestamp` | ISO 8601, e.g. `2026-12-17T14:03:00` |
| `git_commit` | commit hash of the code that ran |

`energy_j_per_inference`, `gpu_clock_mhz` and `gpu_temp_c` may only be empty when `device` is `cpu`. With `cuda` they are required.

Write rows with `append_row(path, row)`. It checks the row with `validate_row` (exactly these columns, values in range) and stops with a message that lists every problem.

## Where results go

```python
path = results_path("FordA", "transformer", "no_pruning", quick=False)
# results/raw/FordA_transformer_no_pruning.csv
```

- `results/raw/<dataset>_<model>_<method>.csv`: real measurements from the timing laptop.
- `results/quick/<dataset>_<model>_<method>.csv`: quick-mode and CPU runs, for testing the pipeline. `append_row` refuses CPU rows in `results/raw/`, so the two never mix.

One file per method means nobody edits the same file, so there are no merge conflicts.

## The run script

`src/run.py` runs dataset x model x seed x method x sparsity and writes the rows above:

```bash
python -m src.run --quick            # CPU smoke test: FordA, both models, seed 0, a few minutes
python -m src.run --preset run1      # pilot: FordA, both models, seed 0, 0.5/0.75/0.9, all methods
python -m src.run --preset run2      # all datasets, sparsities and seeds
python -m src.run --methods masking --sparsities 0.9 --seeds 0 1   # or choose yourself
```

- `no_pruning` always runs once per checkpoint (sparsity 0). Test accuracy is measured once and repeated on the rows for batch sizes 1, 32 and 256.
- `--quick`: 64 samples per split, 1 fine-tuning epoch, batch size 32, rows in `results/quick/`. Without checkpoints it first trains a quick model. CPU runs also write to `results/quick/`.
- Resume: a combination that is already in its CSV is skipped, so start the same command again after a crash. A failing combination is logged with its traceback in `run_<time>.log` (next to the CSVs) and the run goes on; the summary at the end lists what was done, skipped and failed. The log starts with the settings and the git commit.
- Pruning and fine-tuning are seeded per combination, so a rerun gives the same model.
- Methods are listed in `METHODS` in `src/run.py`. Adding one is one line, e.g. `"two_four": Method(two_four.prune, needs_gpu=True)`. Methods with `needs_gpu` are skipped on the CPU and in `--quick` mode. If a method returns `precision="fp16"`, the inputs are cast to fp16 for evaluation and measuring.
- `--save-models` (always on in `--preset run1` and `run2`): every pruned model, the unpruned one included, is also saved as a dense fp32 copy in `dense_models/` next to the CSVs, for the explanations below. SNACK saves the masked model it was converted from (same weights).
- `--explain` (also always on in the presets): when the pruning runs are done, the saved models are explained (see Explanations below), with the rows and plots in `explain/` next to the CSVs and the output in the same log file. If the explanations fail, the pruning results are kept and the summary lists `explanations` as failed.
- `--push-results` (also always on in the presets): at the very end the CSVs and log files of the results folder, the explanations included, are committed to a new branch `results/<preset>-<date>` (e.g. `results/run1-2026-12-18`) and pushed; the branch name is printed. Model files (`.pt`) are never committed. The commit uses a temporary index, so your checked-out branch, working tree and staged files are not touched; a second run on the same day adds a commit to the same branch. If the push fails (no network, no rights), nothing crashes: the run prints which folder holds the results, so they can be pushed by hand.
- `derived_from`: SNACK does not prune itself. It converts the masked model of the masking run with the same dataset, model, seed and sparsity (`snack.from_masked`), so methods 1 and 2 have identical weights. The masked models are saved in `models/` next to the CSVs (gitignored); after a crash SNACK loads the saved model, and only prunes again if that file is missing.

### Measuring

All measuring is in one function, `measure(model, x, device)` in `src/measure.py` (task 5, details and reasons in `docs/benchmark.md`):

- Latency: median and IQR over up to 200 single, synchronised forward passes (CUDA events) after a warm-up of 50.
- Energy: NVML energy counter over a loop of at least 1 s, in joules per sample, idle power included. GPU clock and temperature: median of samples taken during that loop. All three empty on the CPU.
- Peak memory: `torch.cuda.max_memory_allocated` on CUDA. On the CPU it is only the size of the parameters and buffers.
- FLOPs: one sample, from the shapes of a real forward pass: 2 x rows x non-zero weights of every `nn.Linear` and SNACK layer, plus the two attention matmuls. Element-wise work is not counted.

## Explanations

`src/explain.py` (task 11) checks whether a pruned model still looks at the same parts of the series as the unpruned model of the same dataset, model type and seed:

```bash
python -m src.explain --quick                      # CPU smoke test: runs src.run --quick --save-models first
python -m src.explain --run-dir results/raw --plot # the saved models of a real run
python -m src.explain --methods masking --sparsities 0.9 --seeds 0 1
```

`--preset run1` and `run2` already do this at the end of the run, on the same results folder, so nobody has to start it or copy models. By hand it reads the models from `<run dir>/dense_models/`, and it needs no GPU or checkpoints. The files are whole pickled modules (removed blocks and shrunk layers have no fixed config), loaded with `torch.load(..., weights_only=False)`; only load files our own run script wrote. Rows go to `results/explain/` (`results/explain/quick/` for `--quick`, or `--out`). A model that is already in its CSV is skipped.

Choices (say so in the group if you want something else):

- Integrated Gradients (Captum) with 50 steps and a zero baseline. The data is normalised, so zero is the training mean.
- The same 200 test series for every model: a stratified subset of the test set with a fixed seed (`--quick`: 32 series, 8 steps).
- Every model is explained for the true class of the series, not its own prediction, so all models answer the same question. The deletion test also tracks the true class.
- Attributions are computed on the padded input, then the padded time steps are dropped before any metric.
- Importance of a time step = the absolute attributions summed over channels. The signed attributions are kept for the plot.
- Models that give no input gradients (SNACK's kernel, 2:4 sparse weights, fp16) are explained through their dense fp32 equivalent with the same weights: an explanation depends on the function, not on how it is computed. SNACK uses the masked model it came from; a test checks that both give the same attributions.

One row per model in `results/explain/<dataset>_<model>_<method>.csv`, checked by `append_explain_row` against `EXPLAIN_COLUMN_RULES` in `src/interface.py`:

| Column | Meaning |
|---|---|
| `dataset`, `model`, `method`, `target_sparsity`, `actual_sparsity`, `seed` | as in the results format |
| `n_samples` | number of explained test series |
| `spearman_mean`, `spearman_std` | Spearman rank correlation of the importances with the unpruned model, per series |
| `top10_overlap_mean`, `top10_overlap_std` | shared part of the 10% most important time steps (intersection / k), per series |
| `deletion_auc` | deletion test (Petsiuk et al., RISE): the most important time steps are set to the baseline in steps of 5% up to 50%; area under the mean true-class probability, divided by 0.5. Lower means the explanation points at steps the model really uses |
| `deletion_auc_random` | the same with a random order, the same for every model, as a reference |
| `subset_accuracy` | accuracy on the explained series, for context |
| `timestamp`, `git_commit` | as in the results format |

The unpruned model gets a row too (Spearman and overlap 1). `--plot` saves `attributions_<dataset>_<model>_seed<k>.png` for the poster: one test series with the signed attributions of the unpruned model and each method, at the highest selected sparsity.

## Masking: a copy without masks (for SNACK)

`masking.prune` (method 1, `src/methods/masking.py`) keeps the `torch.nn.utils.prune` masks in the returned model: each prunable layer holds `weight_orig` and `weight_mask` and multiplies them on every forward pass. That is the masked baseline we measure, so leave the masks in when timing method 1.

To build SNACK layers from the same weights, take a copy with the masks applied for good:

```python
from src.methods import masking

result = masking.prune(model, 0.9, loaders["train"], loaders["val"], FINETUNE_EPOCHS)
plain = masking.make_permanent(result.model)
```

`plain` has plain `nn.Linear` layers with the pruned weights set to zero, gives the same predictions as `result.model` (up to rounding), and `count_nonzero_weights` gives the same count for both. `result.model` keeps its masks.

## SNACK: converting the masked model

`snack.prune` (method 2, `src/methods/snack.py`) runs `masking.prune` and converts the result, so on its own it gives the same weights as method 1. In the run script, prune once with masking and convert that model instead, so methods 1 and 2 are measured with identical weights and the pruning and fine-tuning are not done twice:

```python
from src.methods import masking, snack

masked = masking.prune(model, 0.9, loaders["train"], loaders["val"], FINETUNE_EPOCHS)
snacked = snack.from_masked(masked.model)  # PrunedResult, same counts as `masked`
```

`from_masked` converts a copy made with `masking.make_permanent`, so `masked.model` keeps its masks and can still be timed as method 1. SNACK needs a CUDA GPU and the compiled kernel (`docs/snack-setup.md`) and runs in fp32 only.

## Tests

`python -m pytest tests/test_interface.py` runs on a CPU in under a minute. It uses `checkpoints/FordA_transformer_seed<k>.pt` if present, otherwise it first trains a quick model on FordA (2 epochs, 64 samples per split). These fixtures are in `tests/conftest.py`, so the tests of each method can use them too (see `tests/test_masking.py`).
