# Baseline models and training (task 4)

Airidas, 11 Dec 2026. Code: `src/models.py`, `src/train.py`, `scripts/sweep_baseline.py`, tests in `tests/test_models.py`.

Every pruning method starts from the same trained, unpruned model. This file explains how that model is built, how it is trained, what the first runs gave, and what we are changing before Run 1 on 18 Dec.

## How to use it

```bash
python -m src.train --dataset FordA --model transformer --seed 0
python -m src.train --dataset FordA --model mlp --width 256 --seed 0
python -m src.train --quick                 # 2 epochs on 64 samples per split, for a smoke test
python scripts/sweep_baseline.py            # 8-run sweep, see below
```

Each run writes `results/train/<dataset>_<model>_seed<k>.json` and a checkpoint in `checkpoints/` (gitignored). To load a model in your own method:

```python
from src.models import load_checkpoint, prunable_linears
model, ckpt = load_checkpoint("checkpoints/FordA_transformer_seed0.pt")
for name, layer in prunable_linears(model).items():
    ...  # blocks.0.attn.q, blocks.0.ff.fc1, ...
```

## The two models

### Patch Transformer

```
input (batch, channels, length)       FordA: (B, 1, 512)
  cut into patches of 16 time steps    -> 32 patches
  embed: Linear(channels*16 -> 128)   + learned position embedding
  blocks[0..3], each:
      attention: q, k, v, out   Linear(128 -> 128), 4 heads
      feed-forward: fc1 Linear(128 -> 512), GELU, fc2 Linear(512 -> 128)
  LayerNorm, mean over patches
  head: Linear(128 -> n_classes)
```

About 800k parameters on FordA, of which 786k sit in the blocks. Patch length 16 was chosen by the sweep on 11 Dec (see below); before that it was 8.

### MLP

The series is flattened, then `embed` Linear(channels*length -> width) + ReLU, then `depth` blocks of Linear(width -> width) + ReLU + Dropout, then `head`. Use `--width 256`. At width 128 only half of the MLP's weights are prunable (66k of 131k), because the first layer on a 500-step input is as big as all the blocks together. At 256 the blocks hold 262k of 395k.

## Design choices and the reasons for them

Each choice below exists so that all five methods can work on the same model and be compared fairly.

1. Attention is four separate `nn.Linear` layers (q, k, v, out). PyTorch's `nn.MultiheadAttention` keeps q, k and v in one raw weight tensor. SNACK and `to_sparse_semi_structured` can only replace an `nn.Linear`, so with the built-in module neither method could touch attention at all.

2. Every prunable layer has both sizes divisible by 64. 2:4 sparsity with the CUTLASS backend in fp16 needs at least 32 rows and 64 columns, and GPU matrix kernels tend to run fastest on sizes like these. Keep `--width` at 128 or 256 and `mlp_ratio` a whole number, and the rule holds. A test checks it.

3. The repeated blocks live in `model.blocks`, an `nn.ModuleList`, and every block maps width to width. Layer removal is then `del model.blocks[i]` and the rest of the model still fits. A test removes two blocks and runs a forward pass.

4. `prunable_linears(model)` returns only the `nn.Linear` layers inside the blocks. `embed` and `head` stay dense. Their sizes come from the dataset (FordA has 2 classes, so `head` is 128 x 2), they are not multiples of 64, and they are a small share of the weights. Every method should call this function, so that all of them prune the same set of layers. If one method also pruned `head`, its speed and accuracy numbers would not be comparable to the others.

5. Attention reads the number of heads from the tensor at run time. If neuron removal cuts a whole head (say q, k and v go from 128 to 96 outputs), the model still runs after `attn.n_heads` is set to 3. A test checks this case.

6. The series is padded to a multiple of the patch length. FordA has 500 steps, so with patch 16 it becomes 512 (with patch 8 it was 504). The MLP gets the same padding, so both models see the same input.

## Training choices

| Setting | Value | Reason |
|---|---|---|
| Optimiser | AdamW, weight decay 0.05 | standard for small Transformers |
| Learning rate | 1e-3, 5-epoch linear warmup, then cosine decay to 0 | warmup added 11 Dec, lr kept after the sweep |
| Patch length | 16 | chosen by the 11 Dec sweep |
| Dropout | 0.1 | chosen by the 11 Dec sweep |
| Epochs | up to 100, early stop after 30 epochs with no better val acc | patience raised from 15 on 11 Dec |
| Batch size | 64 | |
| Gradient clipping | norm 1.0 | stops single bad batches from wrecking the run |
| Precision | fp32 | SNACK needs fp32; 2:4 retraining in fp16 is a separate step (task 8) |
| Validation split | 20% of the training set, stratified, `split_seed=0` | Nick's loader |
| Model selection | the epoch with the best val accuracy | the test score is computed once, on that epoch |

The validation split never changes between runs. Only `--seed` changes, and it controls the weight initialisation and the shuffle order. When two seeds give different results, the validation set is the same in both, so the difference comes from the model.

The test set is used once per run, after training, on the best-val checkpoint. We never pick a setting or an epoch by its test score, because that would make the test number too optimistic.

## First results (11 Dec, before the fix)

Run on Airidas's laptop (RTX 3060 Laptop, torch 2.14.1+cu130, native Windows), seed 0, old settings (no warmup, patience 15):

| Model | Val acc | Test acc | Final train loss | Stopped at | Time |
|---|---|---|---|---|---|
| Transformer, width 128 | 0.818 | 0.788 | 0.257 | epoch 38 of 100 | 28 s |
| MLP, width 256 | 0.811 | 0.770 | 0.035 | epoch 23 of 100 | 6 s |

For reference, published FordA accuracies are much higher. One benchmark comparison lists WEASEL at 0.977 and InceptionTime at 0.969 ("Plotting time: On the usage of CNNs for time series classification", arXiv 2102.04179, Table 22).

The Transformer result is too low to use as a baseline. If the unpruned model is weak, a sentence like "pruning cost 2% accuracy" tells us little.

The training loss explains most of it. The Transformer ended at 0.257, so it could not fit even the training data. It was underfitting. Two of our settings made that likely:

- Patience 15 stopped the run at epoch 38. With a cosine schedule over 100 epochs, the learning rate at epoch 38 was still about two thirds of its starting value. The model never reached the low learning rates where training settles.
- There was no warmup. Transformers often train badly when the first updates use the full learning rate, because attention weights start out random.

The MLP has the opposite problem: training loss 0.035 against test 0.77, so it overfits. That is normal for an MLP on raw time series, and it only has to be a reasonable second model. We leave it as it is.

The gap between val and test (about 3 points) is partly noise. The validation set has about 720 samples, so its accuracy moves by roughly 1.5 points from one epoch to the next. Taking the best of many noisy epochs also inflates the val number a little.

## Fix and sweep plan (11 Dec)

Code changes in `src/train.py`:

- `--warmup-epochs 5` (new): the learning rate rises linearly over 5 epochs, then follows the cosine decay.
- `--patience` default 30 (was 15).
- `--name` (new): sets the file name, so sweep runs don't overwrite each other.
- The result JSON now also stores `train_args` (lr, weight decay, warmup, batch size, patience, max epochs).

`scripts/sweep_baseline.py` trains the Transformer on FordA with 8 settings:

| Setting | Values | Why this setting |
|---|---|---|
| Learning rate | 1e-3, 3e-4 | the most likely cause of the poor fit |
| Patch length | 8, 16 | 16 gives 32 tokens instead of 63, each token sees a longer stretch of signal |
| Dropout | 0.1, 0.0 | the model underfits, so dropout may only hold it back |

All runs use seed 0 and the same validation split. The script writes `results/sweep/FordA_transformer_summary.md`, ranked by validation accuracy. A finished run is skipped when the script runs again, so an interrupted sweep picks up where it stopped. On the RTX 3060 one run takes about a minute, so the sweep takes about 10 minutes. Before running it we set two rules: choose by validation accuracy only, and aim for about 0.90 test accuracy. Below about 0.85 we would have treated the patch Transformer itself as the limit.

We kept the grid small on purpose. Eight runs is enough to see whether the problem is the learning rate, the patch size or regularisation. A larger search on one validation set of 720 samples would mostly find settings that fit the noise.

## Sweep results (11 Dec)

Run on the RTX 3060 laptop, seed 0, all 8 settings. Full table: `results/sweep/FordA_transformer_summary.md`.

| lr | patch | dropout | val acc | test acc | best epoch |
|---|---|---|---|---|---|
| 1e-3 | 16 | 0.1 | 0.915 | 0.899 | 28 |
| 3e-4 | 16 | 0.1 | 0.910 | 0.906 | 19 |
| 3e-4 | 16 | 0 | 0.910 | 0.898 | 24 |
| 1e-3 | 16 | 0 | 0.909 | 0.878 | 21 |
| 3e-4 | 8 | 0.1 | 0.864 | 0.842 | 71 |
| 3e-4 | 8 | 0 | 0.854 | 0.849 | 23 |
| 1e-3 | 8 | 0 | 0.827 | 0.802 | 52 |
| 1e-3 | 8 | 0.1 | 0.824 | 0.821 | 20 |

Patch length is the setting that matters. All four runs with patch 16 reach 0.909 to 0.915 validation accuracy, and all four with patch 8 stay between 0.82 and 0.86. A token of 16 steps carries a longer piece of the engine signal, and the model attends over 32 tokens instead of 63.

Learning rate and dropout make little difference once the patch is 16. The four patch-16 runs lie within 0.7 points of each other, and the validation accuracy of a single run moves by about 1.5 points from epoch to epoch. We can't separate them on one seed.

We follow the rule we set before the sweep and take the highest val accuracy: lr 1e-3, patch 16, dropout 0.1. Its test accuracy is 0.899, against 0.788 before the fix. lr 1e-3 and dropout 0.1 were already the defaults, so only the patch length changed. `--patch-len` in `src/train.py` and `patch_len` in `ModelConfig` now default to 16.

The model no longer underfits. For the patch-16 runs the training loss ends between 0.00 and 0.03, and the best val epoch comes between 19 and 28, after which the model starts to overfit and early stopping ends the run.

The trend suggests patch 32 could be better again. We did not test it. The grid was fixed before the sweep, the result already meets the target, and adding settings after seeing results is how a search starts fitting the validation noise.

## Final FordA baselines (11 Dec)

Chosen setting (lr 1e-3, patch 16, dropout 0.1, warmup 5, patience 30), three seeds each, RTX 3060 laptop in native Windows. Files: `results/train/FordA_<model>_seed<k>.json`. The checkpoints stay on Airidas's laptop (`checkpoints/` is gitignored).

| Model | Seed | Val acc | Test acc | Best epoch | Epochs run |
|---|---|---|---|---|---|
| Transformer | 0 | 0.915 | 0.899 | 28 | 58 |
| Transformer | 1 | 0.907 | 0.894 | 43 | 73 |
| Transformer | 2 | 0.902 | 0.880 | 38 | 68 |
| MLP, width 256 | 0 | 0.814 | 0.802 | 24 | 54 |
| MLP, width 256 | 1 | 0.810 | 0.769 | 51 | 81 |
| MLP, width 256 | 2 | 0.809 | 0.770 | 69 | 99 |

| Model | Test acc, mean ± sd over 3 seeds | Prunable weights |
|---|---|---|
| Transformer | 0.891 ± 0.010 | 786k of 800k (98%) |
| MLP, width 256 | 0.780 ± 0.019 | 262k of 395k (66%) |

### What these numbers mean for the pruning runs

Seeds alone move test accuracy by about 2 points (Transformer 0.880 to 0.899). A pruning method that "loses 1 point" on one seed may have lost nothing. Every method should prune all three checkpoints and report the mean and spread, and compare each pruned model with its own unpruned seed.

Val accuracy is higher than test accuracy on all six runs, by 1.3 to 4.1 points. FordA's train and test data come from the same conditions, so the likely reason is selection: we keep the epoch with the best val score, and that score is partly luck. Report test accuracy, never val.

The MLP memorises the training set (training loss reaches 0.000) and stays near 0.78. It is weaker than the Transformer by 11 points. That is fine for its role as a second, simpler architecture, but a pruning result on the MLP says less about accuracy loss, because there is less accuracy to lose.

### Two side findings

Training is deterministic on this setup. Transformer seed 0 reproduced the sweep run exactly: the same loss and val accuracy at all 58 epochs. Anyone with the same code, seed and GPU type should get the same checkpoint.

Wall-clock time is not. The same seed 0 run took 38.6 s in the sweep and 63.7 s later the same day, for identical work (58 epochs each). Per epoch the four Transformer runs took 0.66, 0.66, 0.81 and 1.10 s. That is a 65% spread on one laptop with no code change. Training time is not part of our measurements, but inference latency is, and the same thing will happen there unless we control the laptop: plugged in, highest power mode, nothing else running, the GPU allowed to cool between runs. Emma's setup notes already ask for this; these runs show why it matters. The benchmark script (task 5) should also record the GPU clock and temperature with each measurement, so that a slow run can be spotted afterwards.

## Next steps

1. Repeat the baseline for ElectricDevices, StarLightCurves and FaceDetection with the same setting, three seeds each. If one comes out far below published results, run the 8-setting sweep on it.
2. Hand the three FordA Transformer checkpoints to the group, so the five methods can start from them before Run 1 on 18 Dec.

## Tests

`python -m pytest -q -m "not slow"` runs on a CPU in under a minute. The tests cover the output shape on all four dataset shapes, the multiple-of-64 rule, layer removal, head removal, checkpoint save and load, the warmup schedule, a 2-epoch training run on fake data, and the sweep (including the skip-if-done behaviour). One test converts every prunable layer to 2:4 and runs the model. It is skipped without a CUDA GPU of compute capability 8.0 or higher, and it fails in native Windows, where 2:4 is not supported; run it in WSL2.
