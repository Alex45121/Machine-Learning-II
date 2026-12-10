# Lab session, Thursday 10 December 2026

Fill this in **before** the session. Write down failures too: a failed test is a useful result.
The raw output of each check is in `results/checks/<name>_<step>.json`.

## Step 1: laptops (everyone)

| Who       | GPU model       | VRAM | Driver | OS         | Supports 2:4 (CC ≥ 8.0)? |
|-----------|-----------------|------|--------|------------|--------------------------|
| Nikita    |                 |      |        |            |                          |
| Alexander | RTX 3070 Laptop | 8 GB | 621.40 | Windows 11 | Yes           (CC 8.6)   |
| Alexander |                 |      |        |            |                          |
| Luka      |                 |      |        |            |                          |
| Emma      |                 |      |        |            |                          |

## Step 2: timing laptop (Nikita)

- Chosen laptop / owner:
- GPU + VRAM:
- Can it stay set up the same way until January? (driver, CUDA, torch versions frozen)

## Step 3: 2:4 sparsity (Airidas)

- Runs at all?
- Layer shape tested:
- Dense ms / sparse ms / speedup:
- Problems:

## Step 4: SNACK (Alexander)

- CUDA kernel compiles on (OS): Windows 11, yes, but only with torch 2.14.1+cu130 (system CUDA 13.3; SNACK's pinned torch 2.5.1+cu121 fails), the MSVC x64 Native Tools prompt, `pip install ninja`, and SNACK's setup.py changed to C++20 + `/Zc:__cplusplus` + `/Zc:preprocessor`.
- Output matches masked layer: yes, at batch 1/32/256, max abs diff 4.6e-5 (1024x1024 layer, 90% sparse).

## Step 5: NVML energy (Nikita)

- `nvidia-smi --query-gpu=power.draw` →
- `nvmlDeviceGetPowerUsage` →
- `nvmlDeviceGetTotalEnergyConsumption` →
- Fallback if not supported:

## Step 6: smaller checks

- Torch-Pruning (Luka):
- Captum Integrated Gradients (Emma):

## Questions for the session

- [ ] Is the scope right, with 5 methods, 4 datasets and 5 seeds? Or should we cut something now?
- [ ] Can we ask Elena Mocanu's group about SNACK if we get stuck? (SNACK and DSN both come from that group.)
- [ ] Is there a cluster we can use for training?
- [ ] When are the poster and report due? (Our timeline still says "26 Jan – end".)
- [ ] _add your own_

## Feedback received

_Write down what we were told, then turn it into changes to the plan (11–21 December)._
