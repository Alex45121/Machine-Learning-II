# Machine Learning II: does pruning make a model faster on a laptop?

Group 8, Machine Learning II (2026–2027), University of Twente:
Alexander Kralev, Airidas Radzvilas, Emma van den Broek, Luka Nikolić, Nikita Marin.

Pruning papers usually report how many FLOPs a method saves, but fewer FLOPs does not
always mean a faster model. We measure five ways of removing parts of a network on a
laptop GPU: **masking** weights, truly sparse **SNACK** layers, NVIDIA **2:4 sparsity**,
**removing neurons** and **removing layers**. They are compared at the same number of
remaining weights on time series classification (UCR/UEA: FordA, ElectricDevices,
StarLightCurves, FaceDetection), on accuracy, speed, energy and memory. Integrated
Gradients is used to check how each method changes what the model relies on.
The full plan is in [proposal/MLII_proposal.pdf](proposal/MLII_proposal.pdf).

**Research question:** *On a laptop GPU, how do five ways of removing parts of a network
compare when each leaves the same number of weights, in accuracy, speed, energy and memory,
and in which parts of the input the model relies on?*

- **Q1** Which methods actually save time, energy or memory, and does this change with batch size (1, 32, 256)?
- **Q2** Does the drop in FLOPs predict the measured speedup?
- **Q3** How much accuracy does each method lose with 50%, 75% or 90% of the weights removed?
- **Q4** How much do the Integrated Gradients scores change after pruning, and do they still
  point to the time steps that really drive the prediction?

## Current status (10 December 2026)

- **Timing laptop:** Emma's RTX 4070 Laptop GPU (8 GB, compute capability 8.9), running in
  **WSL2** (Ubuntu). 2:4 sparsity does not work in native Windows PyTorch, so all
  measurements run in WSL2. Setup: [docs/setup_wsl2.md](docs/setup_wsl2.md).
- **Energy measurement works:** NVML reports both power and the energy counter.
- **2:4 sparsity works** and gives the same output as the dense layer. We use the
  **CUTLASS** backend, which has much less overhead than cuSPARSELt on this laptop.
- **First test: 2:4 is slower than dense at small layer sizes.** The 2:4 time is roughly
  constant, so fixed per-call overhead dominates. The real benchmark should time many
  calls in a loop and include larger widths.
  See [results/2026-12-10_laptop_check_emma.md](results/2026-12-10_laptop_check_emma.md).
- **SNACK** compiles and matches the masked layer on Alexander's RTX 3070 Laptop (Windows 11);
  the steps that were needed are in [docs/lab-session-2026-12-10.md](docs/lab-session-2026-12-10.md).

## Roles

Roles may still change.

| Who       | Role                                         |
|-----------|----------------------------------------------|
| Nikita    | data, measurement setup and masking          |
| Alexander | SNACK                                        |
| Airidas   | 2:4 sparsity                                 |
| Luka      | removing neurons and layers (Torch-Pruning)  |
| Emma      | explanations (Integrated Gradients)          |

## Folder structure

```
proposal/   project proposal: LaTeX source (main.tex, references.bib) and PDF
docs/       setup guides (WSL2 timing laptop) and lab session notes
scripts/    stand-alone scripts, e.g. check_laptop.py (GPU, 2:4 and energy check in one run)
checks/     the per-person checks from before the 10 Dec lab session
results/    measurement results; results/checks/ holds the JSON from checks/
src/        benchmark code: data loading, models, pruning methods (starts 11–21 Dec)
```

## Check a laptop

`scripts/check_laptop.py` prints the GPU info, whether 2:4 sparsity runs and is faster
(both backends, several layer sizes) and whether NVML reports power and energy.

```bash
pip install torch nvidia-ml-py     # torch must be a CUDA build
python scripts/check_laptop.py
```

On Windows, run it inside WSL2 (see [docs/setup_wsl2.md](docs/setup_wsl2.md)): in native
Windows the 2:4 test fails. Save the output as a file in `results/`, like Emma's.

## Setup

On WSL2, `bash scripts/setup_wsl2.sh` does everything below, including SNACK
(see [docs/setup_wsl2.md](docs/setup_wsl2.md)). By hand:

1. Python 3.10–3.12 is safest (CUDA extensions such as SNACK lag behind new Python versions).
2. Create an environment:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate     Linux/WSL/macOS: source .venv/bin/activate
   ```
3. Install **PyTorch with CUDA** using the selector at <https://pytorch.org/get-started/locally/>.
   On Windows, plain `pip install torch` gives a CPU-only build. Check with:
   ```bash
   python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   ```
4. Install the rest: `pip install -r requirements.txt`

### SNACK

Clone <https://github.com/JafarBadour/snack-snn> next to this repo and build its CUDA kernel.
On Windows this needed extra steps (newer torch, MSVC prompt, ninja, C++20 flags), see the
SNACK section in [docs/lab-session-2026-12-10.md](docs/lab-session-2026-12-10.md).

## Working together

- Don't commit to `main` directly. Make a branch (`<name>/<what>`, e.g. `airidas/2to4-benchmark`),
  push it, and open a pull request. One other person looks at it before merging.
- Commit code, results and notes, not datasets or model checkpoints (`data/`, `*.pt`, `*.pth`,
  `*.ckpt` and LaTeX build files are ignored).
- Timing measurements only count when they come from the timing laptop, plugged in, in its
  highest power mode, with nothing else running.

## Timeline

| When         | Steps                                                         |
|--------------|---------------------------------------------------------------|
| 7–10 Dec     | Check GPUs; run SNACK and 2:4 examples; lab session feedback   |
| 11–21 Dec    | Use feedback; data, unpruned models, benchmark script          |
| 22 Dec–4 Jan | Each method once on one dataset (holidays)                     |
| 5–18 Jan     | Full runs: all methods, sizes, datasets, seeds                 |
| 19–25 Jan    | Integrated Gradients and comparisons                           |
| 26 Jan–end   | Analysis, poster, report                                       |
