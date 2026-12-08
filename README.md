# Machine Learning II: pruning benchmark

Group project for Machine Learning II. We compare pruning / sparsity methods
(2:4 semi-structured sparsity, SNACK, DSN, structured pruning with Torch-Pruning)
on time series models, measuring accuracy, speed and energy, and use
Integrated Gradients to look at what the pruned models still attend to.

## This week: checks before the lab session (Thursday 10 December)

Each person has one script in [`checks/`](checks/). Fill in the `TODO`s, run it,
and commit the JSON it writes to `results/checks/`. Then write a summary line in
[`docs/lab-session-2026-12-10.md`](docs/lab-session-2026-12-10.md).
**If your check fails, still commit the result**: the script saves the error for you.

| Step | Who       | Script                               | Done when you know…                                      |
|------|-----------|--------------------------------------|----------------------------------------------------------|
| 1    | everyone  | `checks/step1_gpu_info.py` (ready)   | GPU, VRAM, driver, OS, and whether 2:4 is supported       |
| 2    | Nikita    | (no script) pick the timing laptop   | which laptop, and that it can stay unchanged until January |
| 3    | Airidas   | `checks/step3_semi_structured_24.py` | does 2:4 run, and is it faster than dense fp16            |
| 4    | Alexander | `checks/step4_snack.py`              | does the CUDA kernel compile, does output match masked layer |
| 5    | Nikita    | `checks/step5_nvml_energy.py`        | does NVML report power and energy, or do we need a fallback |
| 6a   | Luka      | `checks/step6a_torch_pruning.py`     | can we remove channels from one layer of a small model    |
| 6b   | Emma      | `checks/step6b_captum_ig.py`         | does Integrated Gradients run on a tiny time series model |

Run from the repo root:

```bash
python checks/step1_gpu_info.py --who <your-name>
```

## Setup

1. Python 3.10–3.12 is safest (some CUDA extensions lag behind new Python versions).
2. Create an environment:
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
   ```
3. Install **PyTorch with CUDA** using the selector at <https://pytorch.org/get-started/locally/>.
   On Windows, plain `pip install torch` gives a CPU-only build. Check with:
   ```bash
   python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
   ```
4. Install the rest: `pip install -r requirements.txt`

### Method-specific installs

- **SNACK**: _Alexander: add the repo link and the steps that worked for you here._

## Repository layout

```
checks/    pre-session checks, one script per person (this week)
results/   outputs; results/checks/ holds the JSON from the checks
docs/      session notes, plan, feedback
src/       benchmark code (starts after the session, see below)
```

## Working together

- Don't commit to `main` directly. Make a branch (`<name>/<what>`, e.g. `airidas/2to4-check`),
  push it, and open a pull request. One other person looks at it before merging.
- Commit results and notes, not datasets or model checkpoints (`data/` and `checkpoints/` are ignored).

## Timeline

- **Before 10 Dec**: checks above, results in `docs/lab-session-2026-12-10.md`.
- **10 Dec**: lab session; ask the questions in the session notes.
- **11–21 Dec**: adjust the plan with the feedback; load the data, train the unpruned models,
  write the first benchmark script, so everyone can work on their method over the holidays.
- **January**: run the benchmark on the timing laptop; poster and report (deadline: to confirm at the session).
