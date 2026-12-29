# Setting up the timing laptop (WSL2)

2:4 sparsity does not work in native Windows PyTorch, so all measurements run in WSL2.

1. PowerShell as administrator: `wsl --install`, then restart.
2. Open Ubuntu from the Start menu and choose a username and password.
3. Check the GPU: `nvidia-smi` (do not install an NVIDIA driver inside Ubuntu).
4. Clone this repo in your Linux home folder (not under `/mnt/c/`, that is slow) and run the setup script:
   ```bash
   cd ~
   git clone https://github.com/Alex45121/Machine-Learning-II
   bash Machine-Learning-II/scripts/setup_wsl2.sh
   ```
   It installs the compiler, PyTorch, `requirements.txt` and `nvcc`, compiles SNACK in `~/snack-snn`
   and checks SNACK on the GPU. It downloads several GB. If it stops, fix what it says and run it again.
5. In every new Ubuntu window: `cd ~/Machine-Learning-II && source .venv/bin/activate`.
6. Check 2:4 sparsity and the energy readings with `python scripts/check_laptop.py`.

Windows files are under `/mnt/c/`.

Before every measurement session: laptop plugged in, highest power mode, nothing else running, no driver updates during the project.
