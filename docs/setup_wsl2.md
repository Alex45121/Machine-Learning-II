# Setting up the timing laptop (WSL2)

2:4 sparsity does not work in native Windows PyTorch, so all measurements run in WSL2.

1. PowerShell as administrator: `wsl --install`, then restart.
2. Open Ubuntu from the Start menu and choose a username and password.
3. Check the GPU: `nvidia-smi` (do not install an NVIDIA driver inside Ubuntu).
4. Install Python and packages:
   ```
   sudo apt update && sudo apt install -y python3-pip python3-venv
   python3 -m venv ~/venv && source ~/venv/bin/activate
   pip install torch nvidia-ml-py
   ```
5. Windows files are under `/mnt/c/`. Run `python scripts/check_laptop.py` from the repo.

Before every measurement session: laptop plugged in, highest power mode, nothing else running, no driver updates during the project.
