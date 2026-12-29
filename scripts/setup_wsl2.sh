#!/usr/bin/env bash
# One-command setup of this project and SNACK in Ubuntu on WSL2.
#
#     bash scripts/setup_wsl2.sh
#
# Installs the compiler, a Python environment in .venv, PyTorch, requirements.txt and the
# CUDA compiler (nvcc), then compiles SNACK in ../snack-snn and checks it on the GPU.
# Safe to run again: it continues where it stopped and recompiles SNACK.
#
#     --no-gpu    skip everything that needs a GPU (only to test this script)
#
# Everything except the Ubuntu packages stays inside .venv and ../snack-snn.
# It never installs an NVIDIA driver: WSL2 uses the one from Windows.
set -Eeuo pipefail

# torch's CUDA version and nvcc must match, so change these two together:
# torch 2.15.0 for Linux is built with CUDA 13.2 (same torch as the timing laptop on 10 Dec).
TORCH_VERSION=2.15.0
CUDA_VERSION=13.2.2
SNACK_URL=https://github.com/JafarBadour/snack-snn
SNACK_COMMIT=2bf16e7ab5ecfed33b86cc578f4eb27c694108fd

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
VENV=$REPO/.venv
SNACK_REPO=${SNACK_REPO:-$(dirname "$REPO")/snack-snn}
BUILD_LOG=$REPO/snack_build.log
GPU=1

step() { printf '\n\033[1;34m=== %s\033[0m\n' "$*"; }
die() { printf '\n\033[1;31mSTOPPED: %s\033[0m\n' "$*" >&2; exit 1; }
trap 'die "a command failed (line $LINENO). Read the message above, fix it, and run the script again."' ERR

for arg in "$@"; do
    case $arg in
        --no-gpu) GPU=0 ;;
        *) die "unknown option: $arg" ;;
    esac
done

step "1/6 Checking WSL2 and the GPU"
[ "$(uname -s)-$(uname -m)" = Linux-x86_64 ] || die "run this inside Ubuntu (WSL2), not in Windows."
case $REPO in
    /mnt/[a-z]/*) die "this repo is on the Windows disk ($REPO), which is slow from Linux. Clone it in your Linux home folder: cd ~ && git clone https://github.com/Alex45121/Machine-Learning-II" ;;
esac
if [ "$GPU" = 1 ]; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader ||
        die "Ubuntu does not see the GPU. Update the NVIDIA driver in Windows, run 'wsl --update' and 'wsl --shutdown' in PowerShell, open Ubuntu again and retry. Do not install a driver inside Ubuntu."
fi

step "2/6 Ubuntu packages (compiler, git, Python)"
missing=()
for package in build-essential git python3-dev python3-venv; do
    dpkg -s "$package" >/dev/null 2>&1 || missing+=("$package")
done
if [ ${#missing[@]} -gt 0 ]; then
    echo "Installing ${missing[*]}. If it asks for a password, that is your Ubuntu one; nothing shows while you type."
    if [ "$(id -u)" = 0 ]; then sudo=(); else sudo=(sudo); fi
    "${sudo[@]}" apt-get update
    "${sudo[@]}" apt-get install -y "${missing[@]}"
else
    echo "Already installed."
fi

step "3/6 Python environment in $VENV"
[ -x "$VENV/bin/pip" ] || "${PYTHON:-python3}" -m venv --clear "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python --version
python -m pip install --quiet --upgrade pip  # Ubuntu 24.04's own pip cannot build SNACK

step "4/6 PyTorch, nvcc and the project's packages (several GB, the longest step)"
python -m pip install "torch==$TORCH_VERSION" "cuda-toolkit[nvcc,cccl]==$CUDA_VERSION" \
    setuptools wheel ninja -r "$REPO/requirements.txt"
# nvcc from pip; the linker wants the name libcudart.so, which that package leaves out.
CUDA_HOME=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')/nvidia/cu13
export CUDA_HOME
[ -e "$CUDA_HOME/lib/libcudart.so" ] || ln -s libcudart.so.13 "$CUDA_HOME/lib/libcudart.so"
"$CUDA_HOME/bin/nvcc" --version | tail -n 2
if [ "$GPU" = 1 ]; then
    python - <<'PY' || die "PyTorch does not see the GPU."
import torch

assert torch.cuda.is_available()
print("torch", torch.__version__, "on", torch.cuda.get_device_name(0))
PY
fi

step "5/6 SNACK in $SNACK_REPO"
[ -d "$SNACK_REPO/.git" ] || git clone "$SNACK_URL" "$SNACK_REPO"
git -C "$SNACK_REPO" checkout --quiet -- sparse/mult/setup.py  # undo our copy of a previous run
git -C "$SNACK_REPO" checkout --quiet "$SNACK_COMMIT"
cp "$REPO/third_party/snack/setup.py" "$SNACK_REPO/sparse/mult/setup.py"
echo "Compiling the CUDA kernel (about a minute)..."
if ! python -m pip install -v -e "$SNACK_REPO/sparse/mult" --no-build-isolation >"$BUILD_LOG" 2>&1; then
    grep -E "error|Error" "$BUILD_LOG" | head -n 20 || true
    die "SNACK did not compile. The full output is in $BUILD_LOG."
fi
python -c "import torch, sparse_tensor_multiply; print('compiled:', sparse_tensor_multiply.__file__)"

step "6/6 Checking that everything works"
cd "$REPO"
python -c "import aeon, captum, fvcore, pynvml, sklearn, torch_pruning; print('packages import')"
if [ "$GPU" = 1 ]; then
    # "-wsl2" so it does not overwrite the results of the Windows check.
    python checks/step4_snack.py --who "$(id -un)-wsl2" --snack-repo "$SNACK_REPO"
    SNACK_REPO=$SNACK_REPO python -m pytest -q tests/test_snack.py
else
    echo "Skipped the GPU checks (--no-gpu)."
fi

printf '\n\033[1;32mDONE.\033[0m In every new Ubuntu window, start with:\n\n    cd %s && source .venv/bin/activate\n' "$REPO"
