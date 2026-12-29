# Installing SNACK

**On WSL2, use `bash scripts/setup_wsl2.sh`** ([setup_wsl2.md](setup_wsl2.md)): it does all the steps below.

SNACK: https://github.com/JafarBadour/snack-snn (Badour, van Keulen, Mocanu, NeurIPS 2026).
It is not on pip: you clone it and compile its CUDA kernel yourself.
Clone it next to this repo, so `--snack-repo ../snack-snn` works, and check out the commit we tested:

```
git clone https://github.com/JafarBadour/snack-snn
cd snack-snn
git checkout 2bf16e7ab5ecfed33b86cc578f4eb27c694108fd
```


```
Project/
  Machine-Learning-II/
  snack-snn/
```

## 1. Replace `snack-snn/sparse/mult/setup.py`

SNACK's own setup.py does not pass the C++ flags newer PyTorch needs. Our fixed version is in
this repo at `third_party/snack/setup.py`. Copy it over SNACK's (from the folder that holds both repos):

```
# Windows
copy Machine-Learning-II\third_party\snack\setup.py snack-snn\sparse\mult\setup.py
# Linux / WSL2
cp Machine-Learning-II/third_party/snack/setup.py snack-snn/sparse/mult/setup.py
```

It works on Windows (MSVC) and Linux / WSL2 (gcc). For reference, its content:

```python
import os

import torch

# PyTorch 2.x: if no device is visible and this is unset, _get_cuda_arch_flags() can crash.
if not os.environ.get("TORCH_CUDA_ARCH_LIST") and not torch.cuda.is_available():
    os.environ["TORCH_CUDA_ARCH_LIST"] = "8.9"

from setuptools import setup

from torch.utils.cpp_extension import BuildExtension, CUDAExtension

if os.name == "nt":  # Windows (MSVC)
    extra = {
        "cxx": ["/std:c++20", "/Zc:__cplusplus", "/Zc:preprocessor"],
        "nvcc": ["-std=c++20", "-Xcompiler", "/Zc:__cplusplus", "-Xcompiler", "/Zc:preprocessor"],
    }
else:  # Linux / WSL2 (gcc)
    extra = {"cxx": ["-std=c++20"], "nvcc": ["-std=c++20"]}

setup(
    name="sparse_tensor_multiply",
    ext_modules=[
        CUDAExtension(
            name="sparse_tensor_multiply",
            sources=[
                "sparse_tensor_multiply.cpp",
                "sparse_tensor_multiply_kernel.cu",
                "conv2d_sparse_tensor_multiply.cpp",
                "conv2d_sparse_tensor_multiply_kernel.cu",
            ],
            extra_compile_args=extra,
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
```

## 2. Make torch's CUDA version match `nvcc`

The major version must match (12 with 12, 13 with 13). Check with
`nvcc --version` and `python -c "import torch; print(torch.version.cuda)"`.
With CUDA 13.x installed: `pip install torch --index-url https://download.pytorch.org/whl/cu130`.

## 3. Compile

**Windows** (tested: Windows 11, RTX 3070 Laptop, CUDA 13.3, torch 2.14.1+cu130):
needs Visual Studio Build Tools with "Desktop development with C++". Open the
"x64 Native Tools Command Prompt for VS 2022", activate the environment, then:

```
pip install ninja
cd snack-snn
pip install -e sparse/mult --no-build-isolation
```

**Linux / WSL2**: `scripts/setup_wsl2.sh` does this, with `nvcc` from pip (`cuda-toolkit[nvcc]`), so there is
no separate CUDA install. By hand, with your own CUDA toolkit:

```bash
pip install ninja
cd snack-snn
pip install -e sparse/mult --no-build-isolation
```

## 4. Check it

From this repo:

```
python checks/step4_snack.py --who <name> --snack-repo ../snack-snn
```

`"outputs_match": true` means SNACK gives the same output as the masked layer.

## Gotchas when using `Snack(dense_weight=...)`

- It wants the weight as (in, out): pass `linear.weight.t()`, not `linear.weight`.
- Pass an `initializer` class even when giving `dense_weight`, or it crashes.
- The bias is random, not copied: copy it by hand.
- Indices are recast to uint16 on every forward; cast them once after building, or timings look worse.
- Indices are uint16, so layers must be smaller than 65536 units.
