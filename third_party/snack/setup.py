"""Fixed setup.py for SNACK (https://github.com/JafarBadour/snack-snn, commit 2bf16e7).
Copy over snack-snn/sparse/mult/setup.py before compiling. Adds the C++20 flags that
newer PyTorch needs, for both Windows (MSVC) and Linux / WSL2 (gcc)."""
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
