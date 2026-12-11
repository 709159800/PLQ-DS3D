from __future__ import annotations

import os

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension


if os.name == "nt":
    msvc_bin = (
        "C:/Program Files/Microsoft Visual Studio/18/Community/VC/Tools/"
        "MSVC/14.43.34808/bin/Hostx64/x64"
    )
    sdk_bin = "C:/Program Files (x86)/Windows Kits/10/bin/10.0.26100.0/x64"
    os.environ["PATH"] = (
        msvc_bin + os.pathsep + sdk_bin + os.pathsep + os.environ["PATH"]
    )
    cxx_args = ["/O2"]
    nvcc_args = [
        "-O2",
        f"--compiler-bindir={msvc_bin}",
    ]
else:
    cxx_args = ["-O2"]
    nvcc_args = ["-O2"]


setup(
    name="pointops_cuda",
    ext_modules=[
        CUDAExtension(
            "pointops_cuda",
            [
                "src/knnquery/pointnat_knn_api.cpp",
                "src/knnquery/knnquery_cuda.cpp",
                "src/knnquery/knnquery_cuda_kernel.cu",
            ],
            extra_compile_args={
                "cxx": cxx_args,
                "nvcc": nvcc_args,
            },
        )
    ],
    # Visual Studio 2026's developer environment is not inherited reliably by
    # Ninja child processes on Windows. Distutils invokes cl/nvcc directly.
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=False)},
)
