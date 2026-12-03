"""Build the C++ extension."""

import sys

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

# ATen's at::parallel_for only parallelizes when this translation unit is
# compiled with OpenMP. Linux PyTorch wheels use OpenMP; other platforms fall
# back to the serial path.
openmp_flags = ["-fopenmp"] if sys.platform.startswith("linux") else []

setup(
    ext_modules=[
        CppExtension(
            "vpsample._C",
            sources=["src/vpsample/module.cpp"],
            extra_compile_args=["-O3", "-std=c++20", *openmp_flags],
            extra_link_args=openmp_flags,
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
