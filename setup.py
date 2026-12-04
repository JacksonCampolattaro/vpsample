"""Build the C++ extension."""

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

setup(
    ext_modules=[
        CppExtension(
            "vpsample._C",
            sources=["src/vpsample/module.cpp"],
            # -mavx2 matches the old JIT build and benchmarked faster than
            # -march=native on the target machine.
            extra_compile_args=[
                "-O3", "-std=c++20", "-mavx2", "-flto", "-fno-math-errno", "-funroll-loops"
            ],
            extra_link_args=["-flto"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
