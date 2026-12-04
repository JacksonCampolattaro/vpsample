"""Build the C++ extension."""

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension

setup(
    ext_modules=[
        CppExtension(
            "vpsample._C",
            sources=["src/vpsample/module.cpp"],
            extra_compile_args=["-O3", "-std=c++20"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
