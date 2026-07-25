"""Build the `local_geodesic` pybind11 extension (localized geodesic FMM).

Usage (from this directory, in the `geo_splat` conda env):
    python setup.py build_ext --inplace
or simply:
    bash build.sh

Produces local_geodesic.<abi>.so next to this file. Pure STL + OpenMP, no
external dependencies. See README.md.
"""
import sys
from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext

# NOTE: -ffast-math is intentionally NOT used. The exact VTP/MMP solvers rely on
# precise IEEE floating-point comparisons, and both paths use std::isinf (which
# -ffast-math's implied -ffinite-math-only may miscompile). The approximate FMM is
# unaffected within its test tolerances.
extra_compile_args = ["-O3", "-std=c++17", "-fopenmp"]
extra_link_args = ["-fopenmp"]
if sys.platform == "darwin":  # macOS clang: OpenMP via libomp if present
    extra_compile_args = ["-O3", "-std=c++17"]
    extra_link_args = []

ext_modules = [
    Pybind11Extension(
        "local_geodesic",
        # bindings.cpp = FMM path + dispatch; exact_{vtp,mmp}.cpp = ODR-isolated
        # vendored exact solvers (each wraps its own geodesic:: library copy).
        ["src/bindings.cpp", "src/exact_vtp.cpp", "src/exact_mmp.cpp"],
        extra_compile_args=extra_compile_args,
        extra_link_args=extra_link_args,
        cxx_std=17,
    ),
]

setup(
    name="local_geodesic",
    version="0.1.0",
    description="Localized parallel geodesic neighbour solver (FMM) for RaDe-GS",
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
)
