# torch-voxel-subsample
A small library for fast voxel subsampling of point-clouds. Adapted from [DeLA's approach](https://github.com/Matrix-ASC/DeLA_v2/blob/main/utils/cutils/srcs/grid_subsampling.cpp).

## Installation

`vpsample` requires Python 3.12+, PyTorch 2.5.1+, and a C++ compiler. The
extension is built at install time, so no compiler is needed at import time.

The extension must be built against the same PyTorch version used at runtime.
When installing from a git checkout, pass `--no-build-isolation` so the build
sees your installed torch; this repository sets `no-build-isolation` for uv,
so `uv sync` already does this.

## Development

```bash
uv sync
uv run pytest
```

After editing anything under `src/vpsample/`, reinstall the package to rebuild
the extension:

```bash
uv sync --reinstall-package vpsample
```

Benchmark:
```bash
# Record a baseline once, then compare future runs against the latest baseline.
# Tune the fail threshold to the noise of your machine.
uv run pytest benchmarks --benchmark-autosave
uv run pytest benchmarks --benchmark-compare --benchmark-compare-fail=min:10%
```
