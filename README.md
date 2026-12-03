# torch-voxel-subsample
A small library for fast voxel subsampling of point-clouds. Adapted from [DeLA's approach](https://github.com/Matrix-ASC/DeLA_v2/blob/main/utils/cutils/srcs/grid_subsampling.cpp).

## Installation

`vpsample` requires Python 3.12+, PyTorch 2.5.1+, and a C++ compiler. The
extension is built at install time, so no compiler is needed at import time.

The extension must be built against the same PyTorch version used at runtime.
When installing from a git checkout, pass `--no-build-isolation` so the build
sees your installed torch; this repository sets `no-build-isolation` for uv,
so `uv sync` already does this.

## PyTorch integration

The kernels are registered as `torch.ops.vpsample.voxel_subsample` and
`torch.ops.vpsample.voxel_subsample_deterministic`. The public wrapper also
accepts an optional `generator=` for reproducible random selection; `pick=0`
does not consume the generator or the global RNG.

The result is an `int64` tensor of indices, so the operation is not
differentiable. A fake implementation is registered for `torch.compile` and
`torch.export`; because the output length is data-dependent, enable
`torch._dynamo.config.capture_dynamic_output_shape_ops` when compiling.

On Linux the extension is built with OpenMP, and large point clouds are
processed with `at::parallel_for`. The `pick > 0` deterministic path remains
serial because it selects points by their global per-voxel order.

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
