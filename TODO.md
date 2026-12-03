# TODO

Remove items from here when completed.

## PyTorch integration

- Register the operation with `TORCH_LIBRARY` / `TORCH_LIBRARY_IMPL(..., CPU, ...)`, or wrap it in `torch.library.custom_op`.
- Add a fake/meta implementation so `torch.compile` and `torch.export` work; the output length is data-dependent, so use dynamic-shape support.
- Decide and document autograd behavior (the output is indices, so it is probably non-differentiable).
- Add an optional `generator=` parameter backed by `at::Generator` instead of always consuming the global torch RNG.
- Release the GIL around the long C++ computation (`py::call_guard<py::gil_scoped_release>` or equivalent).
- Consider `at::parallel_for` for the point loop instead of a serial loop.

## Randomness and determinism

- Rename or clearly document the “deterministic” variant: `pick=0` is deterministic, but `pick > 0` still uses random weights and the global RNG.
- Make the deterministic path independent of global RNG state when requested, or document that callers must set `torch.manual_seed`.
- Document `pick` semantics, including the current off-by-one behavior (`pick=0` selects the first point, `pick=k` selects the `(k+1)`th).

## Python API and validation

- Replace `assert` in `src/vpsample/__init__.py` with `ValueError`/`TORCH_CHECK`-style validation that survives `python -O`.
- Use `m.doc()` / `py::arg(...)` in the C++ module so keyword names and help text are available.
- Hide internal names (`imp`, `src_dir`, `torch`, `Tensor`, `cpp_extension`) behind underscores and `__all__`.
- Add tests for invalid dtype/shape/device/stride, empty input, `pick >` cell count, `hash_size` edge cases, and `torch.set_default_device`.

## Code organization

- Deduplicate `Cell`/`SlowHash`/key computation across `voxel_subsample.h` and `voxel_subsample_deterministic.h`; the existing heap-corruption regression is a symptom of this duplication.
- Move implementation out of header-only files so torch headers are not recompiled at import time.
- Keep the `Cell`-size regression test and add coverage for both samplers sharing the same storage code.
