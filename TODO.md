# TODO

Remove items from here when completed.

## PyTorch integration

- Register the operation with `TORCH_LIBRARY` / `TORCH_LIBRARY_IMPL(..., CPU, ...)`, or wrap it in `torch.library.custom_op`.
- Add a fake/meta implementation so `torch.compile` and `torch.export` work; the output length is data-dependent, so use dynamic-shape support.
- Decide and document autograd behavior (the output is indices, so it is probably non-differentiable).
- Add an optional `generator=` parameter backed by `at::Generator` instead of always consuming the global torch RNG.
- Release the GIL around the long C++ computation (`py::call_guard<py::gil_scoped_release>` or equivalent).
- Consider `at::parallel_for` for the point loop instead of a serial loop.

## C++ API and memory safety

- Move the hash table and scratch allocation entirely into C++; remove `hash_table` from the bound function signature.
- Replace the `int64` tensor reinterpreted as `Cell**` with a properly typed internal container (`std::vector<Cell*>`, an arena, etc.).
- Take `const torch::Tensor&` for input tensors; avoid non-const lvalue references for scratch/output handles.
- Add `TORCH_CHECK` validation in C++ for dtype (`float32`), shape (`N x 3`), contiguity, CPU device, positive finite `voxel_size`/`hash_size`, and capacity.
- If a tensor-backed table remains, check that it is CPU, contiguous, and correctly sized, and zero it inside C++.
- Ensure the table cannot retain dangling `Cell*` pointers after the call returns.
- Write indices through `int64_t*` rather than a `uint64_t*` alias, and consider whether the internal `uint32_t` index limits point counts to 2^32.
- Define and document the output ordering (currently hash insertion order).

## Randomness and determinism

- Rename or clearly document the “deterministic” variant: `pick=0` is deterministic, but `pick > 0` still uses random weights and the global RNG.
- Make the deterministic path independent of global RNG state when requested, or document that callers must set `torch.manual_seed`.
- Document `pick` semantics, including the current off-by-one behavior (`pick=0` selects the first point, `pick=k` selects the `(k+1)`th).

## Python API and validation

- Replace `assert` in `src/vpsample/__init__.py` with `ValueError`/`TORCH_CHECK`-style validation that survives `python -O`.
- Replace the incomplete `pos.stride(0) != 3` check with `pos.is_contiguous()`.
- Fix the annotation `pick: int = None` to `pick: int | None = None`.
- Allocate the table explicitly on CPU (or `pos.device`) so `torch.set_default_device("cuda")` cannot put it on the wrong device.
- Add docstrings to the public function, and use `m.doc()` / `py::arg(...)` in the C++ module so keyword names and help text are available.
- Hide internal names (`imp`, `src_dir`, `torch`, `Tensor`, `cpp_extension`) behind underscores and `__all__`.
- Rename `hash_size` to something clearer such as `table_scale`/`load_factor`, or document that it is a multiplier rather than a table size.
- Investigate removing `next_prime` from the Python wrapper; the current multiply-shift hash does not appear to require a prime table size. Move sizing into C++ if it stays.
- Document the return value (indices into `pos`), empty-input behavior, and the fact that output order is unspecified.
- Add tests for invalid dtype/shape/device/stride, empty input, table reuse, `pick >` cell count, `hash_size` edge cases, and `torch.set_default_device`.

## Code organization

- Deduplicate `Cell`/`SlowHash`/key computation across `voxel_subsample.h` and `voxel_subsample_deterministic.h`; the existing heap-corruption regression is a symptom of this duplication.
- Move implementation out of header-only files so torch headers are not recompiled at import time.
- Keep the `Cell`-size regression test and add coverage for both samplers sharing the same storage code.
