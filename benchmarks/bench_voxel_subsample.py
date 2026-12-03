"""Performance benchmarks for voxel subsampling.

Excluded from the default test suite; run them explicitly:

    uv run pytest benchmarks

Detect a regression against a saved baseline (tune the threshold to your
machine's noise):

    uv run pytest benchmarks --benchmark-autosave
    uv run pytest benchmarks --benchmark-compare --benchmark-compare-fail=min:10%
"""

import pytest
import torch

from vpsample import voxel_subsample

ROUNDS = 20

# (points, voxel size, hash_size): large voxels exercise collision chains, tiny
# voxels put every point in its own cell, and a small hash_size oversubscribes
# the table.
SCENARIOS = [
    pytest.param((10_000, 1 / 10, 1.0), id="10k-dense"),
    pytest.param((100_000, 1 / 100, 1.0), id="100k-mid"),
    pytest.param((1_000_000, 1 / 1_000, 1.0), id="1m-mid"),
    pytest.param((1_000_000, 1 / 1_000_000, 1.0), id="1m-sparse"),
    pytest.param((100_000, 1 / 1_000_000, 0.25), id="100k-oversubscribed"),
]


@pytest.fixture(params=SCENARIOS)
def cloud(request):
    n, voxel_size, hash_size = request.param
    torch.manual_seed(0)
    return torch.rand(n, 3), voxel_size, hash_size


@pytest.mark.parametrize("pick", [None, 0], ids=["random", "deterministic"])
def test_subsample(benchmark, cloud, pick):
    pos, voxel_size, hash_size = cloud

    benchmark.pedantic(
        lambda: voxel_subsample(pos, voxel_size, hash_size=hash_size, pick=pick),
        rounds=ROUNDS,
        iterations=1,
    )
