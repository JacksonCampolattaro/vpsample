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


def random_cloud(n, voxel_size):
    return torch.rand(n, 3)


def ordered_cloud(n, voxel_size, points_per_voxel=8):
    """Spatially ordered cloud: consecutive points share a voxel, like a scan."""
    centers = torch.rand(n // points_per_voxel, 3)
    jitter = (torch.rand(n // points_per_voxel, points_per_voxel, 3) - 0.5) * (0.4 * voxel_size)
    return (centers[:, None, :] + jitter).reshape(-1, 3)


# (builder, points, voxel size, hash_size): large voxels exercise collision
# chains, tiny voxels put every point in its own cell, a small hash_size
# oversubscribes the table, and ordered clouds cover spatially coherent input.
SCENARIOS = [
    pytest.param((random_cloud, 10_000, 1 / 10, 1.0), id="10k-dense"),
    pytest.param((random_cloud, 100_000, 1 / 100, 1.0), id="100k-mid"),
    pytest.param((random_cloud, 1_000_000, 1 / 1_000, 1.0), id="1m-mid"),
    pytest.param((random_cloud, 1_000_000, 1 / 1_000_000, 1.0), id="1m-sparse"),
    pytest.param((random_cloud, 100_000, 1 / 1_000_000, 0.25), id="100k-oversubscribed"),
    pytest.param((ordered_cloud, 100_000, 1 / 100, 1.0), id="100k-ordered"),
    pytest.param((ordered_cloud, 1_000_000, 1 / 100, 1.0), id="1m-ordered"),
]


@pytest.fixture(params=SCENARIOS)
def cloud(request):
    build, n, voxel_size, hash_size = request.param
    torch.manual_seed(0)
    return build(n, voxel_size), voxel_size, hash_size


@pytest.mark.parametrize("pick", [None, 0, 3], ids=["random", "deterministic", "pick3"])
def test_subsample(benchmark, cloud, pick):
    pos, voxel_size, hash_size = cloud

    benchmark.pedantic(
        lambda: voxel_subsample(pos, voxel_size, hash_size=hash_size, pick=pick),
        rounds=ROUNDS,
        iterations=1,
    )
