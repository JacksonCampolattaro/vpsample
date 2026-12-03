import math
import time

import pytest
import torch

from vpsample import voxel_subsample


def voxel_indices(pos, voxel_size):
    r"""Integer voxel coordinates used by the sampler (truncated toward zero)."""
    grid_size = 1.0 / float(torch.tensor(voxel_size, dtype=torch.float32))
    return (pos.double() * grid_size).to(torch.int64)


def voxel_cells(pos, voxel_size):
    return {tuple(cell) for cell in voxel_indices(pos, voxel_size).tolist()}


def first_point_per_cell(pos, voxel_size):
    first = {}
    for idx, cell in enumerate(voxel_indices(pos, voxel_size).tolist()):
        first.setdefault(tuple(cell), idx)
    return set(first.values())


def grid_cloud(cells_per_axis, points_per_cell):
    return torch.tensor(
        [
            [x + (k + 0.5) / points_per_cell, y + (k + 0.5) / points_per_cell, z + (k + 0.5) / points_per_cell]
            for x in range(cells_per_axis)
            for y in range(cells_per_axis)
            for z in range(cells_per_axis)
            for k in range(points_per_cell)
        ],
        dtype=torch.float32,
    )


def assert_valid_selection(pos, samples, voxel_size):
    assert samples.dtype == torch.int64
    assert samples.ndim == 1
    assert samples.device == pos.device
    assert len(samples) == len(torch.unique(samples))
    assert torch.all((samples >= 0) & (samples < len(pos)))
    cells = voxel_indices(pos, voxel_size)[samples].tolist()
    assert len({tuple(cell) for cell in cells}) == len(samples)


def test_subsampling_fully_occupied():
    num_cells = 4 ** 3
    voxel_size = 1 / math.cbrt(num_cells)

    # Generate a random dense point cloud
    pos = torch.rand(10_000, 3)

    # Sample it sparsely (ensuring that every cell will contain a particle)
    samples = voxel_subsample(pos, voxel_size)

    assert len(samples) == num_cells


def test_subsampling_random():
    torch.manual_seed(0)
    pos = torch.rand(10_000, 3)

    torch.manual_seed(123)
    samples_a = voxel_subsample(pos, 1 / 16)
    torch.manual_seed(123)
    samples_b = voxel_subsample(pos, 1 / 16)
    torch.manual_seed(456)
    samples_c = voxel_subsample(pos, 1 / 16)

    assert torch.equal(samples_a, samples_b)
    assert not torch.equal(samples_a, samples_c)


@pytest.mark.parametrize("pick", [0, 1])
def test_subsampling_deterministic(pick):
    torch.manual_seed(0)
    pos = torch.rand(10_000, 3)

    torch.manual_seed(1)
    samples_a = voxel_subsample(pos, 1 / 16, pick=pick)
    torch.manual_seed(2)
    samples_b = voxel_subsample(pos, 1 / 16, pick=pick)

    assert len(samples_a) == len(samples_b)
    assert torch.equal(samples_a, samples_b)


@pytest.mark.parametrize("pick", [None, 0, 1, 2, 10])
def test_subsampling_one_point_per_occupied_voxel(pick):
    torch.manual_seed(0)
    pos = torch.rand(5_000, 3)

    samples = voxel_subsample(pos, 1 / 16, pick=pick)

    assert len(samples) == len(voxel_cells(pos, 1 / 16))
    assert_valid_selection(pos, samples, 1 / 16)


def test_subsampling_pick_zero_selects_first_point_in_each_voxel():
    torch.manual_seed(0)
    pos = torch.rand(2_000, 3)

    samples = voxel_subsample(pos, 1 / 16, pick=0)

    assert set(samples.tolist()) == first_point_per_cell(pos, 1 / 16)


@pytest.mark.parametrize("pick", range(4))
def test_subsampling_pick_selects_nth_point_in_each_voxel(pick):
    points_per_cell = 4
    pos = grid_cloud(2, points_per_cell)

    samples = voxel_subsample(pos, 1.0, pick=pick)

    expected = {start + pick for start in range(0, len(pos), points_per_cell)}
    assert set(samples.tolist()) == expected


def test_subsampling_pick_beyond_cell_occupancy():
    points_per_cell = 4
    pos = grid_cloud(2, points_per_cell)

    samples = voxel_subsample(pos, 1.0, pick=points_per_cell + 5)

    assert len(samples) == 2 ** 3
    assert_valid_selection(pos, samples, 1.0)


def test_subsampling_cell_assignment_truncates_toward_zero():
    # Truncation puts -0.5 and +0.5 in the same cell; floor rounding would not.
    pos = torch.tensor(
        [
            [-1.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
            [0.5, 0.5, 0.5],
            [1.5, 0.5, 0.5],
        ],
        dtype=torch.float32,
    )

    samples = voxel_subsample(pos, 1.0, pick=0)

    assert set(samples.tolist()) == {0, 1, 3}


@pytest.mark.parametrize("pick", [None, 0, 2])
def test_subsampling_every_point_in_distinct_cell(pick):
    pos = grid_cloud(4, 1)

    samples = voxel_subsample(pos, 1.0, pick=pick)

    assert set(samples.tolist()) == set(range(len(pos)))


@pytest.mark.parametrize("pick", [None, 0, 1, 10])
def test_subsampling_all_points_in_one_cell(pick):
    pos = torch.full((100, 3), 0.5)

    samples = voxel_subsample(pos, 1.0, pick=pick)

    assert len(samples) == 1
    assert_valid_selection(pos, samples, 1.0)


@pytest.mark.parametrize("pick", [None, 0, 1])
def test_subsampling_empty_input(pick):
    pos = torch.empty((0, 3), dtype=torch.float32)

    samples = voxel_subsample(pos, 1.0, pick=pick)

    assert samples.dtype == torch.int64
    assert samples.shape == (0,)


def test_subsampling_single_point():
    pos = torch.tensor([[0.1, 0.2, 0.3]], dtype=torch.float32)

    assert voxel_subsample(pos, 1.0, pick=0).tolist() == [0]
    assert voxel_subsample(pos, 1.0).tolist() == [0]


@pytest.mark.parametrize("view", ["column_slice", "row_slice", "transpose"])
def test_subsampling_non_contiguous_input(view):
    torch.manual_seed(0)
    if view == "column_slice":
        pos = torch.rand(1_000, 6)[:, ::2]
    elif view == "row_slice":
        pos = torch.rand(2_000, 3)[::2]
    else:
        pos = torch.rand(3, 1_000).t()
    assert not pos.is_contiguous()

    samples = voxel_subsample(pos, 1 / 16, pick=0)
    expected = voxel_subsample(pos.contiguous(), 1 / 16, pick=0)

    assert torch.equal(samples, expected)
    assert_valid_selection(pos, samples, 1 / 16)


@pytest.mark.parametrize("pick", [None, 0])
def test_subsampling_does_not_modify_input(pick):
    torch.manual_seed(0)
    pos = torch.rand(1_000, 3)
    original = pos.clone()

    voxel_subsample(pos, 1 / 16, pick=pick)

    assert torch.equal(pos, original)


@pytest.mark.parametrize("hash_size", [0.001, 0.25, 2.0])
def test_subsampling_hash_size_does_not_change_deterministic_output(hash_size):
    torch.manual_seed(0)
    pos = torch.rand(2_000, 3)

    torch.manual_seed(7)
    expected = voxel_subsample(pos, 1 / 16, pick=0)
    torch.manual_seed(7)
    samples = voxel_subsample(pos, 1 / 16, hash_size=hash_size, pick=0)

    assert torch.equal(samples, expected)


@pytest.mark.parametrize("pick", [None, 0])
def test_subsampling_every_point_in_own_cell(pick):
    # Regression: cell storage was sized for the random sampler's 24-byte Cell, but the
    # deterministic sampler's Cell is 32 bytes, so dense clouds corrupted the heap.
    torch.manual_seed(0)
    pos = torch.rand(200_000, 3)
    samples = voxel_subsample(pos, 1 / 1_000_000, pick=pick)

    assert len(samples) == len(pos)
    assert len(torch.unique(samples)) == len(samples)


@pytest.mark.parametrize("pick", [None, 0])
def test_subsampling_oversubscribed_hash_table(pick):
    # Fewer buckets than points: collisions must chain, not overflow the cell storage.
    torch.manual_seed(0)
    pos = torch.rand(100_000, 3)
    voxel_size = 1 / 1_000_000
    samples = voxel_subsample(pos, voxel_size, hash_size=0.25, pick=pick)

    assert len(samples) == len(voxel_cells(pos, voxel_size))
    assert_valid_selection(pos, samples, voxel_size)


@pytest.mark.parametrize("n", [100, 1_000, 10_000])
@pytest.mark.parametrize("voxel_size", [1 / 2, 1 / 8, 1 / 32])
def test_subsampling_correctness(n: int, voxel_size: float):
    # Generate a random point cloud
    torch.manual_seed(0)
    pos = torch.rand(n, 3)

    # Apply sampling
    samples = voxel_subsample(pos, voxel_size, pick=0)

    num_voxels = (1 / voxel_size) ** 3
    assert len(samples) == len(voxel_cells(pos, voxel_size))
    assert len(samples) <= num_voxels
    assert_valid_selection(pos, samples, voxel_size)


@pytest.mark.parametrize(
    "pos",
    [
        torch.rand(10, 3, dtype=torch.float64),
        torch.rand(10, 3, dtype=torch.float16),
        torch.randint(0, 10, (10, 3)),
        torch.rand(10, 2),
        torch.rand(10, 4),
        torch.rand(10),
        torch.rand(10, 3, 1),
        torch.rand(0),
    ],
)
def test_subsampling_rejects_invalid_shape_or_dtype(pos):
    with pytest.raises((AssertionError, ValueError, RuntimeError)):
        voxel_subsample(pos, 1.0)


def test_subsampling_rejects_non_cpu_input():
    with pytest.raises((ValueError, RuntimeError)):
        voxel_subsample(torch.empty(10, 3, device="meta"), 1.0)


def test_subsampling_speed():
    pos = torch.rand(1_000_000, 3)
    start_time = time.time()
    samples = voxel_subsample(pos, 1 / 1_000)
    elapsed_time = time.time() - start_time
    assert len(samples) > 0
    print(f" ({elapsed_time:.02}s)")
    assert elapsed_time < 1.0


def test_operation_is_registered():
    assert hasattr(torch.ops.vpsample, "voxel_subsample")
    assert hasattr(torch.ops.vpsample, "voxel_subsample_deterministic")


def test_subsampling_generator_is_reproducible():
    torch.manual_seed(0)
    pos = torch.rand(100_000, 3)

    first = voxel_subsample(pos, 1 / 16, generator=torch.Generator().manual_seed(123))
    second = voxel_subsample(pos, 1 / 16, generator=torch.Generator().manual_seed(123))
    other = voxel_subsample(pos, 1 / 16, generator=torch.Generator().manual_seed(456))

    assert torch.equal(first, second)
    assert not torch.equal(first, other)


def test_subsampling_generator_is_used_for_pick_weights():
    torch.manual_seed(0)
    pos = torch.rand(1_000, 3)

    first = voxel_subsample(pos, 1 / 16, pick=10, generator=torch.Generator().manual_seed(123))
    second = voxel_subsample(pos, 1 / 16, pick=10, generator=torch.Generator().manual_seed(123))
    other = voxel_subsample(pos, 1 / 16, pick=10, generator=torch.Generator().manual_seed(456))

    assert torch.equal(first, second)
    assert not torch.equal(first, other)


def test_subsampling_generator_avoids_global_rng():
    torch.manual_seed(0)
    pos = torch.rand(100_000, 3)

    state = torch.random.get_rng_state()
    voxel_subsample(pos, 1 / 16, generator=torch.Generator().manual_seed(123))
    assert torch.equal(state, torch.random.get_rng_state())


def test_subsampling_pick_zero_avoids_global_rng():
    torch.manual_seed(0)
    pos = torch.rand(5_000, 3)

    state = torch.random.get_rng_state()
    voxel_subsample(pos, 1 / 16, pick=0)
    assert torch.equal(state, torch.random.get_rng_state())


def test_subsampling_does_not_support_autograd():
    pos = torch.rand(100, 3, requires_grad=True)

    samples = voxel_subsample(pos, 1 / 16)

    assert samples.dtype == torch.int64
    assert not samples.requires_grad
    with pytest.raises(RuntimeError):
        samples.sum().backward()


def test_subsampling_parallel_matches_serial_for_pick_zero():
    torch.manual_seed(0)
    pos = torch.rand(200_000, 3)
    previous_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        serial = voxel_subsample(pos, 1 / 16, pick=0)
        torch.set_num_threads(4)
        parallel = voxel_subsample(pos, 1 / 16, pick=0)
    finally:
        torch.set_num_threads(previous_threads)

    assert torch.equal(serial, parallel)


def test_subsampling_fake_tensor():
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    with FakeTensorMode(shape_env=ShapeEnv()):
        pos = torch.empty(100, 3, dtype=torch.float32)
        samples = voxel_subsample(pos, 1.0)

    assert samples.dtype == torch.int64
    assert samples.ndim == 1


def test_subsampling_torch_compile():
    torch._dynamo.config.capture_dynamic_output_shape_ops = True
    try:
        compiled = torch.compile(lambda pos: voxel_subsample(pos, 1 / 16, pick=0))
        torch.manual_seed(0)
        pos = torch.rand(20_000, 3)

        assert torch.equal(compiled(pos), voxel_subsample(pos, 1 / 16, pick=0))
    finally:
        torch._dynamo.config.capture_dynamic_output_shape_ops = False
        torch._dynamo.reset()


class _VoxelSubsampleModule(torch.nn.Module):
    def forward(self, pos):
        return voxel_subsample(pos, 1 / 16, pick=0)


def test_subsampling_torch_export_dynamic_shapes():
    torch._dynamo.config.capture_dynamic_output_shape_ops = True
    try:
        torch.manual_seed(0)
        pos = torch.rand(10_000, 3)
        exported = torch.export.export(
            _VoxelSubsampleModule(),
            (pos,),
            dynamic_shapes=({0: torch.export.Dim("n", min=1)},),
        )

        assert torch.equal(exported.module()(pos), voxel_subsample(pos, 1 / 16, pick=0))
    finally:
        torch._dynamo.config.capture_dynamic_output_shape_ops = False
