import torch
from torch import Tensor

from . import _C as _C  # noqa: F401  (loads the TORCH_LIBRARY registrations)

__all__ = ["voxel_subsample"]


def _fake_output(pos: Tensor) -> Tensor:
    # The number of occupied voxels depends on the input values, so its size is
    # an unbacked symbol. torch.compile needs
    # torch._dynamo.config.capture_dynamic_output_shape_ops = True.
    return pos.new_empty((torch.library.get_ctx().new_dynamic_size(),), dtype=torch.int64)


@torch.library.register_fake("vpsample::voxel_subsample")
def _voxel_subsample_fake(pos, voxel_size, hash_size=1.0, *, generator=None):
    return _fake_output(pos)


@torch.library.register_fake("vpsample::voxel_subsample_deterministic")
def _voxel_subsample_deterministic_fake(pos, voxel_size, hash_size=1.0, pick=0, *, generator=None):
    return _fake_output(pos)


def voxel_subsample(
    pos: Tensor,
    voxel_size: float,
    hash_size: float = 1.0,
    pick: int | None = None,
    *,
    generator: torch.Generator | None = None,
) -> Tensor:
    r"""Select at most one point per occupied voxel.

    This operation is not differentiable: the result contains indices into
    ``pos``, so no gradient is propagated to the input.

    Args:
        pos: ``(N, 3)`` float32 CPU point positions.
        voxel_size: Edge length of each voxel.
        hash_size: Hash table size as a multiple of ``N``; affects performance and output
            ordering, but not which voxels are selected.
        pick: If given, select the ``pick``-th point in each voxel (``0`` is the first)
            instead of a random point. With ``pick=k > 0``, voxels with at least
            ``k + 1`` points contribute their ``(k + 1)``-th point; sparser voxels
            contribute a point chosen by random weight.
        generator: Random number generator used for random selection. Defaults to
            the global CPU generator.

    Returns:
        Indices into ``pos``, ordered by hash insertion rather than input order.
        An empty input returns an empty tensor.

    Notes:
        ``pick=0`` does not consume the random generator. To use this operation
        inside ``torch.compile``, enable
        ``torch._dynamo.config.capture_dynamic_output_shape_ops`` because the
        output length is data-dependent.
    """
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"pos must have shape (N, 3), got {tuple(pos.shape)}")
    if pos.dtype != torch.float32:
        raise ValueError(f"pos must have dtype float32, got {pos.dtype}")
    if not pos.is_contiguous():
        pos = pos.contiguous()

    if pick is None:
        return torch.ops.vpsample.voxel_subsample(pos, voxel_size, hash_size, generator=generator)
    return torch.ops.vpsample.voxel_subsample_deterministic(
        pos, voxel_size, hash_size, pick, generator=generator
    )
