import torch
from torch import Tensor

from . import _C

__all__ = ["voxel_subsample"]


def voxel_subsample(pos: Tensor, voxel_size: float, hash_size: float = 1.0, pick: int | None = None) -> Tensor:
    r"""Select at most one point per occupied voxel.

    Args:
        pos: ``(N, 3)`` float32 CPU point positions.
        voxel_size: Edge length of each voxel.
        hash_size: Hash table size as a multiple of ``N``; affects performance and output
            ordering, but not which voxels are selected.
        pick: If given, select the ``pick``-th point in each voxel (``0`` is the first)
            instead of a random point.

    Returns:
        Indices into ``pos``, ordered by hash insertion rather than input order.
        An empty input returns an empty tensor.
    """
    assert pos.ndim == 2 and pos.shape[1] == 3 and pos.dtype == torch.float
    if not pos.is_contiguous():
        pos = pos.contiguous()

    if pick is None:
        return _C.voxel_subsample(pos, voxel_size, hash_size)
    return _C.voxel_subsample_deterministic(pos, voxel_size, hash_size, pick)
