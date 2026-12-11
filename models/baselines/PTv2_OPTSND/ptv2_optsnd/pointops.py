from __future__ import annotations

import sys
from pathlib import Path

import torch


_BINARY_DIR = Path(__file__).resolve().parents[1] / "libs" / "pointops"
if str(_BINARY_DIR) not in sys.path:
    sys.path.insert(0, str(_BINARY_DIR))

try:
    import pointops_cuda
except ImportError as error:
    raise ImportError(
        f"Unable to load the exact CUDA KNN operator from {_BINARY_DIR}. "
        "Use this project's Python 3.12 / PyTorch 2.7.1 environment."
    ) from error


class _KNNQuery(torch.autograd.Function):
    @staticmethod
    def forward(ctx, nsample, xyz, offset, new_xyz=None, new_offset=None):
        del ctx
        if new_xyz is None:
            new_xyz = xyz
        if new_offset is None:
            new_offset = offset
        xyz = xyz.contiguous().float()
        new_xyz = new_xyz.contiguous().float()
        offset = offset.contiguous().int()
        new_offset = new_offset.contiguous().int()
        point_count = int(new_xyz.shape[0])
        index = torch.zeros(
            (point_count, int(nsample)),
            dtype=torch.int32,
            device=xyz.device,
        )
        distance2 = torch.zeros(
            (point_count, int(nsample)),
            dtype=torch.float32,
            device=xyz.device,
        )
        pointops_cuda.knnquery_cuda(
            point_count,
            int(nsample),
            xyz,
            new_xyz,
            offset,
            new_offset,
            index,
            distance2,
        )
        return index, torch.sqrt(distance2.clamp_min_(0.0))


knn_query = _KNNQuery.apply


def grouping(index, feature, xyz, new_xyz=None, with_xyz=False):
    if new_xyz is None:
        new_xyz = xyz
    point_count, neighbour_count = index.shape
    channels = feature.shape[1]
    safe_index = index.to(dtype=torch.long).clamp_min(0)
    grouped_feature = feature[safe_index.reshape(-1)].reshape(
        point_count, neighbour_count, channels
    )
    if not with_xyz:
        return grouped_feature
    grouped_xyz = xyz[safe_index.reshape(-1)].reshape(
        point_count, neighbour_count, 3
    )
    grouped_xyz = grouped_xyz - new_xyz.unsqueeze(1)
    valid = (index >= 0).unsqueeze(-1).to(grouped_xyz.dtype)
    return torch.cat([grouped_xyz * valid, grouped_feature * valid], dim=-1)


def interpolation(xyz, new_xyz, feature, offset, new_offset, k=3):
    index, distance = knn_query(k, xyz, offset, new_xyz, new_offset)
    reciprocal = 1.0 / (distance + 1e-8)
    weight = reciprocal / reciprocal.sum(dim=1, keepdim=True)
    gathered = feature[index.to(dtype=torch.long)]
    return (gathered * weight.unsqueeze(-1)).sum(dim=1)
