from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree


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


def _ckdtree_knn(nsample, xyz, offset, new_xyz=None, new_offset=None):
    if new_xyz is None:
        new_xyz = xyz
    if new_offset is None:
        new_offset = offset
    source_cpu = xyz.detach().float().cpu().numpy()
    query_cpu = new_xyz.detach().float().cpu().numpy()
    source_offset = offset.detach().cpu().numpy().astype(np.int64, copy=False)
    query_offset = new_offset.detach().cpu().numpy().astype(np.int64, copy=False)
    index_parts = []
    distance_parts = []
    source_start = 0
    query_start = 0
    for source_end, query_end in zip(source_offset, query_offset):
        source = source_cpu[source_start:source_end]
        query = query_cpu[query_start:query_end]
        neighbour_count = min(int(nsample), len(source))
        tree = cKDTree(source)
        distance, index = tree.query(query, k=neighbour_count, workers=-1)
        if neighbour_count == 1:
            distance = distance[:, None]
            index = index[:, None]
        if neighbour_count < int(nsample):
            pad = int(nsample) - neighbour_count
            distance = np.concatenate(
                [distance, np.repeat(distance[:, -1:], pad, axis=1)], axis=1
            )
            index = np.concatenate(
                [index, np.repeat(index[:, -1:], pad, axis=1)], axis=1
            )
        index_parts.append(index.astype(np.int64, copy=False) + source_start)
        distance_parts.append(distance.astype(np.float32, copy=False))
        source_start = int(source_end)
        query_start = int(query_end)
    index = torch.from_numpy(np.concatenate(index_parts, axis=0)).to(
        device=xyz.device, dtype=torch.int32
    )
    distance = torch.from_numpy(np.concatenate(distance_parts, axis=0)).to(
        device=xyz.device, dtype=torch.float32
    )
    return index, distance


def knn_query(nsample, xyz, offset, new_xyz=None, new_offset=None):
    """Exact KNN: cKDTree for large sets, official CUDA scan for small sets."""
    query = xyz if new_xyz is None else new_xyz
    if max(int(xyz.shape[0]), int(query.shape[0])) >= 8192:
        return _ckdtree_knn(nsample, xyz, offset, new_xyz, new_offset)
    return _KNNQuery.apply(nsample, xyz, offset, new_xyz, new_offset)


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
