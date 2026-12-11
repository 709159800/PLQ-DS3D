"""Small PyTorch-native replacements for optional Pointcept/PyG helpers."""

from __future__ import annotations

import torch


class EasyDict(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


def offset2batch(offset: torch.Tensor) -> torch.Tensor:
    lengths = torch.diff(
        offset,
        prepend=torch.zeros(1, dtype=offset.dtype, device=offset.device),
    )
    return torch.arange(
        len(lengths), dtype=torch.long, device=offset.device
    ).repeat_interleave(lengths)


def batch2offset(batch: torch.Tensor) -> torch.Tensor:
    if batch.numel() == 0:
        return torch.zeros(0, dtype=torch.long, device=batch.device)
    counts = torch.bincount(batch.long())
    return torch.cumsum(counts, dim=0)


def segment_csr(
    source: torch.Tensor, pointers: torch.Tensor, reduce: str
) -> torch.Tensor:
    """Subset of torch_scatter.segment_csr used by KPConvX."""
    counts = pointers[1:] - pointers[:-1]
    groups = torch.arange(
        len(counts), dtype=torch.long, device=source.device
    ).repeat_interleave(counts)
    shape = (len(counts),) + tuple(source.shape[1:])
    expanded_groups = groups.view(
        (-1,) + (1,) * (source.ndim - 1)
    ).expand_as(source)
    if reduce in ("sum", "mean"):
        result = torch.zeros(shape, dtype=source.dtype, device=source.device)
        result.scatter_add_(0, expanded_groups, source)
        if reduce == "mean":
            divisor = counts.clamp_min(1).to(source.dtype)
            divisor = divisor.view((-1,) + (1,) * (source.ndim - 1))
            result = result / divisor
        return result
    if reduce in ("max", "min"):
        if source.dtype.is_floating_point:
            initial = -torch.inf if reduce == "max" else torch.inf
        else:
            info = torch.iinfo(source.dtype)
            initial = info.min if reduce == "max" else info.max
        result = torch.full(
            shape, initial, dtype=source.dtype, device=source.device
        )
        result.scatter_reduce_(
            0,
            expanded_groups,
            source,
            reduce="amax" if reduce == "max" else "amin",
            include_self=True,
        )
        return result
    raise ValueError(f"Unsupported segment reduction: {reduce}")


def voxel_grid(
    pos: torch.Tensor,
    size: float,
    batch: torch.Tensor,
    start: int | float = 0,
) -> torch.Tensor:
    del start
    grid = torch.floor(pos / float(size)).to(torch.int64)
    keys = torch.cat((batch.long().unsqueeze(1), grid), dim=1)
    _, inverse = torch.unique(keys, dim=0, sorted=True, return_inverse=True)
    return inverse
