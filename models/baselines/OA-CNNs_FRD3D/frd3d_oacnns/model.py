"""
Standalone Pointcept OA-CNNs v1m1 backbone for FRD3D.

The network layers and adaptive aggregation follow the official Pointcept
implementation:
pointcept/models/oacnns/oacnns_v1m1_base.py

Pointcept uses torch_geometric only for voxel clustering and scatter
reductions in this backbone.  The two small helpers below implement the same
operations with native PyTorch so the validated shared Windows environment
does not need a second set of CUDA extension packages.
"""

from __future__ import annotations

from functools import partial

import spconv.pytorch as spconv
import torch
import torch.nn as nn
from timm.layers import trunc_normal_


@torch.no_grad()
def offset2batch(offset: torch.Tensor) -> torch.Tensor:
    counts = torch.diff(
        offset,
        prepend=torch.zeros(1, dtype=offset.dtype, device=offset.device),
    )
    return torch.arange(
        len(counts), dtype=torch.long, device=offset.device
    ).repeat_interleave(counts)


def cluster_grid(
    coord: torch.Tensor, size: int | float, batch: torch.Tensor
) -> torch.Tensor:
    """Return a compact cluster id for each (batch, floor(coord / size))."""
    grid = torch.div(coord, float(size), rounding_mode="floor").to(torch.long)
    keys = torch.cat((batch.to(torch.long).unsqueeze(1), grid), dim=1)
    _, inverse = torch.unique(keys, dim=0, sorted=True, return_inverse=True)
    return inverse


def scatter_sum(
    values: torch.Tensor, index: torch.Tensor, groups: int | None = None
) -> torch.Tensor:
    if groups is None:
        groups = int(index.max().item()) + 1 if index.numel() else 0
    output = values.new_zeros((groups,) + tuple(values.shape[1:]))
    output.index_add_(0, index, values)
    return output


def scatter_mean(values: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    groups = int(index.max().item()) + 1 if index.numel() else 0
    output = scatter_sum(values, index, groups)
    counts = values.new_zeros(groups)
    counts.index_add_(0, index, torch.ones_like(index, dtype=values.dtype))
    shape = (groups,) + (1,) * (values.ndim - 1)
    return output / counts.clamp_min_(1).reshape(shape)


class BasicBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        embed_channels,
        norm_fn=None,
        indice_key=None,
        depth=4,
        groups=None,
        grid_size=None,
        bias=False,
    ):
        super().__init__()
        assert embed_channels % groups == 0
        self.groups = groups
        self.embed_channels = embed_channels
        self.proj = nn.ModuleList()
        self.grid_size = grid_size
        self.weight = nn.ModuleList()
        self.local_weight = nn.ModuleList()
        self.proj.append(
            nn.Sequential(
                nn.Linear(embed_channels, embed_channels, bias=False),
                norm_fn(embed_channels),
                nn.ReLU(),
            )
        )
        for _ in range(depth - 1):
            self.proj.append(
                nn.Sequential(
                    nn.Linear(embed_channels, embed_channels, bias=False),
                    norm_fn(embed_channels),
                    nn.ReLU(),
                )
            )
            self.local_weight.append(
                nn.Sequential(
                    nn.Linear(embed_channels, embed_channels, bias=False),
                    norm_fn(embed_channels),
                    nn.ReLU(),
                )
            )
            self.weight.append(
                nn.Linear(embed_channels, embed_channels, bias=False)
            )

        self.adaptive = nn.Linear(embed_channels, depth - 1, bias=False)
        self.fuse = nn.Sequential(
            nn.Linear(embed_channels * 2, embed_channels, bias=False),
            norm_fn(embed_channels),
            nn.ReLU(),
        )
        self.voxel_block = spconv.SparseSequential(
            spconv.SubMConv3d(
                embed_channels,
                embed_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                indice_key=indice_key,
                bias=bias,
            ),
            norm_fn(embed_channels),
            nn.ReLU(),
            spconv.SubMConv3d(
                embed_channels,
                embed_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                indice_key=indice_key,
                bias=bias,
            ),
            norm_fn(embed_channels),
        )
        self.act = nn.ReLU()

    def forward(self, x, clusters):
        feat = x.features
        aggregated = []
        for index, cluster in enumerate(clusters):
            point_weight = self.local_weight[index](feat)
            point_weight = point_weight - scatter_mean(
                point_weight, cluster
            )[cluster]
            point_weight = self.weight[index](point_weight)
            point_weight = torch.exp(point_weight - point_weight.max())
            denominator = scatter_sum(point_weight, cluster)[cluster] + 1e-6
            point_weight = point_weight / denominator
            projected = self.proj[index](feat) * point_weight
            projected = scatter_sum(projected, cluster)[cluster]
            aggregated.append(projected)
        adaptive_weight = torch.softmax(self.adaptive(feat), dim=1)
        aggregated = torch.stack(aggregated, dim=1)
        aggregated = torch.einsum(
            "ln,lnc->lc", adaptive_weight, aggregated
        )
        feat = self.proj[-1](feat)
        feat = torch.cat((feat, aggregated), dim=1)
        feat = self.fuse(feat) + x.features
        residual = feat
        x = x.replace_feature(feat)
        x = self.voxel_block(x)
        return x.replace_feature(self.act(x.features + residual))


class DownBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        embed_channels,
        depth,
        sp_indice_key,
        point_grid_size,
        num_ref=16,
        groups=None,
        norm_fn=None,
        sub_indice_key=None,
    ):
        super().__init__()
        self.num_ref = num_ref
        self.depth = depth
        self.point_grid_size = point_grid_size
        self.down = spconv.SparseSequential(
            spconv.SparseConv3d(
                in_channels,
                embed_channels,
                kernel_size=2,
                stride=2,
                indice_key=sp_indice_key,
                bias=False,
            ),
            norm_fn(embed_channels),
            nn.ReLU(),
        )
        self.blocks = nn.ModuleList(
            [
                BasicBlock(
                    in_channels=embed_channels,
                    embed_channels=embed_channels,
                    depth=len(point_grid_size) + 1,
                    groups=groups,
                    grid_size=point_grid_size,
                    norm_fn=norm_fn,
                    indice_key=sub_indice_key,
                )
                for _ in range(depth)
            ]
        )

    def forward(self, x):
        x = self.down(x)
        coord = x.indices[:, 1:].float()
        batch = x.indices[:, 0].long()
        clusters = [
            cluster_grid(coord, size, batch)
            for size in self.point_grid_size
        ]
        for block in self.blocks:
            x = block(x, clusters)
        return x


class UpBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        skip_channels,
        embed_channels,
        depth,
        sp_indice_key,
        norm_fn=None,
        down_ratio=2,
        sub_indice_key=None,
    ):
        super().__init__()
        assert depth > 0
        self.up = spconv.SparseSequential(
            spconv.SparseInverseConv3d(
                in_channels,
                embed_channels,
                kernel_size=down_ratio,
                indice_key=sp_indice_key,
                bias=False,
            ),
            norm_fn(embed_channels),
            nn.ReLU(),
        )
        self.blocks = nn.ModuleList()
        self.fuse = nn.Sequential(
            nn.Linear(skip_channels + embed_channels, embed_channels),
            norm_fn(embed_channels),
            nn.ReLU(),
            nn.Linear(embed_channels, embed_channels),
            norm_fn(embed_channels),
            nn.ReLU(),
        )

    def forward(self, x, skip_x):
        x = self.up(x)
        return x.replace_feature(
            self.fuse(torch.cat((x.features, skip_x.features), dim=1))
            + x.features
        )


class OACNNs(nn.Module):
    """Official OA-CNNs v1m1 base architecture with configurable input/classes."""

    def __init__(
        self,
        in_channels=6,
        num_classes=6,
        embed_channels=64,
        enc_num_ref=(16, 16, 16, 16),
        enc_channels=(64, 64, 128, 256),
        groups=(4, 4, 8, 16),
        enc_depth=(3, 3, 9, 8),
        down_ratio=(2, 2, 2, 2),
        dec_channels=(256, 256, 256, 256),
        point_grid_size=(
            (8, 12, 16, 16),
            (6, 9, 12, 12),
            (4, 6, 8, 8),
            (3, 4, 6, 6),
        ),
        dec_depth=(2, 2, 2, 2),
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.num_stages = len(enc_channels)
        norm_fn = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)

        self.stem = spconv.SparseSequential(
            spconv.SubMConv3d(
                in_channels,
                embed_channels,
                kernel_size=3,
                padding=1,
                indice_key="stem",
                bias=False,
            ),
            norm_fn(embed_channels),
            nn.ReLU(),
            spconv.SubMConv3d(
                embed_channels,
                embed_channels,
                kernel_size=3,
                padding=1,
                indice_key="stem",
                bias=False,
            ),
            norm_fn(embed_channels),
            nn.ReLU(),
            spconv.SubMConv3d(
                embed_channels,
                embed_channels,
                kernel_size=3,
                padding=1,
                indice_key="stem",
                bias=False,
            ),
            norm_fn(embed_channels),
            nn.ReLU(),
        )

        self.encoder = nn.ModuleList()
        self.decoder = nn.ModuleList()
        for stage in range(self.num_stages):
            self.encoder.append(
                DownBlock(
                    in_channels=(
                        embed_channels
                        if stage == 0
                        else enc_channels[stage - 1]
                    ),
                    embed_channels=enc_channels[stage],
                    depth=enc_depth[stage],
                    norm_fn=norm_fn,
                    groups=groups[stage],
                    point_grid_size=point_grid_size[stage],
                    num_ref=enc_num_ref[stage],
                    sp_indice_key=f"spconv{stage}",
                    sub_indice_key=f"subm{stage + 1}",
                )
            )
            self.decoder.append(
                UpBlock(
                    in_channels=(
                        enc_channels[-1]
                        if stage == self.num_stages - 1
                        else dec_channels[stage + 1]
                    ),
                    skip_channels=(
                        embed_channels
                        if stage == 0
                        else enc_channels[stage - 1]
                    ),
                    embed_channels=dec_channels[stage],
                    depth=dec_depth[stage],
                    norm_fn=norm_fn,
                    sp_indice_key=f"spconv{stage}",
                    sub_indice_key=f"subm{stage}",
                )
            )

        self.final = spconv.SubMConv3d(
            dec_channels[0], num_classes, kernel_size=1
        )
        self.apply(self._init_weights)

    def forward(self, input_dict):
        discrete_coord = input_dict["grid_coord"]
        feat = input_dict["feat"]
        offset = input_dict["offset"]
        batch = offset2batch(offset)
        # OA-CNNs downsamples four times with kernel=stride=2 and padding=0.
        # FRD3D contains very thin/small border fragments.  A minimum shape of
        # 16 alone is insufficient when the last active coordinate lies on an
        # odd upper boundary: spconv may drop every active point at a deeper
        # stage.  Add one full four-stage stride as *empty upper halo* and
        # round the boundary to that stride.  Active coordinates/features are
        # unchanged; only the declared empty sparse canvas becomes larger.
        full_stride = 2**self.num_stages
        extent = torch.max(discrete_coord, dim=0).values.to(torch.long) + 1
        padded_extent = extent + full_stride
        sparse_shape = (
            torch.div(
                padded_extent + full_stride - 1,
                full_stride,
                rounding_mode="floor",
            )
            * full_stride
        ).tolist()
        x = spconv.SparseConvTensor(
            features=feat,
            indices=torch.cat(
                (batch.unsqueeze(-1), discrete_coord), dim=1
            )
            .int()
            .contiguous(),
            spatial_shape=sparse_shape,
            batch_size=int(batch[-1].item()) + 1,
        )

        x = self.stem(x)
        skips = [x]
        for encoder in self.encoder:
            x = encoder(x)
            skips.append(x)
        x = skips.pop()
        for stage in reversed(range(self.num_stages)):
            x = self.decoder[stage](x, skips.pop())
        return self.final(x).features

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, spconv.SubMConv3d):
            trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, nn.BatchNorm1d):
            nn.init.constant_(module.bias, 0)
            nn.init.constant_(module.weight, 1.0)
