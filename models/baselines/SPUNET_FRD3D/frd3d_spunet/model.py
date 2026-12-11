"""
Pointcept SparseUNet Driven by SpConv (SpUNet-v1m1).

This standalone copy preserves the official Pointcept v1m1 segmentation
architecture while avoiding imports of unrelated optional Pointcept backbones.
Upstream source:
pointcept/models/sparse_unet/spconv_unet_v1m1_base.py
"""

from __future__ import annotations

from collections import OrderedDict
from functools import partial

import spconv.pytorch as spconv
import torch
import torch.nn as nn
from timm.layers import trunc_normal_


@torch.no_grad()
def offset2batch(offset: torch.Tensor) -> torch.Tensor:
    bincount = torch.diff(
        offset, prepend=torch.tensor([0], device=offset.device, dtype=torch.long)
    )
    return torch.arange(
        len(bincount), device=offset.device, dtype=torch.long
    ).repeat_interleave(bincount)


class BasicBlock(spconv.SparseModule):
    expansion = 1

    def __init__(
        self,
        in_channels,
        embed_channels,
        stride=1,
        norm_fn=None,
        indice_key=None,
        bias=False,
    ):
        super().__init__()
        assert norm_fn is not None
        if in_channels == embed_channels:
            self.proj = spconv.SparseSequential(nn.Identity())
        else:
            self.proj = spconv.SparseSequential(
                spconv.SubMConv3d(
                    in_channels, embed_channels, kernel_size=1, bias=False
                ),
                norm_fn(embed_channels),
            )
        self.conv1 = spconv.SubMConv3d(
            in_channels,
            embed_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=bias,
            indice_key=indice_key,
        )
        self.bn1 = norm_fn(embed_channels)
        self.relu = nn.ReLU()
        self.conv2 = spconv.SubMConv3d(
            embed_channels,
            embed_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=bias,
            indice_key=indice_key,
        )
        self.bn2 = norm_fn(embed_channels)

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = out.replace_feature(self.relu(self.bn1(out.features)))
        out = self.conv2(out)
        out = out.replace_feature(self.bn2(out.features))
        out = out.replace_feature(out.features + self.proj(residual).features)
        return out.replace_feature(self.relu(out.features))


class SpUNetBase(nn.Module):
    """Official Pointcept SpUNet-v1m1 segmentation backbone."""

    def __init__(
        self,
        in_channels=3,
        num_classes=6,
        base_channels=32,
        channels=(32, 64, 128, 256, 256, 128, 96, 96),
        layers=(2, 3, 4, 6, 2, 2, 2, 2),
    ):
        super().__init__()
        assert len(layers) % 2 == 0 and len(layers) == len(channels)
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.num_stages = len(layers) // 2
        norm_fn = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)

        self.conv_input = spconv.SparseSequential(
            spconv.SubMConv3d(
                in_channels,
                base_channels,
                kernel_size=5,
                padding=1,
                bias=False,
                indice_key="stem",
            ),
            norm_fn(base_channels),
            nn.ReLU(),
        )
        enc_channels = base_channels
        dec_channels = channels[-1]
        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        self.enc = nn.ModuleList()
        self.dec = nn.ModuleList()

        for stage in range(self.num_stages):
            self.down.append(
                spconv.SparseSequential(
                    spconv.SparseConv3d(
                        enc_channels,
                        channels[stage],
                        kernel_size=2,
                        stride=2,
                        bias=False,
                        indice_key=f"spconv{stage + 1}",
                    ),
                    norm_fn(channels[stage]),
                    nn.ReLU(),
                )
            )
            self.enc.append(
                spconv.SparseSequential(
                    OrderedDict(
                        (
                            f"block{index}",
                            BasicBlock(
                                channels[stage],
                                channels[stage],
                                norm_fn=norm_fn,
                                indice_key=f"subm{stage + 1}",
                            ),
                        )
                        for index in range(layers[stage])
                    )
                )
            )
            self.up.append(
                spconv.SparseSequential(
                    spconv.SparseInverseConv3d(
                        channels[len(channels) - stage - 2],
                        dec_channels,
                        kernel_size=2,
                        bias=False,
                        indice_key=f"spconv{stage + 1}",
                    ),
                    norm_fn(dec_channels),
                    nn.ReLU(),
                )
            )
            blocks = []
            for index in range(layers[len(channels) - stage - 1]):
                block_in = dec_channels + enc_channels if index == 0 else dec_channels
                blocks.append(
                    (
                        f"block{index}",
                        BasicBlock(
                            block_in,
                            dec_channels,
                            norm_fn=norm_fn,
                            indice_key=f"subm{stage}",
                        ),
                    )
                )
            self.dec.append(spconv.SparseSequential(OrderedDict(blocks)))
            enc_channels = channels[stage]
            dec_channels = channels[len(channels) - stage - 2]

        self.final = spconv.SubMConv3d(
            channels[-1], num_classes, kernel_size=1, padding=1, bias=True
        )
        self.apply(self._init_weights)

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

    def forward(self, input_dict):
        grid_coord = input_dict["grid_coord"]
        feat = input_dict["feat"]
        offset = input_dict["offset"]
        batch = offset2batch(offset)
        sparse_shape = torch.add(torch.max(grid_coord, dim=0).values, 96).tolist()
        x = spconv.SparseConvTensor(
            features=feat,
            indices=torch.cat(
                [batch.unsqueeze(-1).int(), grid_coord.int()], dim=1
            ).contiguous(),
            spatial_shape=sparse_shape,
            batch_size=batch[-1].item() + 1,
        )
        x = self.conv_input(x)
        skips = [x]
        for stage in range(self.num_stages):
            x = self.down[stage](x)
            x = self.enc[stage](x)
            skips.append(x)
        x = skips.pop()
        for stage in reversed(range(self.num_stages)):
            x = self.up[stage](x)
            skip = skips.pop()
            x = x.replace_feature(torch.cat((x.features, skip.features), dim=1))
            x = self.dec[stage](x)
        return self.final(x).features
