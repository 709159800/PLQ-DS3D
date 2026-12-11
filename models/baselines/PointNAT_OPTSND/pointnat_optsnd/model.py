from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_SOURCE = PROJECT_ROOT / "official_source"
if str(OFFICIAL_SOURCE) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_SOURCE))

from openpoints.models.backbone.PointNAT import (  # noqa: E402
    PointNATDecoder,
    PointNATEncoder,
)


class AttrDict(dict):
    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as error:
            raise AttributeError(key) from error

    def __setattr__(self, key, value):
        self[key] = value

    def __deepcopy__(self, memo):
        result = AttrDict()
        memo[id(self)] = result
        for key, value in self.items():
            result[copy.deepcopy(key, memo)] = copy.deepcopy(value, memo)
        return result


class PointNATSemanticSeg(nn.Module):
    """Official PointNAT encoder/decoder with a six-class semantic head."""

    def __init__(self, num_classes: int = 6, in_channels: int = 4):
        super().__init__()
        encoder_args = dict(
            in_channels=in_channels,
            width=64,
            blocks=[1, 2, 2, 6, 2],
            strides=[1, 4, 4, 4, 4],
            sa_layers=1,
            sa_use_res=False,
            expansion=1,
            radius=0.1,
            nsample=32,
            aggr_args=AttrDict(feature_type="dp_fj", reduction="max"),
            group_args=AttrDict(NAME="knn", normalize_dp=True),
            conv_args=AttrDict(order="conv-norm-act"),
            act_args=AttrDict(act="relu"),
            norm_args=AttrDict(norm="bn"),
        )
        self.encoder = PointNATEncoder(**encoder_args)
        self.decoder = PointNATDecoder(
            encoder_channel_list=self.encoder.channel_list,
            in_channels=in_channels,
        )
        channels = self.decoder.out_channels
        self.head = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Conv1d(channels, num_classes, kernel_size=1),
        )

    def forward(self, pos: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        positions, encoded = self.encoder.forward_seg_feat(pos, features)
        decoded = self.decoder(positions, encoded).squeeze(-1)
        return self.head(decoded)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())
