"""Semantic-only OneFormer3D adaptation for the binary CPS3D-Seg benchmark.

The sparse U-Net and query decoder follow the official implementation.  The
MMDetection3D registry and instance/panoptic branches are intentionally
removed because CPS3D-Seg provides semantic labels only.
"""

from __future__ import annotations

import functools
from collections import OrderedDict
from typing import Dict, List, Optional

import spconv.pytorch as spconv
import torch
import torch.nn as nn
import torch.nn.functional as F
from spconv.pytorch.modules import SparseModule


class ResidualBlock(SparseModule):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        norm_fn=functools.partial(nn.BatchNorm1d, eps=1e-4, momentum=0.1),
        indice_key: Optional[str] = None,
        normalize_before: bool = True,
    ) -> None:
        super().__init__()
        if in_channels == out_channels:
            self.i_branch = spconv.SparseSequential(nn.Identity())
        else:
            self.i_branch = spconv.SparseSequential(
                spconv.SubMConv3d(in_channels, out_channels, kernel_size=1, bias=False)
            )
        if normalize_before:
            self.conv_branch = spconv.SparseSequential(
                norm_fn(in_channels),
                nn.ReLU(),
                spconv.SubMConv3d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    padding=1,
                    bias=False,
                    indice_key=indice_key,
                ),
                norm_fn(out_channels),
                nn.ReLU(),
                spconv.SubMConv3d(
                    out_channels,
                    out_channels,
                    kernel_size=3,
                    padding=1,
                    bias=False,
                    indice_key=indice_key,
                ),
            )
        else:
            self.conv_branch = spconv.SparseSequential(
                spconv.SubMConv3d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    padding=1,
                    bias=False,
                    indice_key=indice_key,
                ),
                norm_fn(out_channels),
                nn.ReLU(),
                spconv.SubMConv3d(
                    out_channels,
                    out_channels,
                    kernel_size=3,
                    padding=1,
                    bias=False,
                    indice_key=indice_key,
                ),
                norm_fn(out_channels),
                nn.ReLU(),
            )

    def forward(self, inputs: spconv.SparseConvTensor) -> spconv.SparseConvTensor:
        identity = spconv.SparseConvTensor(
            inputs.features, inputs.indices, inputs.spatial_shape, inputs.batch_size
        )
        output = self.conv_branch(inputs)
        return output.replace_feature(output.features + self.i_branch(identity).features)


class SpConvUNet(nn.Module):
    """Official OneFormer3D/S3DIS sparse U-Net."""

    def __init__(
        self,
        num_planes: List[int],
        norm_fn=functools.partial(nn.BatchNorm1d, eps=1e-4, momentum=0.1),
        block_reps: int = 2,
        block=ResidualBlock,
        indice_key_id: int = 1,
        normalize_before: bool = True,
        return_blocks: bool = False,
    ) -> None:
        super().__init__()
        self.return_blocks = return_blocks
        self.num_planes = num_planes
        blocks = OrderedDict(
            (
                f"block{i}",
                block(
                    num_planes[0],
                    num_planes[0],
                    norm_fn,
                    normalize_before=normalize_before,
                    indice_key=f"subm{indice_key_id}",
                ),
            )
            for i in range(block_reps)
        )
        self.blocks = spconv.SparseSequential(blocks)
        if len(num_planes) > 1:
            self.conv = spconv.SparseSequential(
                norm_fn(num_planes[0]),
                nn.ReLU(),
                spconv.SparseConv3d(
                    num_planes[0],
                    num_planes[1],
                    kernel_size=2,
                    stride=2,
                    bias=False,
                    indice_key=f"spconv{indice_key_id}",
                ),
            )
            self.u = SpConvUNet(
                num_planes[1:],
                norm_fn,
                block_reps,
                block,
                indice_key_id=indice_key_id + 1,
                normalize_before=normalize_before,
                return_blocks=return_blocks,
            )
            self.deconv = spconv.SparseSequential(
                norm_fn(num_planes[1]),
                nn.ReLU(),
                spconv.SparseInverseConv3d(
                    num_planes[1],
                    num_planes[0],
                    kernel_size=2,
                    bias=False,
                    indice_key=f"spconv{indice_key_id}",
                ),
            )
            tail = OrderedDict()
            for i in range(block_reps):
                tail[f"block{i}"] = block(
                    num_planes[0] * (2 - i),
                    num_planes[0],
                    norm_fn,
                    indice_key=f"subm{indice_key_id}",
                    normalize_before=normalize_before,
                )
            self.blocks_tail = spconv.SparseSequential(tail)

    def forward(self, inputs, previous_outputs=None):
        output = self.blocks(inputs)
        identity = spconv.SparseConvTensor(
            output.features, output.indices, output.spatial_shape, output.batch_size
        )
        if len(self.num_planes) > 1:
            output_decoder = self.conv(output)
            if self.return_blocks:
                output_decoder, previous_outputs = self.u(
                    output_decoder, previous_outputs
                )
            else:
                output_decoder = self.u(output_decoder)
            output_decoder = self.deconv(output_decoder)
            output = output.replace_feature(
                torch.cat((identity.features, output_decoder.features), dim=1)
            )
            output = self.blocks_tail(output)
        if self.return_blocks:
            previous_outputs = [] if previous_outputs is None else previous_outputs
            previous_outputs.append(output)
            return output, previous_outputs
        return output


class CrossAttentionLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float, fix: bool):
        super().__init__()
        self.fix = fix
        self.attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.xavier_uniform_(parameter)

    def forward(self, sources, queries, attn_masks=None):
        outputs = []
        for index, source in enumerate(sources):
            mask = attn_masks[index] if attn_masks is not None else None
            output, _ = self.attn(
                queries[index], source, source, attn_mask=mask, need_weights=False
            )
            if self.fix:
                output = self.dropout(output)
            output = output + queries[index]
            if self.fix:
                output = self.norm(output)
            outputs.append(output)
        return outputs


class SelfAttentionLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, queries):
        outputs = []
        for query in queries:
            output, _ = self.attn(query, query, query, need_weights=False)
            outputs.append(self.norm(self.dropout(output) + query))
        return outputs


class FFN(nn.Module):
    def __init__(self, d_model, hidden_dim, dropout, activation_fn):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU() if activation_fn == "relu" else nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(self, queries):
        return [self.norm(self.net(query) + query) for query in queries]


class SemanticQueryDecoder(nn.Module):
    """Official query decoder restricted to fixed semantic queries."""

    def __init__(
        self,
        num_layers: int = 3,
        num_classes: int = 6,
        in_channels: int = 64,
        d_model: int = 256,
        num_heads: int = 8,
        hidden_dim: int = 1024,
        dropout: float = 0.0,
        activation_fn: str = "gelu",
        iter_pred: bool = True,
        attn_mask: bool = True,
        fix_attention: bool = True,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.num_queries = num_classes
        self.input_proj = nn.Sequential(
            nn.Linear(in_channels, d_model), nn.LayerNorm(d_model), nn.ReLU()
        )
        self.query = nn.Embedding(num_classes, d_model)
        self.cross_attn_layers = nn.ModuleList(
            [
                CrossAttentionLayer(d_model, num_heads, dropout, fix_attention)
                for _ in range(num_layers)
            ]
        )
        self.self_attn_layers = nn.ModuleList(
            [SelfAttentionLayer(d_model, num_heads, dropout) for _ in range(num_layers)]
        )
        self.ffn_layers = nn.ModuleList(
            [
                FFN(d_model, hidden_dim, dropout, activation_fn)
                for _ in range(num_layers)
            ]
        )
        # Retained with the official names so compatible weights can be inspected.
        self.out_norm = nn.LayerNorm(d_model)
        self.out_cls = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, num_classes + 1),
        )
        self.out_score = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1)
        )
        self.x_mask = nn.Sequential(
            nn.Linear(in_channels, d_model), nn.ReLU(), nn.Linear(d_model, d_model)
        )
        self.iter_pred = iter_pred
        self.attn_mask = attn_mask

    def _queries(self, batch_size: int):
        return [self.query.weight for _ in range(batch_size)]

    def _forward_head(self, queries, mask_features):
        masks, attention_masks = [], []
        for query, features in zip(queries, mask_features):
            normalized = self.out_norm(query)
            mask = torch.einsum("qd,nd->qn", normalized, features)
            masks.append(mask)
            if self.attn_mask:
                attention = (mask.sigmoid() < 0.5).bool()
                attention[attention.sum(-1) == attention.shape[-1]] = False
                attention_masks.append(attention.detach())
        return masks, attention_masks if self.attn_mask else None

    def forward(self, features: List[torch.Tensor]) -> Dict[str, object]:
        sources = [self.input_proj(item) for item in features]
        mask_features = [self.x_mask(item) for item in features]
        queries = self._queries(len(features))
        layer_masks = []
        masks, attention = self._forward_head(queries, mask_features)
        layer_masks.append(masks)
        for cross, self_attention, ffn in zip(
            self.cross_attn_layers, self.self_attn_layers, self.ffn_layers
        ):
            queries = cross(sources, queries, attention)
            queries = self_attention(queries)
            queries = ffn(queries)
            masks, attention = self._forward_head(queries, mask_features)
            layer_masks.append(masks)
        return {"masks": layer_masks[-1], "aux_masks": layer_masks[:-1]}


class OneFormer3DSemantic(nn.Module):
    """Official S3DIS architecture with a dataset-specific semantic head."""

    def __init__(
        self,
        num_classes: int = 2,
        voxel_size: float = 0.0025,
        in_channels: int = 3,
        num_channels: int = 64,
        min_spatial_shape: int = 128,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.voxel_size = voxel_size
        self.in_channels = in_channels
        self.min_spatial_shape = min_spatial_shape
        self.input_conv = spconv.SparseSequential(
            spconv.SubMConv3d(
                in_channels,
                num_channels,
                kernel_size=3,
                padding=1,
                bias=False,
                indice_key="subm1",
            )
        )
        self.unet = SpConvUNet(
            [num_channels * (index + 1) for index in range(5)], return_blocks=True
        )
        self.output_layer = spconv.SparseSequential(
            nn.BatchNorm1d(num_channels, eps=1e-4, momentum=0.1),
            nn.ReLU(inplace=True),
        )
        self.decoder = SemanticQueryDecoder(
            num_layers=3,
            num_classes=num_classes,
            in_channels=num_channels,
            d_model=256,
            num_heads=8,
            hidden_dim=1024,
            dropout=0.0,
            activation_fn="gelu",
            iter_pred=True,
            attn_mask=True,
            fix_attention=True,
        )

    def _voxelize_one(self, points: torch.Tensor, labels: Optional[torch.Tensor]):
        xyz = points[:, :3]
        coordinates = torch.floor((xyz - xyz.amin(0)) / self.voxel_size).int()
        unique_coordinates, inverse = torch.unique(
            coordinates, dim=0, sorted=True, return_inverse=True
        )
        count = torch.bincount(inverse, minlength=unique_coordinates.shape[0]).float()
        # CPS3D-Seg has no trustworthy RGB or source normals.  The official
        # S3DIS geometry channels are retained without synthetic zero fields.
        raw_features = xyz - xyz.mean(0)
        voxel_features = raw_features.new_zeros(
            (unique_coordinates.shape[0], self.in_channels)
        )
        voxel_features.index_add_(0, inverse, raw_features)
        voxel_features = voxel_features / count[:, None]
        voxel_labels = None
        if labels is not None:
            # Frozen CPS3D-Seg protocol: a defect point takes priority over
            # background inside the same occupied voxel.
            voxel_labels = torch.zeros(
                unique_coordinates.shape[0],
                device=labels.device,
                dtype=torch.long,
            )
            voxel_labels.scatter_reduce_(
                0, inverse.long(), labels.long(), reduce="amax", include_self=True
            )
        return unique_coordinates, voxel_features, inverse, voxel_labels

    def forward(self, samples: List[Dict[str, torch.Tensor]]):
        coordinates, features = [], []
        inverses, voxel_labels, voxel_counts = [], [], []
        for batch_index, sample in enumerate(samples):
            coords, feats, inverse, labels = self._voxelize_one(
                sample["points"], sample.get("labels")
            )
            batch_column = torch.full(
                (coords.shape[0], 1),
                batch_index,
                device=coords.device,
                dtype=torch.int32,
            )
            coordinates.append(torch.cat((batch_column, coords), dim=1))
            features.append(feats)
            inverses.append(inverse)
            voxel_labels.append(labels)
            voxel_counts.append(coords.shape[0])
        sparse_coordinates = torch.cat(coordinates, dim=0)
        sparse_features = torch.cat(features, dim=0)
        spatial_shape = (
            sparse_coordinates[:, 1:].amax(0).clamp_min(self.min_spatial_shape - 1) + 1
        ).tolist()
        sparse = spconv.SparseConvTensor(
            sparse_features,
            sparse_coordinates,
            spatial_shape,
            len(samples),
        )
        expected_indices = sparse.indices
        sparse = self.input_conv(sparse)
        sparse, _ = self.unet(sparse)
        sparse = self.output_layer(sparse)
        ordered_features = sparse.features
        if not torch.equal(sparse.indices, expected_indices):
            shape = [int(value) for value in spatial_shape]

            def coordinate_key(indices):
                key = indices[:, 0].long()
                for axis, extent in enumerate(shape, start=1):
                    key = key * extent + indices[:, axis].long()
                return key

            expected_keys = coordinate_key(expected_indices)
            output_keys = coordinate_key(sparse.indices)
            sorted_keys, order = output_keys.sort()
            positions = torch.searchsorted(sorted_keys, expected_keys)
            if positions.numel() != expected_keys.numel() or not torch.equal(
                sorted_keys[positions], expected_keys
            ):
                raise RuntimeError("SpConv output active sites differ from voxel inputs.")
            ordered_features = sparse.features[order[positions]]
        split_features = list(torch.split(ordered_features, voxel_counts, dim=0))
        decoded = self.decoder(split_features)
        decoded["inverses"] = inverses
        decoded["voxel_labels"] = voxel_labels
        decoded["voxel_counts"] = voxel_counts
        return decoded


def semantic_mask_loss(
    outputs: Dict[str, object],
    auxiliary_weight: float = 1.0,
    class_weights: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Official sigmoid semantic-mask loss for final and three auxiliary layers."""

    def layer_loss(layer_masks):
        losses = []
        for logits, labels in zip(layer_masks, outputs["voxel_labels"]):
            targets = F.one_hot(labels, num_classes=logits.shape[0]).float()
            raw = F.binary_cross_entropy_with_logits(
                logits.transpose(0, 1), targets, reduction="none"
            )
            if class_weights is not None:
                raw = raw * class_weights.view(1, -1)
            losses.append(raw.mean())
        return torch.stack(losses).mean()

    loss = layer_loss(outputs["masks"])
    for masks in outputs["aux_masks"]:
        loss = loss + auxiliary_weight * layer_loss(masks)
    return 5.0 * loss
