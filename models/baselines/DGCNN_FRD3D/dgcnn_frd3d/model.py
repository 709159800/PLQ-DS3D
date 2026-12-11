from __future__ import annotations

import torch
from torch import nn

from .constants import K_NEIGHBORS, NUM_CLASSES


def exact_knn_indices(
    feature: torch.Tensor,
    k: int,
    query_chunk: int = 512,
) -> torch.Tensor:
    """Exact kNN with bounded distance-matrix memory.

    Args:
        feature: B x C x N tensor.
        k: Number of neighbors, matching the author's semantic model.
        query_chunk: Number of query points evaluated against all N points at once.
    """
    batch, _, points = feature.shape
    if points < k:
        raise ValueError(f"k={k} requires at least {k} points, got {points}")
    detached = feature.detach().float()
    reference_sq = (detached * detached).sum(dim=1).unsqueeze(1)
    reference = detached.transpose(1, 2).contiguous()
    chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, points, query_chunk):
            end = min(points, start + query_chunk)
            query = detached[:, :, start:end].transpose(1, 2).contiguous()
            query_sq = (query * query).sum(dim=2, keepdim=True)
            distance = query_sq + reference_sq - 2.0 * torch.bmm(query, reference.transpose(1, 2))
            chunks.append(distance.topk(k=k, dim=-1, largest=False, sorted=False).indices)
    result = torch.cat(chunks, dim=1)
    if result.shape != (batch, points, k):
        raise RuntimeError(f"Unexpected kNN shape: {result.shape}")
    return result


def edge_feature(feature: torch.Tensor, neighbor_index: torch.Tensor) -> torch.Tensor:
    """Return [center, neighbor-center] in B x 2C x N x k layout."""
    batch, channels, points = feature.shape
    k = neighbor_index.shape[-1]
    transposed = feature.transpose(1, 2).contiguous()
    offset = (
        torch.arange(batch, device=feature.device, dtype=neighbor_index.dtype)
        .view(batch, 1, 1)
        .mul(points)
    )
    flattened = (neighbor_index + offset).reshape(-1)
    neighbors = (
        transposed.reshape(batch * points, channels)[flattened]
        .reshape(batch, points, k, channels)
    )
    center = transposed.unsqueeze(2).expand(-1, -1, k, -1)
    return torch.cat((center, neighbors - center), dim=3).permute(0, 3, 1, 2).contiguous()


class Conv2dBNReLU(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels, momentum=0.5),
            nn.ReLU(inplace=True),
        )


class Conv1dBNReLU(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__(
            nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels, momentum=0.5),
            nn.ReLU(inplace=True),
        )


class DGCNNSemanticSeg(nn.Module):
    """PyTorch-equivalent of the author's TensorFlow semantic DGCNN."""

    def __init__(
        self,
        input_channels: int = 7,
        num_classes: int = NUM_CLASSES,
        k: int = K_NEIGHBORS,
        knn_query_chunk: int = 512,
    ):
        super().__init__()
        self.input_channels = int(input_channels)
        self.num_classes = int(num_classes)
        self.k = int(k)
        self.knn_query_chunk = int(knn_query_chunk)

        self.edge1a = Conv2dBNReLU(2 * input_channels, 64)
        self.edge1b = Conv2dBNReLU(64, 64)
        self.edge2a = Conv2dBNReLU(128, 64)
        self.edge2b = Conv2dBNReLU(64, 64)
        self.edge3 = Conv2dBNReLU(128, 64)

        self.local_to_global = Conv1dBNReLU(64 * 3, 1024)
        self.segment1 = Conv1dBNReLU(1024 + 64 * 3, 512)
        self.segment2 = Conv1dBNReLU(512, 256)
        self.dropout = nn.Dropout(p=0.3)
        self.classifier = nn.Conv1d(256, num_classes, kernel_size=1, bias=True)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, (nn.Conv1d, nn.Conv2d)):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def _graph(self, feature: torch.Tensor, graph_feature: torch.Tensor | None = None):
        source = feature if graph_feature is None else graph_feature
        indices = exact_knn_indices(source, self.k, self.knn_query_chunk)
        return edge_feature(feature, indices)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        if feature.ndim != 3 or feature.shape[1] != self.input_channels:
            raise ValueError(
                f"Expected Bx{self.input_channels}xN input, got {tuple(feature.shape)}"
            )

        # The author model builds the first graph from the final normalized-XYZ triplet.
        edge = self._graph(feature, feature[:, -3:, :])
        local1 = self.edge1b(self.edge1a(edge)).max(dim=3).values

        edge = self._graph(local1)
        local2 = self.edge2b(self.edge2a(edge)).max(dim=3).values

        edge = self._graph(local2)
        local3 = self.edge3(edge).max(dim=3).values

        local = torch.cat((local1, local2, local3), dim=1)
        global_feature = self.local_to_global(local).max(dim=2, keepdim=True).values
        global_feature = global_feature.expand(-1, -1, feature.shape[2])
        result = torch.cat((global_feature, local1, local2, local3), dim=1)
        result = self.segment2(self.segment1(result))
        return self.classifier(self.dropout(result))


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def set_batch_norm_momentum(model: nn.Module, momentum: float) -> None:
    for module in model.modules():
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d)):
            module.momentum = float(momentum)
