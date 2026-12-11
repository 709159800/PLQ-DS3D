from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import gcn3d


class GCN3DSemSeg(nn.Module):
    """Official 3D-GCN segmentation backbone with a configurable semantic head."""

    def __init__(self, num_classes=6, support_num=1, neighbor_num=50):
        super().__init__()
        self.neighbor_num = int(neighbor_num)
        self.conv_0 = gcn3d.Conv_surface(128, support_num)
        self.conv_1 = gcn3d.Conv_layer(128, 128, support_num)
        self.pool_1 = gcn3d.Pool_layer(4, 4)
        self.conv_2 = gcn3d.Conv_layer(128, 256, support_num)
        self.conv_3 = gcn3d.Conv_layer(256, 256, support_num)
        self.pool_2 = gcn3d.Pool_layer(4, 4)
        self.conv_4 = gcn3d.Conv_layer(256, 512, support_num)
        self.head = nn.Sequential(
            nn.Conv1d(1792, 512, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, 512, 1),
            nn.ReLU(inplace=True),
            nn.Conv1d(512, num_classes, 1),
        )

    def forward(self, vertices: torch.Tensor):
        neighbor = gcn3d.get_neighbor_index(vertices, self.neighbor_num)
        fm0 = F.relu(self.conv_0(neighbor, vertices), inplace=True)
        fm1 = F.relu(self.conv_1(neighbor, vertices, fm0), inplace=True)
        v1, p1 = self.pool_1(vertices, fm1)
        n1 = gcn3d.get_neighbor_index(v1, self.neighbor_num)
        fm2 = F.relu(self.conv_2(n1, v1, p1), inplace=True)
        fm3 = F.relu(self.conv_3(n1, v1, fm2), inplace=True)
        v2, p2 = self.pool_2(v1, fm3)
        n2 = gcn3d.get_neighbor_index(v2, self.neighbor_num)
        fm4 = self.conv_4(n2, v2, p2)
        global_feature = fm4.max(1)[0]
        nearest1 = gcn3d.get_nearest_index(vertices, v1)
        nearest2 = gcn3d.get_nearest_index(vertices, v2)
        fm2 = gcn3d.indexing_neighbor(fm2, nearest1).squeeze(2)
        fm3 = gcn3d.indexing_neighbor(fm3, nearest1).squeeze(2)
        fm4 = gcn3d.indexing_neighbor(fm4, nearest2).squeeze(2)
        global_feature = global_feature[:, None].expand(-1, vertices.shape[1], -1)
        fused = torch.cat((fm0, fm1, fm2, fm3, fm4, global_feature), dim=2)
        return self.head(fused.permute(0, 2, 1)).permute(0, 2, 1)
