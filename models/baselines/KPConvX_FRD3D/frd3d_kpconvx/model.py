"""Official KPConvX-L architecture with FRD3D input/output dimensions only."""

from __future__ import annotations

from kpconvx_official import KPConvXBase


class FRD3DKPConvX(KPConvXBase):
    def __init__(
        self,
        input_channels: int = 1,
        num_classes: int = 5,
        subsample_size: float = 0.01,
        neighbor_limits=(12, 16, 20, 20, 20),
        layer_blocks=(3, 3, 9, 12, 3),
    ):
        super().__init__(
            input_channels=input_channels,
            num_classes=num_classes,
            dim=3,
            task="cloud_segmentation",
            kp_mode="kpconvx",
            shell_sizes=(1, 14, 28),
            kp_radius=2.3,
            kp_aggregation="nearest",
            kp_influence="constant",
            kp_sigma=2.3,
            share_kp=False,
            conv_groups=-1,
            inv_groups=8,
            inv_act="sigmoid",
            inv_grp_norm=True,
            kpx_upcut=False,
            subsample_size=subsample_size,
            neighbor_limits=tuple(neighbor_limits),
            layer_blocks=tuple(layer_blocks),
            init_channels=64,
            channel_scaling=1.414,
            radius_scaling=2.2,
            decoder_layer=True,
            grid_pool=True,
            upsample_n=3,
            first_inv_layer=1,
            drop_path_rate=0.3,
            norm="batch",
            bn_momentum=0.1,
            smooth_labels=False,
            class_w=(),
        )
