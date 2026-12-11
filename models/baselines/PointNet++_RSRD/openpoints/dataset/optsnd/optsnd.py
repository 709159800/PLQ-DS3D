from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from ..build import DATASETS
from ..data_util import crop_pc


@DATASETS.register_module()
class OPTSND(Dataset):
    classes = ["Normal", "Burst", "Pit", "Stain", "Warpage", "Pinhole"]
    num_classes = 6
    num_per_class = np.asarray(
        [48_452_170, 142_890, 124_353, 37_816, 1_379_473, 52_827],
        dtype=np.int64,
    )
    cmap = [
        [160, 160, 160],
        [230, 25, 75],
        [60, 180, 75],
        [0, 130, 200],
        [245, 130, 48],
        [145, 30, 180],
    ]
    raw_to_paper6 = np.asarray([0, 1, 2, 3, 4, 0, 1, 5], dtype=np.int64)

    def __init__(
        self,
        data_root: str,
        split_root: str,
        voxel_size: float | None = 0.04,
        voxel_max: int | None = None,
        split: str = "train",
        split_file: str | None = None,
        transform=None,
        loop: int = 1,
        presample: bool = False,
        variable: bool = False,
        shuffle: bool = True,
    ):
        super().__init__()
        if presample:
            raise ValueError("OPTSND uses on-the-fly official PointNeXt voxel sampling; set presample=False")

        self.data_root = Path(data_root)
        self.split_root = Path(split_root)
        self.split = split
        self.voxel_size = voxel_size
        self.voxel_max = voxel_max
        self.transform = transform
        self.loop = loop
        self.variable = variable
        self.shuffle = shuffle

        if split_file is None:
            split_file = {
                "train": "train.txt",
                "val": "val.txt",
                "test": "test_fixed_163.txt",
            }.get(split, f"{split}.txt")
        manifest = self.split_root / split_file
        if not manifest.is_file():
            raise FileNotFoundError(manifest)

        self.relative_paths = [
            line.strip().replace("\\", "/")
            for line in manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.data_paths = [self.data_root / relpath for relpath in self.relative_paths]
        missing = [str(path) for path in self.data_paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing OPT-SND files, first entries: {missing[:3]}")

        self.sample_ids = [path.stem for path in self.data_paths]
        if len(self.sample_ids) != len(set(self.sample_ids)):
            raise ValueError(f"Duplicate sample IDs in {manifest}")
        self.data_idx = np.arange(len(self.data_paths))
        logging.info(
            "OPTSND split=%s files=%d loop=%d voxel_size=%s voxel_max=%s",
            split,
            len(self.data_paths),
            loop,
            voxel_size,
            voxel_max,
        )

    def __getitem__(self, idx: int):
        data_idx = self.data_idx[idx % len(self.data_idx)]
        path = self.data_paths[data_idx]
        with np.load(path, allow_pickle=False) as archive:
            points = archive["points"].astype(np.float32, copy=False)
        if points.ndim != 2 or points.shape[1] != 7:
            raise ValueError(f"Expected (N, 7) points in {path}, got {points.shape}")

        coord = points[:, 0:3].copy()
        normals = points[:, 3:6].copy()
        raw_label = points[:, 6].astype(np.int64, copy=False)
        if raw_label.min() < 0 or raw_label.max() >= len(self.raw_to_paper6):
            raise ValueError(f"Raw label outside 0..7 in {path}")
        label = self.raw_to_paper6[raw_label]

        coord -= coord.min(axis=0, keepdims=True)
        coord, normals, label = crop_pc(
            coord,
            normals,
            label,
            self.split,
            self.voxel_size,
            self.voxel_max,
            downsample=True,
            variable=self.variable,
            shuffle=self.shuffle,
        )
        label = label.astype(np.int64, copy=False)
        data = {"pos": coord, "x": normals, "y": label}
        if self.transform is not None:
            data = self.transform(data)
        return data

    def __len__(self) -> int:
        return len(self.data_idx) * self.loop
