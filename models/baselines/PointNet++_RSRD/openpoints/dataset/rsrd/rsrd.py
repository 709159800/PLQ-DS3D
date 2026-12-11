from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..build import DATASETS


@DATASETS.register_module()
class RSRD(Dataset):
    classes = ["Background", "BumpPothole"]
    num_classes = 2
    num_per_class = np.asarray([4_617_958, 401_646], dtype=np.int64)
    cmap = [[160, 160, 160], [230, 25, 75]]

    def __init__(
        self,
        data_root: str,
        split_root: str,
        split: str = "train",
        split_file: str | None = None,
        transform=None,
        loop: int = 1,
        voxel_size: float | None = None,
        voxel_max: int | None = None,
        presample: bool = False,
        variable: bool = True,
        shuffle: bool = False,
    ):
        super().__init__()
        if presample:
            raise ValueError("RSRD uses prepared float32 caches; set presample=False")
        if voxel_size is not None or voxel_max is not None:
            raise ValueError("RSRD full-cloud protocol requires voxel_size=null and voxel_max=null")
        if not variable:
            raise ValueError("RSRD full-cloud protocol requires variable=True")

        self.data_root = Path(data_root)
        self.split_root = Path(split_root)
        self.split = split
        self.transform = transform
        self.loop = int(loop)
        self.shuffle = bool(shuffle)

        if split_file is None:
            split_file = f"{split}.txt"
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
            raise FileNotFoundError(f"Missing RSRD cache files, first entries: {missing[:3]}")

        self.sample_ids = [path.stem for path in self.data_paths]
        if len(self.sample_ids) != len(set(self.sample_ids)):
            raise ValueError(f"Duplicate sample IDs in {manifest}")
        self.data_idx = np.arange(len(self.data_paths))
        logging.info(
            "RSRD split=%s files=%d loop=%d full_cloud=True",
            split,
            len(self.data_paths),
            self.loop,
        )

    def __getitem__(self, idx: int):
        data_idx = self.data_idx[idx % len(self.data_idx)]
        path = self.data_paths[data_idx]
        points = np.load(path, allow_pickle=False, mmap_mode="r")
        if points.ndim != 2 or points.shape[1] != 4:
            raise ValueError(f"Expected (N, 4) XYZL cache in {path}, got {points.shape}")

        coord = np.asarray(points[:, :3], dtype=np.float32).copy()
        label = np.asarray(points[:, 3], dtype=np.int64)
        if label.size == 0 or label.min() < 0 or label.max() > 1:
            raise ValueError(f"RSRD label outside 0..1 in {path}")

        data = {"pos": coord, "y": label}
        if self.transform is not None:
            data = self.transform(data)

        pos = data["pos"]
        if torch.is_tensor(pos):
            data["x"] = pos[:, 2:3].contiguous()
        else:
            data["x"] = np.ascontiguousarray(pos[:, 2:3], dtype=np.float32)
        return data

    def __len__(self) -> int:
        return len(self.data_idx) * self.loop
