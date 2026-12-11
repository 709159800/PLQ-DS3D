from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..build import DATASETS


@DATASETS.register_module()
class CPS3DSeg(Dataset):
    """Project-local CPS3D-Seg binary point segmentation dataset.

    Each NPY contains ``x, y, z, label``. Coordinates are normalized per
    cloud to [0, 1]. The model uses normalized XYZ for geometry and the
    transformed normalized z coordinate as its one explicit point feature.
    """

    classes = ["background", "defect"]
    num_classes = 2
    cmap = [[180, 180, 180], [255, 0, 0]]
    gravity_dim = 2

    def __init__(
        self,
        data_root,
        split="train",
        split_file=None,
        transform=None,
        loop=1,
        shuffle=True,
        normalize_coord=True,
        **kwargs,
    ):
        super().__init__()
        self.data_root = Path(data_root)
        self.raw_root = self.data_root / "raw"
        self.split_root = self.data_root / "splits"
        self.meta_path = self.data_root / "metadata" / "manifest.csv"
        self.split = split
        self.transform = transform
        self.loop = int(loop)
        self.shuffle = bool(shuffle)
        self.normalize_coord = bool(normalize_coord)

        split_path = self.split_root / (split_file or f"{split}.txt")
        if not split_path.is_file():
            raise FileNotFoundError(f"Missing CPS3D-Seg split: {split_path}")
        self.data_list = [
            line.strip()
            for line in split_path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        if not self.data_list:
            raise RuntimeError(f"Empty CPS3D-Seg split: {split_path}")
        self.data_idx = np.arange(len(self.data_list))
        self.num_per_class = self._count_split_points()
        logging.info(
            "CPS3D-Seg %s: %d clouds, class points %s",
            split,
            len(self.data_list),
            self.num_per_class.tolist(),
        )

    def _count_split_points(self):
        counts = np.zeros(self.num_classes, dtype=np.int64)
        manifest_counts = {}
        if self.meta_path.is_file():
            with self.meta_path.open(newline="", encoding="utf-8-sig") as stream:
                for row in csv.DictReader(stream):
                    class_points = json.loads(row["class_points"])
                    manifest_counts[row["sample_id"]] = np.asarray(
                        class_points, dtype=np.int64
                    )
        if manifest_counts:
            for sample_id in self.data_list:
                counts += manifest_counts[sample_id][: self.num_classes]
            return counts

        for sample_id in self.data_list:
            points = np.load(
                self.raw_root / f"{sample_id}.npy",
                mmap_mode="r",
                allow_pickle=False,
            )
            labels = points[:, 3].astype(np.int64)
            counts += np.bincount(labels, minlength=self.num_classes)
        return counts

    @staticmethod
    def _normalize_xyz(xyz):
        xyz = xyz.astype(np.float32, copy=True)
        xyz -= xyz.min(axis=0, keepdims=True)
        span = xyz.max(axis=0, keepdims=True)
        span[span < 1.0e-6] = 1.0
        xyz /= span
        return xyz

    def __getitem__(self, index):
        sample_id = self.data_list[self.data_idx[index % len(self.data_idx)]]
        points = np.load(
            self.raw_root / f"{sample_id}.npy",
            allow_pickle=False,
        ).astype(np.float32, copy=False)
        if points.ndim != 2 or points.shape[1] != 4:
            raise ValueError(
                f"Expected (N, 4) x/y/z/label in {sample_id}.npy, got {points.shape}"
            )
        if not np.isfinite(points).all():
            raise ValueError(f"Non-finite values in {sample_id}.npy")

        xyz = points[:, :3]
        if self.normalize_coord:
            xyz = self._normalize_xyz(xyz)
        else:
            xyz = xyz.astype(np.float32, copy=True)
            xyz -= xyz.min(axis=0, keepdims=True)
        label = points[:, 3].astype(np.int64, copy=False)
        if label.min(initial=0) < 0 or label.max(initial=0) > 1:
            raise ValueError(f"Labels outside 0/1 in {sample_id}.npy")

        data = {
            "pos": xyz,
            "y": label,
        }
        if self.transform is not None:
            data = self.transform(data)
        if torch.is_tensor(data["pos"]):
            data["heights"] = data["pos"][:, 2:3].contiguous()
        else:
            data["heights"] = data["pos"][:, 2:3].astype(
                np.float32, copy=False
            )
        return data

    def __len__(self):
        return len(self.data_idx) * self.loop
