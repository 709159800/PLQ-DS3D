from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import Dataset


RAW_TO_PAPER = np.asarray([0, 1, 2, 3, 4, 0, 1, 5], dtype=np.int64)
CLASS_NAMES = ["Normal", "Burst", "Pit", "Stain", "Warpage", "Pinhole"]


class OPTSNDDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        manifest: str,
        training: bool,
        seed: int = 42,
    ) -> None:
        self.data_root = Path(data_root)
        self.manifest = Path(manifest)
        self.training = training
        self.seed = seed
        self.epoch = 0
        self.files = [
            self.data_root / line.strip()
            for line in self.manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        missing = [str(path) for path in self.files if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} data files, first: {missing[0]}")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> Dict[str, object]:
        path = self.files[index]
        array = np.load(path, allow_pickle=False)["points"].astype(np.float32, copy=True)
        xyz = array[:, :3]
        normals = array[:, 3:6]
        raw_labels = array[:, 6].astype(np.int64)
        labels = RAW_TO_PAPER[raw_labels]
        if self.training:
            rng = np.random.default_rng(self.seed + self.epoch * 1_000_003 + index)
            if rng.random() < 0.5:
                xyz[:, 0] *= -1
                normals[:, 0] *= -1
            if rng.random() < 0.5:
                xyz[:, 1] *= -1
                normals[:, 1] *= -1
            scale = np.float32(rng.uniform(0.9, 1.1))
            xyz *= scale
            xyz += rng.normal(0.0, 0.1, size=(1, 3)).astype(np.float32)
        norm = np.linalg.norm(normals, axis=1, keepdims=True)
        normals /= np.maximum(norm, 1e-6)
        points = np.concatenate((xyz, normals), axis=1)
        return {
            "points": torch.from_numpy(points),
            "labels": torch.from_numpy(labels),
            "path": str(path),
            "sample_id": path.stem,
        }


def list_collate(batch: List[Dict[str, object]]) -> List[Dict[str, object]]:
    return batch

