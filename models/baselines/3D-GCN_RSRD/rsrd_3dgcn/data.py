from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import EXPECTED_SPLIT_COUNTS, EXPECTED_SPLIT_HASHES


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_split(split_root: Path, split_file: str) -> list[str]:
    path = split_root / split_file
    if not path.is_file() or file_sha256(path) != EXPECTED_SPLIT_HASHES[split_file]:
        raise RuntimeError(f"Frozen split is missing or changed: {path}")
    values = [
        line.strip().replace("\\", "/")
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if len(values) != EXPECTED_SPLIT_COUNTS[split_file] or len(values) != len(set(values)):
        raise RuntimeError(f"Frozen split count/uniqueness failed: {path}")
    return values


def load_cloud(data_root: Path, relative_path: str):
    path = data_root / "cache" / relative_path
    points = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
    if points.ndim != 2 or points.shape[1] != 4 or not np.isfinite(points).all():
        raise ValueError(f"Expected finite (N,4) XYZL cache: {path}")
    xyz = points[:, :3].copy()
    label = points[:, 3].astype(np.int64, copy=False)
    if label.size == 0 or label.min() < 0 or label.max() > 1:
        raise ValueError(f"Labels outside 0/1: {path}")
    return xyz, label


def align_xyz(xyz: np.ndarray) -> np.ndarray:
    result = xyz.astype(np.float32, copy=True)
    result -= result.mean(0, keepdims=True)
    result[:, 2] -= result[:, 2].min()
    return result


def augment_and_align_xyz(xyz: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    scale = rng.uniform(0.9, 1.1, size=(1, 3)).astype(np.float32)
    coord = align_xyz(xyz * scale)
    jitter = np.clip(rng.normal(0, 0.005, coord.shape), -0.02, 0.02)
    return (coord + jitter.astype(np.float32)).astype(np.float32, copy=False)


class RSRDTrainDataset(Dataset):
    def __init__(
        self, data_root: str | Path, split_root: str | Path,
        seed: int, limit: int = 0
    ):
        self.data_root = Path(data_root)
        self.relative_paths = read_split(Path(split_root), "train.txt")
        if limit:
            self.relative_paths = self.relative_paths[:limit]
        self.seed = int(seed)
        self.epoch = 0

    def __len__(self):
        return len(self.relative_paths)

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __getitem__(self, index: int):
        xyz, label = load_cloud(self.data_root, self.relative_paths[index])
        rng = np.random.default_rng(self.seed + self.epoch * len(self) + index)
        coord = augment_and_align_xyz(xyz, rng)
        return {
            "xyz": torch.from_numpy(coord),
            "segment": torch.from_numpy(label.astype(np.int64, copy=False)),
        }


def full_cloud_collate(batch):
    if len(batch) != 1:
        raise RuntimeError("RSRD full-cloud 3D-GCN requires micro batch size 1")
    return {
        "xyz": batch[0]["xyz"].unsqueeze(0),
        "segment": batch[0]["segment"].unsqueeze(0),
    }
