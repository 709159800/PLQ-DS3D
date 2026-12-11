from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import EXPECTED_HASHES


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_protocol_file(path: Path) -> None:
    expected = EXPECTED_HASHES.get(path.name)
    if expected and file_sha256(path) != expected:
        raise RuntimeError(f"Protocol SHA256 mismatch: {path}")


def read_split(data_root: Path, split_file: str) -> list[str]:
    path = data_root / "splits" / split_file
    if not path.is_file():
        raise FileNotFoundError(path)
    verify_protocol_file(path)
    sample_ids = [
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if len(sample_ids) != len(set(sample_ids)):
        raise RuntimeError(f"Duplicate sample IDs: {path}")
    return sample_ids


def load_raw_cloud(data_root: Path, sample_id: str):
    path = data_root / "raw" / f"{sample_id}.npy"
    points = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError(f"Expected (N, 4) x/y/z/label in {path}, got {points.shape}")
    if not np.isfinite(points).all():
        raise ValueError(f"Non-finite values in {path}")
    xyz = points[:, :3].copy()
    label = points[:, 3].astype(np.int64, copy=False)
    if label.size == 0 or label.min() < 0 or label.max() > 1:
        raise ValueError(f"Labels outside 0/1 in {path}")
    return xyz, label


def normalize_xyz(xyz: np.ndarray) -> np.ndarray:
    normalized = xyz.astype(np.float32, copy=True)
    normalized -= normalized.min(axis=0, keepdims=True)
    span = normalized.max(axis=0, keepdims=True)
    span[span < 1.0e-6] = 1.0
    normalized /= span
    return normalized


def augment_xyz(coord: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    scale = np.float32(rng.uniform(0.95, 1.05))
    coord = coord * scale
    jitter = np.clip(rng.normal(0.0, 0.002, coord.shape), -0.01, 0.01)
    return (coord + jitter.astype(np.float32)).astype(np.float32, copy=False)


def voxelize_cloud(
    coord: np.ndarray,
    label: np.ndarray,
    voxel_size: float,
):
    shifted = coord - coord.min(axis=0, keepdims=True)
    grid = np.floor(shifted / voxel_size).astype(np.int32)
    unique_grid, inverse, counts = np.unique(
        grid, axis=0, return_inverse=True, return_counts=True
    )
    feature_z = np.bincount(
        inverse, weights=coord[:, 2], minlength=len(unique_grid)
    ).astype(np.float32)
    feature_z /= counts.astype(np.float32)
    voxel_label = np.zeros(len(unique_grid), dtype=np.int64)
    np.maximum.at(voxel_label, inverse, label)
    unique_grid -= unique_grid.min(axis=0, keepdims=True)
    return (
        unique_grid.astype(np.int32, copy=False),
        feature_z[:, None],
        voxel_label,
        inverse.astype(np.int64, copy=False),
    )


class CPS3DTrainDataset(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        voxel_size: float = 0.0025,
        seed: int = 7573,
        limit: int = 0,
    ):
        self.data_root = Path(data_root)
        self.sample_ids = read_split(self.data_root, "train.txt")
        if limit > 0:
            self.sample_ids = self.sample_ids[:limit]
        self.voxel_size = float(voxel_size)
        self.seed = int(seed)
        self.epoch = 0
        missing = [
            sample_id
            for sample_id in self.sample_ids
            if not (self.data_root / "raw" / f"{sample_id}.npy").is_file()
        ]
        if missing:
            raise FileNotFoundError(f"Missing CPS3D-Seg samples: {missing[:3]}")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, index: int):
        sample_id = self.sample_ids[index]
        xyz, label = load_raw_cloud(self.data_root, sample_id)
        coord = normalize_xyz(xyz)
        rng = np.random.default_rng(self.seed + self.epoch * len(self) + index)
        coord = augment_xyz(coord, rng)
        grid, feature, voxel_label, _ = voxelize_cloud(
            coord, label, self.voxel_size
        )
        return {
            "grid_coord": torch.from_numpy(grid),
            "feat": torch.from_numpy(feature),
            "segment": torch.from_numpy(voxel_label),
        }


def sparse_collate(batch: list[dict[str, torch.Tensor]]):
    lengths = torch.tensor(
        [item["grid_coord"].shape[0] for item in batch], dtype=torch.long
    )
    return {
        "grid_coord": torch.cat([item["grid_coord"] for item in batch], dim=0),
        "feat": torch.cat([item["feat"] for item in batch], dim=0),
        "segment": torch.cat([item["segment"] for item in batch], dim=0),
        "offset": torch.cumsum(lengths, dim=0),
    }
