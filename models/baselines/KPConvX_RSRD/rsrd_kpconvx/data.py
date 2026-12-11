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
    relative_paths = [
        line.strip().replace("\\", "/")
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    sample_ids = [Path(relative_path).stem for relative_path in relative_paths]
    if len(sample_ids) != len(set(sample_ids)):
        raise RuntimeError(f"Duplicate sample IDs: {path}")
    return relative_paths


def load_cloud(data_root: Path, relative_path: str):
    path = data_root / "cache" / relative_path
    points = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError(f"Expected (N, 4) XYZL cache in {path}, got {points.shape}")
    if not np.isfinite(points).all():
        raise ValueError(f"Non-finite values in {path}")
    xyz = points[:, :3].copy()
    label = points[:, 3].astype(np.int64, copy=False)
    if label.size == 0 or label.min() < 0 or label.max() > 1:
        raise ValueError(f"Labels outside 0/1 in {path}")
    return xyz, label


def align_xyz(xyz: np.ndarray) -> np.ndarray:
    aligned = xyz.astype(np.float32, copy=True)
    aligned -= aligned.mean(axis=0, keepdims=True)
    aligned[:, 2] -= aligned[:, 2].min()
    return aligned


def augment_and_align_xyz(
    xyz: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    # Frozen RSRD augmentation: anisotropic scaling -> XYZAlign -> jitter.
    scale = rng.uniform(0.9, 1.1, size=(1, 3)).astype(np.float32)
    coord = align_xyz(xyz * scale)
    jitter = rng.normal(0.0, 0.005, size=coord.shape)
    jitter = np.clip(jitter, -0.02, 0.02).astype(np.float32)
    return (coord + jitter).astype(np.float32, copy=False)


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
    voxel_coord = np.stack(
        [
            np.bincount(
                inverse, weights=coord[:, axis], minlength=len(unique_grid)
            )
            for axis in range(3)
        ],
        axis=1,
    ).astype(np.float32)
    voxel_coord /= counts[:, None].astype(np.float32)
    feature_z = np.bincount(
        inverse, weights=coord[:, 2], minlength=len(unique_grid)
    ).astype(np.float32)
    feature_z /= counts.astype(np.float32)
    voxel_label = np.zeros(len(unique_grid), dtype=np.int64)
    np.maximum.at(voxel_label, inverse, label)
    unique_grid -= unique_grid.min(axis=0, keepdims=True)
    return (
        voxel_coord.astype(np.float32, copy=False),
        feature_z[:, None],
        voxel_label,
        inverse.astype(np.int64, copy=False),
    )


class RSRDTrainDataset(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        voxel_size: float = 0.01,
        seed: int = 20260724,
        limit: int = 0,
    ):
        self.data_root = Path(data_root)
        self.relative_paths = read_split(self.data_root, "train.txt")
        if limit > 0:
            self.relative_paths = self.relative_paths[:limit]
        self.voxel_size = float(voxel_size)
        self.seed = int(seed)
        self.epoch = 0
        missing = [
            relative_path
            for relative_path in self.relative_paths
            if not (self.data_root / "cache" / relative_path).is_file()
        ]
        if missing:
            raise FileNotFoundError(f"Missing RSRD samples: {missing[:3]}")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.relative_paths)

    def __getitem__(self, index: int):
        relative_path = self.relative_paths[index]
        xyz, label = load_cloud(self.data_root, relative_path)
        rng = np.random.default_rng(self.seed + self.epoch * len(self) + index)
        coord = augment_and_align_xyz(xyz, rng)
        voxel_coord, feature, voxel_label, _ = voxelize_cloud(
            coord, label, self.voxel_size
        )
        return {
            "coord": torch.from_numpy(voxel_coord),
            "feat": torch.from_numpy(feature),
            "segment": torch.from_numpy(voxel_label),
        }


def sparse_collate(batch: list[dict[str, torch.Tensor]]):
    lengths = torch.tensor(
        [item["coord"].shape[0] for item in batch], dtype=torch.long
    )
    return {
        "coord": torch.cat([item["coord"] for item in batch], dim=0),
        "feat": torch.cat([item["feat"] for item in batch], dim=0),
        "segment": torch.cat([item["segment"] for item in batch], dim=0),
        "offset": torch.cumsum(lengths, dim=0),
    }
