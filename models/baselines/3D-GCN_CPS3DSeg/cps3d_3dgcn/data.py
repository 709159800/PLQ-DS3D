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
    expected = EXPECTED_SPLIT_HASHES[split_file]
    if not path.is_file() or file_sha256(path) != expected:
        raise RuntimeError(f"Frozen split is missing or changed: {path}")
    values = [
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if len(values) != EXPECTED_SPLIT_COUNTS[split_file] or len(values) != len(set(values)):
        raise RuntimeError(f"Frozen split count/uniqueness failed: {path}")
    return values


def load_cloud(data_root: Path, sample_id: str):
    path = data_root / "raw" / f"{sample_id}.npy"
    points = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
    if points.ndim != 2 or points.shape[1] != 4 or not np.isfinite(points).all():
        raise ValueError(f"Expected finite (N,4) XYZL cloud: {path}")
    xyz = points[:, :3].copy()
    label = points[:, 3].astype(np.int64, copy=False)
    if label.size == 0 or label.min() < 0 or label.max() > 1:
        raise ValueError(f"Labels outside 0/1: {path}")
    return xyz, label


def normalize_xyz(xyz: np.ndarray) -> np.ndarray:
    result = xyz.astype(np.float32, copy=True)
    result -= result.min(0, keepdims=True)
    span = result.max(0, keepdims=True)
    span[span < 1.0e-6] = 1.0
    result /= span
    return result


def augment_xyz(xyz: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    coord = xyz * np.float32(rng.uniform(0.95, 1.05))
    jitter = np.clip(rng.normal(0, 0.002, coord.shape), -0.01, 0.01)
    return (coord + jitter.astype(np.float32)).astype(np.float32, copy=False)


def voxel_votes(xyz: np.ndarray, voxel_size: float):
    grid = np.floor((xyz - xyz.min(0, keepdims=True)) / voxel_size).astype(np.int32)
    voxel_count = len(np.unique(grid, axis=0))
    ordered = np.lexsort((grid[:, 2], grid[:, 1], grid[:, 0]))
    # Every original point appears exactly once as a prediction core. Overlap is
    # added only around each core window to provide spatial context.
    return grid, [ordered], voxel_count


def _pad_patch(coord: np.ndarray, indices: np.ndarray, point_count: int):
    if len(indices) >= point_count:
        return coord[indices]
    return coord[np.resize(indices, point_count)]


def dense_eval_blocks(
    xyz: np.ndarray, voxel_size: float, point_count: int, core_points: int
):
    grid, votes, voxel_count = voxel_votes(xyz, voxel_size)
    blocks = []
    for vote_indices in votes:
        vote_grid = grid[vote_indices]
        ordered = vote_indices[
            np.lexsort((vote_grid[:, 2], vote_grid[:, 1], vote_grid[:, 0]))
        ]
        for core_start in range(0, len(ordered), core_points):
            core_end = min(core_start + core_points, len(ordered))
            extra = point_count - (core_end - core_start)
            window_start = max(0, core_start - extra // 2)
            window_end = min(
                len(ordered), core_end + extra - (core_start - window_start)
            )
            window_start = max(
                0, window_start - (point_count - (window_end - window_start))
            )
            window = ordered[window_start:window_end]
            patch = _pad_patch(xyz, window, point_count)
            patch = patch - patch[: len(window)].mean(0, keepdims=True)
            local_core = np.arange(
                core_start - window_start, core_end - window_start, dtype=np.int64
            )
            blocks.append(
                (
                    patch.astype(np.float32, copy=False),
                    ordered[core_start:core_end].astype(np.int64, copy=False),
                    local_core,
                )
            )
    return blocks, voxel_count, len(votes)


class CPS3DTrainDataset(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        split_root: str | Path,
        point_count: int,
        loop: int,
        seed: int,
        limit: int = 0,
    ):
        self.data_root = Path(data_root)
        self.sample_ids = read_split(Path(split_root), "train.txt")
        if limit:
            self.sample_ids = self.sample_ids[:limit]
        self.point_count = int(point_count)
        self.loop = int(loop)
        self.seed = int(seed)
        self.epoch = 0

    def __len__(self):
        return len(self.sample_ids) * self.loop

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __getitem__(self, index: int):
        cloud_index = index % len(self.sample_ids)
        repeat = index // len(self.sample_ids)
        xyz, label = load_cloud(self.data_root, self.sample_ids[cloud_index])
        rng = np.random.default_rng(self.seed + self.epoch * len(self) + index)
        coord = augment_xyz(normalize_xyz(xyz), rng)
        defect = np.flatnonzero(label == 1)
        if repeat == 0 and len(defect):
            center_index = defect[rng.integers(len(defect))]
        else:
            center_index = rng.integers(len(coord))
        distance = np.sum((coord - coord[center_index]) ** 2, axis=1)
        count = min(self.point_count, len(coord))
        chosen = np.argpartition(distance, count - 1)[:count]
        if count < self.point_count:
            chosen = np.resize(chosen, self.point_count)
        patch = coord[chosen]
        patch -= patch.mean(0, keepdims=True)
        return {
            "xyz": torch.from_numpy(patch.astype(np.float32, copy=False)),
            "segment": torch.from_numpy(label[chosen].astype(np.int64, copy=False)),
        }


def dense_collate(batch):
    return {
        "xyz": torch.stack([item["xyz"] for item in batch]),
        "segment": torch.stack([item["segment"] for item in batch]),
    }
