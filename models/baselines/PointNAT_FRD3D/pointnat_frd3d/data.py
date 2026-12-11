from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import NUM_CLASSES, POINT_COUNT, SEED, TRAIN_CACHE_ROOT, TRAIN_INDEX_ROOT


def read_split(split_root: str | Path, name: str) -> list[str]:
    path = Path(split_root) / name
    if not path.is_file():
        raise FileNotFoundError(path)
    return [line.strip().replace("\\", "/") for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def align_xyz(xyz: np.ndarray) -> np.ndarray:
    result = xyz.astype(np.float32, copy=True)
    result -= result.mean(axis=0, keepdims=True)
    result[:, 2] -= result[:, 2].min()
    return result


class FRD3DPointNATTrainDataset(Dataset):
    def __init__(
        self,
        split_root: str | Path,
        cache_root: str | Path = TRAIN_CACHE_ROOT,
        index_root: str | Path = TRAIN_INDEX_ROOT,
        point_count: int = POINT_COUNT,
        loop: int = 15,
        seed: int = SEED,
        limit: int = 0,
    ):
        relative = read_split(split_root, "train.txt")
        if limit > 0:
            relative = relative[:limit]
        self.relative_paths = relative
        self.paths = [Path(cache_root) / item for item in relative]
        self.index_paths = [Path(index_root) / Path(item).with_suffix(".npz") for item in relative]
        missing = [str(path) for path in self.paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing shared FRD3D cache: {missing[:3]}")
        self.point_count = int(point_count)
        self.loop = int(loop)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.paths) * self.loop

    @staticmethod
    def _candidate_indices(points: np.ndarray, center_index: int, target: int) -> np.ndarray:
        center_x, center_y = map(float, points[center_index, :2])
        y = points[:, 1]
        best = None
        for span in (2.0, 2.5, 3.0, 4.0, 6.0):
            half = span / 2
            lo = int(np.searchsorted(y, center_y - half, side="left"))
            hi = int(np.searchsorted(y, center_y + half, side="right"))
            local_x = np.asarray(points[lo:hi, 0])
            local = np.flatnonzero((local_x >= center_x - half) & (local_x <= center_x + half)) + lo
            if local.size:
                best = local
            if local.size >= target:
                return local
        return np.arange(len(points), dtype=np.int64) if best is None else best

    def __getitem__(self, item: int):
        cloud_index = item % len(self.paths)
        rng = np.random.default_rng(self.seed + self.epoch * len(self) + item)
        points = np.load(self.paths[cloud_index], mmap_mode="r", allow_pickle=False)
        if points.ndim != 2 or points.shape[1] != 5:
            raise ValueError(f"Expected cached [N,5], got {points.shape}: {self.paths[cloud_index]}")
        center_index = int(rng.integers(len(points)))
        if rng.random() < 0.5 and self.index_paths[cloud_index].is_file():
            with np.load(self.index_paths[cloud_index], allow_pickle=False) as archive:
                available = [key for key in archive.files if archive[key].size]
                if available:
                    values = archive[available[int(rng.integers(len(available)))]]
                    center_index = int(values[int(rng.integers(len(values)))])
        candidate_index = self._candidate_indices(points, center_index, max(self.point_count * 5 // 4, self.point_count))
        candidates = np.asarray(points[candidate_index], dtype=np.float32)
        center = np.asarray(points[center_index, :3], dtype=np.float32)
        if len(candidates) >= self.point_count:
            distance = np.sum((candidates[:, :3] - center[None, :]) ** 2, axis=1)
            chosen = np.argpartition(distance, self.point_count - 1)[: self.point_count]
        else:
            base = np.arange(len(candidates), dtype=np.int64)
            chosen = np.concatenate([base, rng.choice(base, self.point_count - len(base), replace=True)])
        chosen = chosen[rng.permutation(len(chosen))]
        xyz = candidates[chosen, :3].copy()
        luminance = np.clip(candidates[chosen, 3:4], 0.0, 1.0).copy()
        label = candidates[chosen, 4].astype(np.int64, copy=False)
        if label.min() < 0 or label.max() >= NUM_CLASSES:
            raise ValueError(f"Label outside 0..4: {self.paths[cloud_index]}")

        scale = np.float32(rng.uniform(0.9, 1.1))
        angle = np.float32(rng.uniform(-np.pi, np.pi))
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.asarray([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
        xyz = (xyz * scale) @ rotation.T
        xyz += np.clip(rng.normal(0.0, 0.001, xyz.shape), -0.005, 0.005).astype(np.float32)
        xyz = align_xyz(xyz)
        return {
            "pos": torch.from_numpy(xyz),
            # Official PointNAT uses channel-first point features [C, N].
            "x": torch.from_numpy(luminance.T.copy()),
            "y": torch.from_numpy(label),
        }
