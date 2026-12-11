from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import NUM_CLASSES


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_protocol(split_root: Path) -> None:
    protocol = json.loads((split_root / "protocol_sha256.json").read_text(encoding="utf-8"))
    manifest = split_root / "split_manifest.csv"
    expected = protocol["split_manifest.csv"]
    if file_sha256(manifest) != expected:
        raise RuntimeError(f"FRD3D fixed split manifest SHA256 mismatch: {manifest}")


def read_split(split_root: Path, filename: str) -> list[str]:
    verify_protocol(split_root)
    path = split_root / filename
    if not path.is_file():
        raise FileNotFoundError(path)
    return [line.strip().replace("\\", "/") for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _augment(coord: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    coord = coord.astype(np.float32, copy=True)
    if rng.random() < 0.5:
        coord[:, 0] *= -1.0
    if rng.random() < 0.5:
        coord[:, 1] *= -1.0
    coord *= np.float32(rng.uniform(0.9, 1.1))
    jitter = np.clip(rng.normal(0.0, 0.005, coord.shape), -0.02, 0.02)
    coord += jitter.astype(np.float32)
    return coord


def _random_grid_sample(
    coord: np.ndarray, feature: np.ndarray, label: np.ndarray, voxel_size: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    shifted = coord - coord.min(axis=0, keepdims=True)
    grid = np.floor(shifted / voxel_size).astype(np.int32)
    permutation = rng.permutation(len(grid))
    _, unique_position = np.unique(grid[permutation], axis=0, return_index=True)
    chosen = permutation[unique_position]
    return shifted[chosen], feature[chosen], label[chosen], grid[chosen]


class FRD3DTrainDataset(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        cache_root: str | Path,
        cache_index_root: str | Path,
        split_root: str | Path,
        split_file: str = "train.txt",
        voxel_size: float = 0.01,
        voxel_max: int = 24000,
        loop: int = 15,
        sampling_mode: str = "hybrid50",
        defect_probability: float = 0.5,
        crop_span_mm: float = 2.0,
        seed: int = 20260816,
        limit: int = 0,
    ):
        if sampling_mode not in {"hybrid50", "official_random"}:
            raise ValueError(sampling_mode)
        self.data_root = Path(data_root)
        self.cache_root = Path(cache_root)
        self.cache_index_root = Path(cache_index_root)
        self.split_root = Path(split_root)
        self.relative_paths = read_split(self.split_root, split_file)
        if limit > 0:
            self.relative_paths = self.relative_paths[:limit]
        self.source_paths = [self.data_root / relative for relative in self.relative_paths]
        self.paths = [self.cache_root / relative for relative in self.relative_paths]
        missing = [str(path) for path in self.paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing FRD3D cached files: {missing[:3]}")
        self.voxel_size = float(voxel_size)
        self.voxel_max = int(voxel_max)
        self.loop = int(loop)
        self.sampling_mode = sampling_mode
        self.defect_probability = float(defect_probability)
        self.crop_span_mm = float(crop_span_mm)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.paths) * self.loop

    def _choose_center(self, points: np.ndarray, relative: str, rng: np.random.Generator) -> int:
        if self.sampling_mode != "hybrid50" or rng.random() >= self.defect_probability:
            return int(rng.integers(len(points)))
        index_path = self.cache_index_root / Path(relative).with_suffix(".npz")
        if not index_path.is_file():
            return int(rng.integers(len(points)))
        with np.load(index_path, allow_pickle=False) as archive:
            available = [name for name in archive.files if archive[name].size]
            if not available:
                return int(rng.integers(len(points)))
            key = available[int(rng.integers(len(available)))]
            indices = archive[key]
            return int(indices[int(rng.integers(len(indices)))])

    def _candidate_indices(self, points: np.ndarray, center_index: int) -> np.ndarray:
        center_x, center_y = map(float, points[center_index, :2])
        y = points[:, 1]
        best = None
        for span in (self.crop_span_mm, 2.5, 3.0, 4.0, 6.0):
            half = span / 2.0
            lo = int(np.searchsorted(y, center_y - half, side="left"))
            hi = int(np.searchsorted(y, center_y + half, side="right"))
            local_x = np.asarray(points[lo:hi, 0])
            indices = np.flatnonzero((local_x >= center_x - half) & (local_x <= center_x + half)) + lo
            if indices.size:
                best = indices
            if indices.size >= int(self.voxel_max * 1.4):
                return indices
        return best if best is not None and best.size else np.arange(len(points), dtype=np.int64)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        data_index = index % len(self.paths)
        path = self.paths[data_index]
        relative = self.relative_paths[data_index]
        points = np.load(path, allow_pickle=False, mmap_mode="r")
        if points.ndim != 2 or points.shape[1] != 5:
            raise ValueError(f"Expected cached [N,5] in {path}, got {points.shape}")
        rng = np.random.default_rng(self.seed + self.epoch * len(self) + index)
        center_index = self._choose_center(points, relative, rng)
        candidates_index = self._candidate_indices(points, center_index)
        candidates = np.asarray(points[candidates_index], dtype=np.float32)
        local_center = int(np.flatnonzero(candidates_index == center_index)[0]) if np.any(candidates_index == center_index) else 0
        coord = _augment(candidates[:, :3], rng)
        center_coord = coord[local_center].copy()
        center_shifted = center_coord - coord.min(axis=0)
        feature = np.clip(candidates[:, 3:4], 0.0, 1.0).astype(np.float32, copy=False)
        label = candidates[:, 4].astype(np.int64, copy=False)
        coord, feature, label, grid = _random_grid_sample(coord, feature, label, self.voxel_size, rng)
        if label.size == 0 or label.min() < 0 or label.max() >= NUM_CLASSES:
            raise ValueError(f"Label outside 0..4 in {path}")
        if len(grid) > self.voxel_max:
            distance = np.sum((coord - center_shifted[None, :]) ** 2, axis=1)
            chosen = np.argpartition(distance, self.voxel_max - 1)[: self.voxel_max]
            grid, feature, label = grid[chosen], feature[chosen], label[chosen]
        order = rng.permutation(len(grid))
        grid = grid[order]
        grid -= grid.min(axis=0, keepdims=True)
        return {
            "grid_coord": torch.from_numpy(grid.astype(np.int32, copy=False)),
            "feat": torch.from_numpy(feature[order].astype(np.float32, copy=False)),
            "segment": torch.from_numpy(label[order].astype(np.int64, copy=False)),
        }


def sparse_collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    lengths = torch.tensor([item["grid_coord"].shape[0] for item in batch], dtype=torch.long)
    return {
        "grid_coord": torch.cat([item["grid_coord"] for item in batch], dim=0),
        "feat": torch.cat([item["feat"] for item in batch], dim=0),
        "segment": torch.cat([item["segment"] for item in batch], dim=0),
        "offset": torch.cumsum(lengths, dim=0),
    }
