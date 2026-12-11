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
    if file_sha256(manifest) != protocol["split_manifest.csv"]:
        raise RuntimeError(f"FRD3D fixed split manifest changed: {manifest}")


def read_split(split_root: Path, filename: str) -> list[str]:
    verify_protocol(split_root)
    return [
        line.strip().replace("\\", "/")
        for line in (split_root / filename).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _augment_xyz(coord: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    coord = coord.astype(np.float32, copy=True)
    if rng.random() < 0.5:
        coord[:, 0] *= -1.0
    if rng.random() < 0.5:
        coord[:, 1] *= -1.0
    coord *= np.float32(rng.uniform(0.9, 1.1))
    coord += np.clip(rng.normal(0.0, 0.005, coord.shape), -0.02, 0.02).astype(np.float32)
    return coord


class FRD3DDenseTrainDataset(Dataset):
    """Hybrid50 8192-point blocks from the immutable 0.01-mm cache.

    The cache stores [x,y,z,luminance,label], but this dataset deliberately
    returns XYZ and label only. Luminance is never exposed to 3D-GCN.
    """

    def __init__(
        self,
        cache_root: str | Path,
        cache_index_root: str | Path,
        split_root: str | Path,
        point_count: int = 8192,
        loop: int = 30,
        defect_probability: float = 0.5,
        crop_span_mm: float = 2.0,
        seed: int = 20260816,
        limit: int = 0,
    ):
        self.cache_root = Path(cache_root)
        self.cache_index_root = Path(cache_index_root)
        self.split_root = Path(split_root)
        self.relatives = read_split(self.split_root, "train.txt")
        if limit > 0:
            self.relatives = self.relatives[:limit]
        self.paths = [self.cache_root / relative for relative in self.relatives]
        missing = [str(path) for path in self.paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing cache: {missing[:3]}")
        self.point_count = int(point_count)
        self.loop = int(loop)
        self.defect_probability = float(defect_probability)
        self.crop_span_mm = float(crop_span_mm)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.paths) * self.loop

    def _choose_center(self, points: np.ndarray, relative: str, rng: np.random.Generator) -> int:
        if rng.random() >= self.defect_probability:
            return int(rng.integers(len(points)))
        index_path = self.cache_index_root / Path(relative).with_suffix(".npz")
        if not index_path.is_file():
            return int(rng.integers(len(points)))
        with np.load(index_path, allow_pickle=False) as archive:
            available = [name for name in archive.files if archive[name].size]
            if not available:
                return int(rng.integers(len(points)))
            values = archive[available[int(rng.integers(len(available)))]]
            return int(values[int(rng.integers(len(values)))])

    def _candidate_indices(self, points: np.ndarray, center_index: int) -> np.ndarray:
        cx, cy = map(float, points[center_index, :2])
        y = points[:, 1]
        best = None
        for span in (self.crop_span_mm, 2.5, 3.0, 4.0, 6.0):
            half = span / 2.0
            lo = int(np.searchsorted(y, cy - half, side="left"))
            hi = int(np.searchsorted(y, cy + half, side="right"))
            local_x = np.asarray(points[lo:hi, 0])
            indices = np.flatnonzero((local_x >= cx - half) & (local_x <= cx + half)) + lo
            if indices.size:
                best = indices
            if indices.size >= int(self.point_count * 1.4):
                return indices
        return best if best is not None and best.size else np.arange(len(points), dtype=np.int64)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        data_index = index % len(self.paths)
        points = np.load(self.paths[data_index], allow_pickle=False, mmap_mode="r")
        if points.ndim != 2 or points.shape[1] != 5:
            raise ValueError(f"Expected cached [N,5], got {points.shape}: {self.paths[data_index]}")
        rng = np.random.default_rng(self.seed + self.epoch * len(self) + index)
        center_index = self._choose_center(points, self.relatives[data_index], rng)
        candidate_index = self._candidate_indices(points, center_index)
        candidates = np.asarray(points[candidate_index], dtype=np.float32)
        local_center = int(np.flatnonzero(candidate_index == center_index)[0]) if np.any(candidate_index == center_index) else 0
        coord = _augment_xyz(candidates[:, :3], rng)
        center = coord[local_center]
        distance = np.sum((coord - center[None, :]) ** 2, axis=1)
        count = min(self.point_count, len(coord))
        chosen = np.argpartition(distance, count - 1)[:count]
        if count < self.point_count:
            chosen = np.resize(chosen, self.point_count)
        chosen = chosen[rng.permutation(len(chosen))]
        patch = coord[chosen]
        patch -= patch.mean(axis=0, keepdims=True)
        label = candidates[chosen, 4].astype(np.int64, copy=False)
        if label.size == 0 or label.min() < 0 or label.max() >= NUM_CLASSES:
            raise ValueError(f"Label outside 0..4: {self.paths[data_index]}")
        return {
            "xyz": torch.from_numpy(patch.astype(np.float32, copy=False)),
            "segment": torch.from_numpy(label),
        }


def dense_collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {
        "xyz": torch.stack([item["xyz"] for item in batch]),
        "segment": torch.stack([item["segment"] for item in batch]),
    }

