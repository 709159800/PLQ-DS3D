from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import EXPECTED_SPLIT_HASHES, RAW_TO_PAPER6


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_split(split_root: Path, split_file: str) -> list[str]:
    path = split_root / split_file
    expected = EXPECTED_SPLIT_HASHES.get(path.name)
    if not path.is_file() or (expected and file_sha256(path) != expected):
        raise RuntimeError(f"Fixed split is missing or changed: {path}")
    return [
        line.strip().replace("\\", "/")
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_points(path: Path):
    with np.load(path, allow_pickle=False) as archive:
        points = archive["points"].astype(np.float32, copy=False)
    if points.ndim != 2 or points.shape[1] != 7:
        raise ValueError(f"Expected (N, 7), got {points.shape}: {path}")
    xyz = points[:, :3].copy()
    normal = points[:, 3:6].copy()
    raw = points[:, 6].astype(np.int64, copy=False)
    if raw.size == 0 or raw.min() < 0 or raw.max() >= len(RAW_TO_PAPER6):
        raise ValueError(f"Raw label outside 0..7: {path}")
    return xyz, normal, RAW_TO_PAPER6[raw]


def augment_xyz(xyz: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    angle = rng.uniform(-np.pi, np.pi)
    c, s = np.cos(angle), np.sin(angle)
    rotation = np.asarray([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)
    coord = xyz @ rotation.T
    if rng.random() < 0.5:
        coord[:, 0] *= -1
    if rng.random() < 0.5:
        coord[:, 1] *= -1
    coord *= np.float32(rng.uniform(0.9, 1.1))
    jitter = np.clip(rng.normal(0, 0.005, coord.shape), -0.02, 0.02)
    return (coord + jitter.astype(np.float32)).astype(np.float32, copy=False)


def voxel_votes(xyz: np.ndarray, voxel_size: float):
    shifted = xyz - xyz.min(axis=0, keepdims=True)
    grid = np.floor(shifted / voxel_size).astype(np.int32)
    _, inverse, counts = np.unique(
        grid, axis=0, return_inverse=True, return_counts=True
    )
    order = np.argsort(inverse, kind="stable")
    starts = np.cumsum(np.insert(counts, 0, 0))[:-1]
    votes = [
        order[starts + vote % counts] for vote in range(int(counts.max()))
    ]
    return grid, votes, len(counts)


def _pad_patch(
    coord: np.ndarray, indices: np.ndarray, point_count: int
) -> tuple[np.ndarray, np.ndarray]:
    if len(indices) >= point_count:
        return coord[indices], indices
    repeats = np.resize(indices, point_count)
    return coord[repeats], repeats


def dense_eval_blocks(
    xyz: np.ndarray,
    voxel_size: float,
    point_count: int,
    core_points: int,
):
    grid, votes, voxel_count = voxel_votes(xyz, voxel_size)
    blocks = []
    for vote_indices in votes:
        vote_grid = grid[vote_indices]
        sort_order = np.lexsort(
            (vote_grid[:, 2], vote_grid[:, 1], vote_grid[:, 0])
        )
        ordered = vote_indices[sort_order]
        length = len(ordered)
        for core_start in range(0, length, core_points):
            core_end = min(core_start + core_points, length)
            extra = point_count - (core_end - core_start)
            window_start = max(0, core_start - extra // 2)
            window_end = min(length, core_end + extra - (core_start - window_start))
            window_start = max(0, window_start - (point_count - (window_end - window_start)))
            window = ordered[window_start:window_end]
            patch_xyz, _ = _pad_patch(xyz, window, point_count)
            patch_xyz = patch_xyz - patch_xyz[: len(window)].mean(
                axis=0, keepdims=True
            )
            local_core = np.arange(
                core_start - window_start, core_end - window_start, dtype=np.int64
            )
            blocks.append(
                (
                    patch_xyz.astype(np.float32, copy=False),
                    ordered[core_start:core_end].astype(np.int64, copy=False),
                    local_core,
                )
            )
    return blocks, voxel_count, len(votes)


class OPTSNDTrainDataset(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        split_root: str | Path,
        point_count: int = 8192,
        loop: int = 30,
        seed: int = 107,
        limit: int = 0,
    ):
        self.data_root = Path(data_root)
        relatives = read_split(Path(split_root), "train.txt")
        if limit > 0:
            relatives = relatives[:limit]
        self.paths = [self.data_root / relative for relative in relatives]
        self.point_count = int(point_count)
        self.loop = int(loop)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self):
        return len(self.paths) * self.loop

    def __getitem__(self, index: int):
        xyz, _, label = load_points(self.paths[index % len(self.paths)])
        rng = np.random.default_rng(self.seed + self.epoch * len(self) + index)
        coord = augment_xyz(xyz, rng)
        center = coord[rng.integers(len(coord))]
        distance = np.sum((coord - center) ** 2, axis=1)
        count = min(self.point_count, len(coord))
        chosen = np.argpartition(distance, count - 1)[:count]
        if count < self.point_count:
            chosen = np.resize(chosen, self.point_count)
        patch = coord[chosen]
        patch -= patch.mean(axis=0, keepdims=True)
        return {
            "xyz": torch.from_numpy(patch.astype(np.float32, copy=False)),
            "segment": torch.from_numpy(label[chosen].astype(np.int64, copy=False)),
        }


def dense_collate(batch):
    return {
        "xyz": torch.stack([item["xyz"] for item in batch]),
        "segment": torch.stack([item["segment"] for item in batch]),
    }
