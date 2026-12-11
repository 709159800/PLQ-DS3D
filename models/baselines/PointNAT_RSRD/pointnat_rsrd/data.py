from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import EXPECTED_SPLIT_HASHES


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_split(split_root: str | Path, split_file: str) -> list[str]:
    path = Path(split_root) / split_file
    if not path.is_file():
        raise FileNotFoundError(path)
    expected = EXPECTED_SPLIT_HASHES.get(path.name)
    if expected and file_sha256(path).lower() != expected:
        raise RuntimeError(f"Fixed split SHA256 mismatch: {path}")
    rows = [
        line.strip().replace("\\", "/")
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if len(rows) != len(set(rows)):
        raise RuntimeError(f"Duplicate RSRD entries in {path}")
    return rows


def resolve_paths(
    data_root: str | Path,
    split_root: str | Path,
    split_file: str,
    limit: int = 0,
) -> list[Path]:
    rows = read_split(split_root, split_file)
    if limit > 0:
        rows = rows[:limit]
    paths = [Path(data_root) / row for row in rows]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing project-local RSRD file: {missing[0]}")
    return paths


def load_cloud(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(Path(path), allow_pickle=False).astype(np.float32, copy=False)
    if data.ndim != 2 or data.shape[1] != 4:
        raise ValueError(f"Expected RSRD XYZL array (N, 4), got {data.shape}: {path}")
    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite RSRD values: {path}")
    xyz = np.ascontiguousarray(data[:, :3], dtype=np.float32)
    label = np.rint(data[:, 3]).astype(np.int64)
    if label.size == 0 or label.min() < 0 or label.max() > 1:
        raise ValueError(f"Binary label outside 0..1: {path}")
    return xyz, label


def align_metric_xyz(raw_xyz: np.ndarray) -> np.ndarray:
    xyz = raw_xyz.astype(np.float32, copy=True)
    xyz -= xyz.mean(axis=0, keepdims=True)
    xyz[:, 2] -= xyz[:, 2].min()
    return np.ascontiguousarray(xyz)


def voxel_groups(
    aligned_xyz: np.ndarray, voxel_size: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    shifted = aligned_xyz - aligned_xyz.min(axis=0, keepdims=True)
    grid = np.floor(shifted / np.float32(voxel_size)).astype(np.int32)
    _, inverse, counts = np.unique(
        grid, axis=0, return_inverse=True, return_counts=True
    )
    order = np.argsort(inverse, kind="stable")
    starts = np.cumsum(np.insert(counts, 0, 0))[:-1]
    return inverse.astype(np.int64), counts.astype(np.int64), order, starts


def random_voxel_representatives(
    aligned_xyz: np.ndarray,
    voxel_size: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    inverse, counts, order, starts = voxel_groups(aligned_xyz, voxel_size)
    offsets = np.asarray(
        [rng.integers(int(count)) for count in counts], dtype=np.int64
    )
    representatives = order[starts + offsets]
    return representatives, inverse


def fixed_size_official_crop(
    xyz: np.ndarray,
    indices: np.ndarray,
    point_count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if len(indices) >= point_count:
        center = int(rng.choice(indices))
        distance = np.sum(np.square(xyz[indices] - xyz[center]), axis=1)
        keep = np.argpartition(distance, point_count - 1)[:point_count]
        chosen = indices[keep]
    else:
        padding = rng.choice(indices, point_count - len(indices), replace=True)
        chosen = np.concatenate((indices, padding))
    return chosen[rng.permutation(point_count)]


def augment_xyz(xyz: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    position = xyz.astype(np.float32, copy=True)
    position *= rng.uniform(0.9, 1.1, size=3).astype(np.float32)
    position -= position.mean(axis=0, keepdims=True)
    position[:, 2] -= position[:, 2].min()
    angle = np.float32(rng.uniform(-np.pi, np.pi))
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.asarray(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    position = position @ rotation.T
    jitter = np.clip(
        rng.normal(0.0, 0.005, size=position.shape), -0.02, 0.02
    ).astype(np.float32)
    return np.ascontiguousarray(position + jitter, dtype=np.float32)


class RSRDPointNATTrainDataset(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        split_root: str | Path,
        voxel_size: float = 0.01,
        voxel_max: int = 8192,
        loop: int = 5,
        seed: int = 1111,
        limit: int = 0,
    ):
        self.paths = resolve_paths(data_root, split_root, "train.txt", limit=limit)
        self.voxel_size = float(voxel_size)
        self.voxel_max = int(voxel_max)
        self.loop = int(loop)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.paths) * self.loop

    def __getitem__(self, index: int):
        path = self.paths[index % len(self.paths)]
        raw_xyz, label = load_cloud(path)
        aligned = align_metric_xyz(raw_xyz)
        rng = np.random.default_rng(self.seed + self.epoch * len(self) + index)
        representatives, _ = random_voxel_representatives(
            aligned, self.voxel_size, rng
        )
        chosen = fixed_size_official_crop(
            aligned, representatives, self.voxel_max, rng
        )
        position = augment_xyz(aligned[chosen], rng)
        return {
            "pos": torch.from_numpy(position),
            "x": torch.from_numpy(position[:, 2:3].T.copy()),
            "y": torch.from_numpy(label[chosen].astype(np.int64, copy=False)),
            "sample": path.stem,
        }


def prepare_complete_eval_cloud(
    path: str | Path,
    voxel_size: float = 0.01,
    seed: int = 1111,
) -> dict:
    sample_path = Path(path)
    raw_xyz, target = load_cloud(sample_path)
    aligned = align_metric_xyz(raw_xyz)
    stable = int(hashlib.sha256(sample_path.stem.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed + stable)
    representatives, inverse = random_voxel_representatives(
        aligned, voxel_size, rng
    )
    position = np.ascontiguousarray(aligned[representatives], dtype=np.float32)
    return {
        "raw_xyz": raw_xyz,
        "target": target,
        "position": torch.from_numpy(position),
        "feature": torch.from_numpy(position[:, 2:3].T.copy()),
        "inverse": inverse,
        "representatives": representatives,
    }
