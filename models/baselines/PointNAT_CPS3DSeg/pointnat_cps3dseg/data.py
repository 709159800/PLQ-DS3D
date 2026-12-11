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
    if expected and file_sha256(path) != expected:
        raise RuntimeError(f"Fixed split SHA256 mismatch: {path}")
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def resolve_paths(
    data_root: str | Path,
    split_root: str | Path,
    split_file: str,
    limit: int = 0,
) -> list[Path]:
    names = read_split(split_root, split_file)
    if limit > 0:
        names = names[:limit]
    paths = [Path(data_root) / "raw" / f"{name}.npy" for name in names]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing CPS3D-Seg files: {missing[:3]}")
    return paths


def load_points(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    points = np.load(Path(path), allow_pickle=False).astype(np.float32, copy=False)
    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError(f"Expected an (N, 4) array in {path}, got {points.shape}")
    xyz = points[:, :3].copy()
    label = points[:, 3].astype(np.int64, copy=False)
    if label.size == 0 or label.min() < 0 or label.max() > 1:
        raise ValueError(f"Binary label outside 0..1 in {path}")
    return xyz, label


def normalize_xyz(xyz: np.ndarray) -> np.ndarray:
    normalized = xyz.astype(np.float32, copy=True)
    normalized -= normalized.min(axis=0, keepdims=True)
    span = normalized.max(axis=0, keepdims=True)
    span[span < 1e-6] = 1.0
    normalized /= span
    return normalized


def defect_priority_voxel_representatives(
    normalized_xyz: np.ndarray,
    label: np.ndarray,
    voxel_size: float,
    rng: np.random.Generator,
) -> np.ndarray:
    grid = np.floor(normalized_xyz / np.float32(voxel_size)).astype(np.int32)
    _, inverse, counts = np.unique(
        grid, axis=0, return_inverse=True, return_counts=True
    )
    order = np.argsort(inverse, kind="stable")
    starts = np.cumsum(np.insert(counts, 0, 0))[:-1]
    offsets = np.asarray([rng.integers(int(count)) for count in counts], dtype=np.int64)
    selected = order[starts + offsets]

    defect_indices = np.flatnonzero(label == 1)
    if defect_indices.size:
        shuffled = defect_indices[rng.permutation(len(defect_indices))]
        defect_groups = inverse[shuffled]
        unique_groups, first = np.unique(defect_groups, return_index=True)
        selected[unique_groups] = shuffled[first]
    return selected


def fixed_size_crop(
    xyz: np.ndarray,
    label: np.ndarray,
    indices: np.ndarray,
    point_count: int,
    defect_center_probability: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if len(indices) >= point_count:
        defect_candidates = indices[label[indices] == 1]
        if defect_candidates.size and rng.random() < defect_center_probability:
            center_index = int(rng.choice(defect_candidates))
        else:
            center_index = int(rng.choice(indices))
        distance = np.sum(np.square(xyz[indices] - xyz[center_index]), axis=1)
        keep = np.argpartition(distance, point_count - 1)[:point_count]
        result = indices[keep]
    else:
        padding = rng.choice(indices, point_count - len(indices), replace=True)
        result = np.concatenate((indices, padding))
    return result[rng.permutation(point_count)]


def augment_xyz(
    xyz: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    scale = rng.uniform(0.9, 1.1, size=3).astype(np.float32)
    xyz = xyz * scale
    xyz -= xyz.mean(axis=0, keepdims=True)
    xyz[:, 2] -= xyz[:, 2].min()
    angle = np.float32(rng.uniform(-np.pi, np.pi))
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.asarray(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    xyz = xyz @ rotation.T
    jitter = np.clip(
        rng.normal(0.0, 0.005, size=xyz.shape), -0.02, 0.02
    ).astype(np.float32)
    return (xyz + jitter).astype(np.float32, copy=False)


class CPS3DSegPointNATTrainDataset(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        split_root: str | Path,
        voxel_size: float = 0.0025,
        voxel_max: int = 24_000,
        loop: int = 10,
        defect_center_probability: float = 0.5,
        seed: int = 1111,
        limit: int = 0,
    ):
        self.paths = resolve_paths(data_root, split_root, "train.txt", limit=limit)
        self.voxel_size = float(voxel_size)
        self.voxel_max = int(voxel_max)
        self.loop = int(loop)
        self.defect_center_probability = float(defect_center_probability)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.paths) * self.loop

    def __getitem__(self, index: int):
        path = self.paths[index % len(self.paths)]
        xyz, label = load_points(path)
        normalized = normalize_xyz(xyz)
        rng = np.random.default_rng(self.seed + self.epoch * len(self) + index)
        representatives = defect_priority_voxel_representatives(
            normalized, label, self.voxel_size, rng
        )
        chosen = fixed_size_crop(
            normalized,
            label,
            representatives,
            self.voxel_max,
            self.defect_center_probability,
            rng,
        )
        position = augment_xyz(normalized[chosen], rng)
        feature = position[:, 2:3].T.copy()
        return {
            "pos": torch.from_numpy(position),
            "x": torch.from_numpy(feature),
            "y": torch.from_numpy(label[chosen].astype(np.int64, copy=False)),
            "sample": path.stem,
        }


def deterministic_tiles(
    normalized_xyz: np.ndarray,
    point_count: int = 24_000,
    overlap: float = 0.5,
) -> list[np.ndarray]:
    indices = np.arange(len(normalized_xyz), dtype=np.int64)
    if len(indices) <= point_count:
        return [indices]
    order = np.lexsort(
        (normalized_xyz[:, 2], normalized_xyz[:, 1], normalized_xyz[:, 0])
    )
    ordered = indices[order]
    stride = max(1, int(point_count * (1.0 - overlap)))
    starts = list(range(0, len(ordered) - point_count + 1, stride))
    final_start = len(ordered) - point_count
    if not starts or starts[-1] != final_start:
        starts.append(final_start)
    return [ordered[start : start + point_count] for start in starts]


def prepare_eval_tile(
    normalized_xyz: np.ndarray,
    raw_indices: np.ndarray,
    point_count: int = 24_000,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, int]:
    valid_count = len(raw_indices)
    if valid_count < point_count:
        padding = np.resize(raw_indices, point_count - valid_count)
        model_indices = np.concatenate((raw_indices, padding))
    else:
        model_indices = raw_indices
    position = normalized_xyz[model_indices].astype(np.float32, copy=False)
    feature = position[:, 2:3].T.copy()
    return (
        torch.from_numpy(position),
        torch.from_numpy(feature),
        raw_indices,
        valid_count,
    )
