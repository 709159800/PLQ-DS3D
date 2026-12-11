from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import EXPECTED_SPLIT_HASHES, RAW_TO_PAPER6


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
        line.strip().replace("\\", "/")
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def resolve_paths(
    data_root: str | Path,
    split_root: str | Path,
    split_file: str,
    limit: int = 0,
) -> list[Path]:
    paths = [Path(data_root) / item for item in read_split(split_root, split_file)]
    if limit > 0:
        paths = paths[:limit]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing OPT-SND files: {missing[:3]}")
    return paths


def load_points(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(Path(path), allow_pickle=False) as archive:
        points = archive["points"].astype(np.float32, copy=False)
    if points.ndim != 2 or points.shape[1] != 7:
        raise ValueError(f"Expected an (N, 7) points array in {path}, got {points.shape}")
    xyz = points[:, :3].copy()
    normal = points[:, 3:6].copy()
    raw_label = points[:, 6].astype(np.int64, copy=False)
    if raw_label.size == 0 or raw_label.min() < 0 or raw_label.max() >= len(RAW_TO_PAPER6):
        raise ValueError(f"Raw label outside 0..7 in {path}")
    normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(min=1e-6)
    return xyz, normal.astype(np.float32, copy=False), RAW_TO_PAPER6[raw_label]


def voxel_groups(xyz: np.ndarray, voxel_size: float):
    shifted = xyz - xyz.min(axis=0, keepdims=True)
    grid = np.floor(shifted / np.float32(voxel_size)).astype(np.int32)
    _, inverse, counts = np.unique(
        grid, axis=0, return_inverse=True, return_counts=True
    )
    order = np.argsort(inverse, kind="stable")
    starts = np.cumsum(np.insert(counts, 0, 0))[:-1]
    return grid, order, starts, counts


def random_voxel_representatives(
    xyz: np.ndarray, voxel_size: float, rng: np.random.Generator
) -> np.ndarray:
    _, order, starts, counts = voxel_groups(xyz, voxel_size)
    offsets = np.asarray([rng.integers(int(count)) for count in counts], dtype=np.int64)
    return order[starts + offsets]


def full_voxel_fragments(xyz: np.ndarray, voxel_size: float) -> list[np.ndarray]:
    _, order, starts, counts = voxel_groups(xyz, voxel_size)
    return [
        order[starts + (vote_index % counts)]
        for vote_index in range(int(counts.max()))
    ]


def align_xyz(xyz: np.ndarray) -> np.ndarray:
    aligned = xyz.astype(np.float32, copy=True)
    aligned -= aligned.mean(axis=0, keepdims=True)
    aligned[:, 2] -= aligned[:, 2].min()
    return aligned


def augment_geometry(
    xyz: np.ndarray,
    normal: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    scale = rng.uniform(0.9, 1.1, size=3).astype(np.float32)
    xyz = xyz * scale
    normal = normal / scale
    xyz = align_xyz(xyz)

    angle = np.float32(rng.uniform(-np.pi, np.pi))
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.asarray(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    xyz = xyz @ rotation.T
    normal = normal @ rotation.T
    jitter = np.clip(
        rng.normal(0.0, 0.005, size=xyz.shape), -0.02, 0.02
    ).astype(np.float32)
    xyz = xyz + jitter
    normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(min=1e-6)
    return xyz.astype(np.float32, copy=False), normal.astype(np.float32, copy=False)


def fixed_size_crop(
    xyz: np.ndarray,
    indices: np.ndarray,
    point_count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if len(indices) >= point_count:
        center_index = indices[int(rng.integers(len(indices)))]
        distance = np.sum(np.square(xyz[indices] - xyz[center_index]), axis=1)
        keep = np.argpartition(distance, point_count - 1)[:point_count]
        result = indices[keep]
    else:
        padding = rng.choice(indices, point_count - len(indices), replace=True)
        result = np.concatenate((indices, padding))
    return result[rng.permutation(point_count)]


def feature_from_geometry(xyz: np.ndarray, normal: np.ndarray) -> np.ndarray:
    local_height = xyz[:, 2:3] - xyz[:, 2:3].min()
    return np.concatenate((normal, local_height), axis=1).astype(np.float32, copy=False)


class OPTSNDPointNATTrainDataset(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        split_root: str | Path,
        voxel_size: float = 0.04,
        voxel_max: int = 24_000,
        loop: int = 10,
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
        xyz, normal, label = load_points(path)
        rng = np.random.default_rng(self.seed + self.epoch * len(self) + index)
        representatives = random_voxel_representatives(xyz, self.voxel_size, rng)
        chosen = fixed_size_crop(xyz, representatives, self.voxel_max, rng)
        xyz, normal = augment_geometry(xyz[chosen], normal[chosen], rng)
        feature = feature_from_geometry(xyz, normal)
        return {
            "pos": torch.from_numpy(xyz),
            "x": torch.from_numpy(feature.T.copy()),
            "y": torch.from_numpy(label[chosen].astype(np.int64, copy=False)),
            "sample": path.stem,
        }


def deterministic_tiles(
    xyz: np.ndarray,
    indices: np.ndarray,
    point_count: int = 24_000,
    overlap: float = 0.5,
) -> list[np.ndarray]:
    if len(indices) <= point_count:
        return [indices]
    selected = xyz[indices]
    order = np.lexsort((selected[:, 2], selected[:, 1], selected[:, 0]))
    ordered = indices[order]
    stride = max(1, int(point_count * (1.0 - overlap)))
    starts = list(range(0, len(ordered) - point_count + 1, stride))
    final_start = len(ordered) - point_count
    if not starts or starts[-1] != final_start:
        starts.append(final_start)
    return [ordered[start : start + point_count] for start in starts]


def prepare_eval_tile(
    aligned_xyz: np.ndarray,
    normal: np.ndarray,
    raw_indices: np.ndarray,
    point_count: int = 24_000,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray, int]:
    valid_count = len(raw_indices)
    if valid_count == 0:
        raise ValueError("Evaluation tile is empty")
    if valid_count < point_count:
        padding = np.resize(raw_indices, point_count - valid_count)
        model_indices = np.concatenate((raw_indices, padding))
    else:
        model_indices = raw_indices
    tile_xyz = aligned_xyz[model_indices].astype(np.float32, copy=False)
    tile_normal = normal[model_indices].astype(np.float32, copy=False)
    tile_feature = np.concatenate((tile_normal, tile_xyz[:, 2:3]), axis=1).astype(
        np.float32, copy=False
    )
    return (
        torch.from_numpy(tile_xyz),
        torch.from_numpy(tile_feature.T.copy()),
        raw_indices,
        valid_count,
    )
