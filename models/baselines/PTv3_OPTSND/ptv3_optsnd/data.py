from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import (
    POINT_MAX,
    RAW_TO_PAPER,
    SEED,
    TRAIN_LOOP,
    TRAIN_SAMPLE_RATE,
    VOXEL_SIZE,
)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def resolve_paths(
    data_root: str | Path,
    split_root: str | Path,
    manifest: str,
    limit: int = 0,
) -> list[Path]:
    data_root = Path(data_root)
    manifest_path = Path(split_root) / manifest
    relative_paths = [
        line.strip()
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    paths = [data_root.joinpath(*relative.split("/")) for relative in relative_paths]
    if limit > 0:
        paths = paths[:limit]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing OPT-SND file, first missing: {missing[0]}")
    return paths


@lru_cache(maxsize=256)
def _load_cached(path_text: str) -> np.ndarray:
    with np.load(path_text) as archive:
        points = np.asarray(archive["points"], dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 7:
        raise ValueError(f"Expected Nx7 points in {path_text}, got {points.shape}")
    points.setflags(write=False)
    return points


def load_points(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    points = _load_cached(str(Path(path).resolve()))
    coord = np.array(points[:, :3], dtype=np.float32, copy=True)
    normal = np.array(points[:, 3:6], dtype=np.float32, copy=True)
    raw_label = np.rint(points[:, 6]).astype(np.int64)
    if raw_label.min(initial=0) < 0 or raw_label.max(initial=0) >= len(RAW_TO_PAPER):
        raise ValueError(f"Raw label outside [0, 7] in {path}")
    return coord, normal, RAW_TO_PAPER[raw_label]


def center_shift(coord: np.ndarray, apply_z: bool) -> np.ndarray:
    minimum = coord.min(axis=0)
    maximum = coord.max(axis=0)
    shift = np.asarray(
        [
            (minimum[0] + maximum[0]) * 0.5,
            (minimum[1] + maximum[1]) * 0.5,
            minimum[2] if apply_z else 0.0,
        ],
        dtype=np.float32,
    )
    return coord - shift


def _ravel_key(grid_coord: np.ndarray) -> np.ndarray:
    grid = grid_coord.astype(np.int64, copy=True)
    grid -= grid.min(axis=0, keepdims=True)
    extent = grid.max(axis=0).astype(np.int64) + 1
    return ((grid[:, 0] * extent[1] + grid[:, 1]) * extent[2] + grid[:, 2])


def voxelize(
    coord: np.ndarray,
    normal: np.ndarray,
    label: np.ndarray,
    voxel_size: float,
    rng: np.random.Generator | None,
    return_inverse: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    scaled = coord / np.float32(voxel_size)
    grid_coord = np.floor(scaled).astype(np.int32)
    grid_coord -= grid_coord.min(axis=0, keepdims=True)
    key = _ravel_key(grid_coord)
    idx_sort = np.argsort(key, kind="stable")
    key_sort = key[idx_sort]
    _, first, counts = np.unique(
        key_sort, return_index=True, return_counts=True
    )
    if rng is None:
        selected_sorted = first
    else:
        selected_sorted = first + np.asarray(
            [rng.integers(0, count) for count in counts], dtype=np.int64
        )
    selected = idx_sort[selected_sorted]
    inverse = None
    if return_inverse:
        _, inverse = np.unique(key, return_inverse=True)
        inverse = inverse.astype(np.int64, copy=False)
    return (
        coord[selected],
        normal[selected],
        label[selected],
        grid_coord[selected],
        inverse,
    )


def _rotation_matrix(axis: str, angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    if axis == "x":
        value = [[1, 0, 0], [0, cosine, -sine], [0, sine, cosine]]
    elif axis == "y":
        value = [[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]]
    elif axis == "z":
        value = [[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]]
    else:
        raise ValueError(f"Unsupported rotation axis: {axis}")
    return np.asarray(value, dtype=np.float32)


def _random_rotate(
    coord: np.ndarray,
    normal: np.ndarray,
    rng: np.random.Generator,
    axis: str,
    angle_range: tuple[float, float],
    probability: float,
    origin_center: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if rng.random() >= probability:
        return coord, normal
    angle = rng.uniform(*angle_range) * np.pi
    rotation = _rotation_matrix(axis, angle)
    center = (
        np.zeros(3, dtype=np.float32)
        if origin_center
        else (coord.min(axis=0) + coord.max(axis=0)) * 0.5
    )
    coord = (coord - center) @ rotation.T + center
    normal = normal @ rotation.T
    return coord.astype(np.float32), normal.astype(np.float32)


def sphere_crop(
    coord: np.ndarray,
    normal: np.ndarray,
    label: np.ndarray,
    grid_coord: np.ndarray,
    rng: np.random.Generator,
    point_max: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(coord) <= point_max:
        return coord, normal, label, grid_coord
    center = coord[int(rng.integers(0, len(coord)))]
    distance2 = np.sum(np.square(coord - center), axis=1)
    selected = np.argpartition(distance2, point_max - 1)[:point_max]
    return coord[selected], normal[selected], label[selected], grid_coord[selected]


def prepare_train_cloud(
    path: Path,
    rng: np.random.Generator,
    voxel_size: float = VOXEL_SIZE,
    sample_rate: float = TRAIN_SAMPLE_RATE,
    point_max: int = POINT_MAX,
) -> dict:
    coord, normal, label = load_points(path)
    coord = center_shift(coord, apply_z=True)

    if rng.random() < 0.2:
        keep = rng.choice(len(coord), int(len(coord) * 0.8), replace=False)
        coord, normal, label = coord[keep], normal[keep], label[keep]

    coord, normal = _random_rotate(
        coord, normal, rng, "z", (-1.0, 1.0), 0.5, origin_center=True
    )
    coord, normal = _random_rotate(
        coord, normal, rng, "x", (-1 / 64, 1 / 64), 0.5, origin_center=False
    )
    coord, normal = _random_rotate(
        coord, normal, rng, "y", (-1 / 64, 1 / 64), 0.5, origin_center=False
    )
    coord *= np.float32(rng.uniform(0.9, 1.1))
    if rng.random() < 0.5:
        coord[:, 0] *= -1
        normal[:, 0] *= -1
    if rng.random() < 0.5:
        coord[:, 1] *= -1
        normal[:, 1] *= -1
    coord += np.clip(
        rng.normal(0.0, 0.00625, size=coord.shape), -0.025, 0.025
    ).astype(np.float32)

    coord, normal, label, grid_coord, _ = voxelize(
        coord, normal, label, voxel_size, rng, return_inverse=False
    )
    sample_max = max(1, int(len(coord) * float(sample_rate)))
    coord, normal, label, grid_coord = sphere_crop(
        coord, normal, label, grid_coord, rng, sample_max
    )
    coord, normal, label, grid_coord = sphere_crop(
        coord, normal, label, grid_coord, rng, int(point_max)
    )
    coord = center_shift(coord, apply_z=False)
    feature = np.concatenate([coord, normal], axis=1).astype(np.float32, copy=False)
    return {
        "coord": torch.from_numpy(np.ascontiguousarray(coord)),
        "grid_coord": torch.from_numpy(np.ascontiguousarray(grid_coord)),
        "feat": torch.from_numpy(np.ascontiguousarray(feature)),
        "label": torch.from_numpy(np.ascontiguousarray(label.astype(np.int64))),
        "sample_id": path.stem,
    }


def prepare_eval_cloud(
    path: Path,
    voxel_size: float = VOXEL_SIZE,
    scale: float = 1.0,
    flip: bool = False,
) -> dict:
    raw_xyz, raw_normal, raw_label = load_points(path)
    coord = center_shift(raw_xyz.copy(), apply_z=True)
    coord *= np.float32(scale)
    normal = raw_normal.copy()
    if flip:
        coord[:, 0] *= -1
        normal[:, 0] *= -1
    coord, normal, voxel_label, grid_coord, inverse = voxelize(
        coord, normal, raw_label, voxel_size, rng=None, return_inverse=True
    )
    coord = center_shift(coord, apply_z=False)
    feature = np.concatenate([coord, normal], axis=1).astype(np.float32, copy=False)
    return {
        "coord": torch.from_numpy(np.ascontiguousarray(coord)),
        "grid_coord": torch.from_numpy(np.ascontiguousarray(grid_coord)),
        "feat": torch.from_numpy(np.ascontiguousarray(feature)),
        "label": torch.from_numpy(
            np.ascontiguousarray(voxel_label.astype(np.int64))
        ),
        "inverse": inverse,
        "raw_xyz": raw_xyz,
        "raw_normal": raw_normal,
        "raw_label": raw_label.astype(np.uint8, copy=False),
        "sample_id": path.stem,
        "path": path,
    }


class OPTSNDPTv3TrainDataset(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        split_root: str | Path,
        voxel_size: float = VOXEL_SIZE,
        sample_rate: float = TRAIN_SAMPLE_RATE,
        point_max: int = POINT_MAX,
        loop: int = TRAIN_LOOP,
        seed: int = SEED,
        limit: int = 0,
    ):
        self.paths = resolve_paths(data_root, split_root, "train.txt", limit=limit)
        self.voxel_size = float(voxel_size)
        self.sample_rate = float(sample_rate)
        self.point_max = int(point_max)
        self.loop = int(loop)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.paths) * self.loop

    def __getitem__(self, index: int) -> dict:
        path = self.paths[index % len(self.paths)]
        sequence = np.random.SeedSequence([self.seed, self.epoch, index])
        return prepare_train_cloud(
            path,
            np.random.default_rng(sequence),
            voxel_size=self.voxel_size,
            sample_rate=self.sample_rate,
            point_max=self.point_max,
        )


def collate_clouds(samples: list[dict]) -> dict:
    counts = torch.as_tensor(
        [sample["coord"].shape[0] for sample in samples], dtype=torch.int32
    )
    return {
        "coord": torch.cat([sample["coord"] for sample in samples], dim=0),
        "grid_coord": torch.cat([sample["grid_coord"] for sample in samples], dim=0),
        "feat": torch.cat([sample["feat"] for sample in samples], dim=0),
        "label": torch.cat([sample["label"] for sample in samples], dim=0),
        "offset": torch.cumsum(counts, dim=0),
        "sample_id": [sample["sample_id"] for sample in samples],
    }

