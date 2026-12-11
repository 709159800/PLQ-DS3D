from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import (
    DEFECT_CENTER_PROBABILITY,
    INFERENCE_POINT_MAX,
    JITTER_CLIP,
    JITTER_SIGMA,
    SEED,
    SPLIT_SHA256,
    TRAIN_POINT_MAX,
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


def read_split(split_root: str | Path, manifest: str) -> list[str]:
    path = Path(split_root) / manifest
    expected = SPLIT_SHA256.get(manifest)
    actual = file_sha256(path)
    if expected and actual.lower() != expected.lower():
        raise RuntimeError(f"Fixed split SHA256 mismatch: {path}: {actual}")
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def resolve_paths(
    data_root: str | Path,
    split_root: str | Path,
    manifest: str,
    limit: int = 0,
) -> list[Path]:
    names = read_split(split_root, manifest)
    if limit > 0:
        names = names[:limit]
    paths = [Path(data_root) / "raw" / f"{name}.npy" for name in names]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing CPS3D-Seg file: {missing[0]}")
    return paths


@lru_cache(maxsize=1400)
def _load_cached(path_text: str) -> np.ndarray:
    points = np.load(path_text, allow_pickle=False).astype(np.float32, copy=False)
    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError(f"Expected Nx4 CPS3D-Seg array, got {points.shape}: {path_text}")
    points.setflags(write=False)
    return points


def load_points(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    points = _load_cached(str(Path(path).resolve()))
    xyz = np.array(points[:, :3], dtype=np.float32, copy=True)
    label = np.rint(points[:, 3]).astype(np.int64)
    if label.min(initial=0) < 0 or label.max(initial=0) > 1:
        raise ValueError(f"Binary label outside 0..1: {path}")
    return xyz, label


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


def _ravel_key(discrete: np.ndarray) -> np.ndarray:
    grid = discrete.astype(np.int64, copy=True)
    grid -= grid.min(axis=0, keepdims=True)
    extent = grid.max(axis=0) + 1
    return ((grid[:, 0] * extent[1] + grid[:, 1]) * extent[2] + grid[:, 2])


def defect_priority_voxelize(
    coord: np.ndarray,
    label: np.ndarray,
    voxel_size: float,
    rng: np.random.Generator | None,
    return_inverse: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    discrete = np.floor(coord / float(voxel_size)).astype(np.int32)
    discrete -= discrete.min(axis=0, keepdims=True)
    key = _ravel_key(discrete)
    tie = (
        rng.random(len(key), dtype=np.float32)
        if rng is not None
        else np.arange(len(key), dtype=np.float32)
    )
    # Official train-mode voxelization selects one random representative from
    # each voxel. Evaluation uses a deterministic representative.
    order = np.lexsort((tie, key))
    ordered_key = key[order]
    first = np.r_[True, ordered_key[1:] != ordered_key[:-1]]
    selected = order[first]
    inverse = None
    if return_inverse:
        _, inverse = np.unique(key, return_inverse=True)
        inverse = inverse.astype(np.int64, copy=False)
    return coord[selected], label[selected], discrete[selected], inverse


def spatial_crop(
    coord: np.ndarray,
    label: np.ndarray,
    grid_coord: np.ndarray,
    point_max: int,
    defect_center_probability: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if point_max <= 0 or len(coord) <= point_max:
        return coord, label, grid_coord
    defect = np.flatnonzero(label == 1)
    if len(defect) and rng.random() < defect_center_probability:
        center_index = int(rng.choice(defect))
    else:
        center_index = int(rng.integers(0, len(coord)))
    distance2 = np.sum((coord - coord[center_index]) ** 2, axis=1)
    selected = np.argpartition(distance2, point_max - 1)[:point_max]
    return coord[selected], label[selected], grid_coord[selected]


def _rotation_matrix(axis: str, angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    if axis == "x":
        value = [[1, 0, 0], [0, cosine, -sine], [0, sine, cosine]]
    elif axis == "y":
        value = [[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]]
    elif axis == "z":
        value = [[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]]
    else:
        raise ValueError(axis)
    return np.asarray(value, dtype=np.float32)


def _random_rotate(
    coord: np.ndarray,
    rng: np.random.Generator,
    axis: str,
    angle_range: tuple[float, float],
    probability: float,
    origin_center: bool,
) -> np.ndarray:
    if rng.random() >= probability:
        return coord
    rotation = _rotation_matrix(axis, rng.uniform(*angle_range) * np.pi)
    center = (
        np.zeros(3, dtype=np.float32)
        if origin_center
        else (coord.min(axis=0) + coord.max(axis=0)) * 0.5
    )
    return ((coord - center) @ rotation.T + center).astype(np.float32)


def prepare_train_cloud(
    path: Path,
    rng: np.random.Generator,
    voxel_size: float = VOXEL_SIZE,
    point_max: int = TRAIN_POINT_MAX,
    sample_rate: float = TRAIN_SAMPLE_RATE,
    defect_center_probability: float = DEFECT_CENTER_PROBABILITY,
) -> dict:
    coord, label = load_points(path)
    coord = center_shift(coord, apply_z=True)
    if rng.random() < 0.2:
        keep = rng.choice(len(coord), int(len(coord) * 0.8), replace=False)
        coord, label = coord[keep], label[keep]
    coord = _random_rotate(coord, rng, "z", (-1.0, 1.0), 0.5, True)
    coord = _random_rotate(
        coord, rng, "x", (-1 / 64, 1 / 64), 0.5, False
    )
    coord = _random_rotate(
        coord, rng, "y", (-1 / 64, 1 / 64), 0.5, False
    )
    coord *= np.float32(rng.uniform(0.9, 1.1))
    if rng.random() < 0.5:
        coord[:, 0] *= -1
    if rng.random() < 0.5:
        coord[:, 1] *= -1
    coord += np.clip(
        rng.normal(0.0, JITTER_SIGMA, size=coord.shape),
        -JITTER_CLIP,
        JITTER_CLIP,
    ).astype(np.float32)
    coord, label, grid_coord, _ = defect_priority_voxelize(
        coord, label, voxel_size, rng, return_inverse=False
    )
    sample_max = max(1, int(len(coord) * float(sample_rate)))
    coord, label, grid_coord = spatial_crop(
        coord, label, grid_coord, sample_max, defect_center_probability, rng
    )
    coord, label, grid_coord = spatial_crop(
        coord, label, grid_coord, point_max, defect_center_probability, rng
    )
    coord = center_shift(coord, apply_z=False)
    return {
        "coord": torch.from_numpy(np.ascontiguousarray(coord)),
        "grid_coord": torch.from_numpy(np.ascontiguousarray(grid_coord)),
        "feat": torch.from_numpy(np.ascontiguousarray(coord.copy())),
        "label": torch.from_numpy(np.ascontiguousarray(label.astype(np.int64))),
        "sample_id": path.stem,
    }


def prepare_eval_cloud(path: Path, voxel_size: float = VOXEL_SIZE) -> dict:
    raw_xyz, raw_label = load_points(path)
    coord = center_shift(raw_xyz.copy(), apply_z=True)
    return _prepare_eval_arrays(
        raw_xyz, raw_label, coord, voxel_size, sample_id=path.stem
    )


def prepare_eval_cloud_augmented(
    path: Path,
    voxel_size: float = VOXEL_SIZE,
    scale: float = 1.0,
    flip_x: bool = False,
) -> dict:
    raw_xyz, raw_label = load_points(path)
    coord = center_shift(raw_xyz.copy(), apply_z=True)
    coord *= np.float32(scale)
    if flip_x:
        coord[:, 0] *= -1
    return _prepare_eval_arrays(
        raw_xyz, raw_label, coord, voxel_size, sample_id=path.stem
    )


def _prepare_eval_arrays(
    raw_xyz: np.ndarray,
    raw_label: np.ndarray,
    coord: np.ndarray,
    voxel_size: float,
    sample_id: str,
) -> dict:
    coord, voxel_label, grid_coord, inverse = defect_priority_voxelize(
        coord, raw_label, voxel_size, rng=None, return_inverse=True
    )
    return {
        "coord": coord.astype(np.float32, copy=False),
        "grid_coord": grid_coord.astype(np.int32, copy=False),
        "voxel_label": voxel_label,
        "inverse": inverse,
        "raw_xyz": raw_xyz,
        "raw_label": raw_label.astype(np.uint8, copy=False),
        "sample_id": sample_id,
    }


def deterministic_fragments(
    coord: np.ndarray,
    point_max: int = INFERENCE_POINT_MAX,
    overlap: float = 0.5,
) -> list[np.ndarray]:
    if point_max <= 0 or len(coord) <= point_max:
        return [np.arange(len(coord), dtype=np.int64)]
    order = np.lexsort((coord[:, 2], coord[:, 1], coord[:, 0]))
    stride = max(1, int(point_max * (1.0 - overlap)))
    starts = list(range(0, len(order) - point_max + 1, stride))
    final_start = len(order) - point_max
    if not starts or starts[-1] != final_start:
        starts.append(final_start)
    return [order[start : start + point_max] for start in starts]


class CPS3DSegPTv3TrainDataset(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        split_root: str | Path,
        loop: int = TRAIN_LOOP,
        seed: int = SEED,
        limit: int = 0,
    ):
        self.paths = resolve_paths(data_root, split_root, "train.txt", limit=limit)
        self.loop = int(loop)
        self.seed = int(seed)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.paths) * self.loop

    def __getitem__(self, index: int) -> dict:
        path = self.paths[index % len(self.paths)]
        rng = np.random.default_rng(
            np.random.SeedSequence([self.seed, self.epoch, index])
        )
        return prepare_train_cloud(path, rng)


def collate_clouds(samples: list[dict]) -> dict:
    counts = torch.as_tensor(
        [sample["coord"].shape[0] for sample in samples], dtype=torch.int32
    )
    return {
        "coord": torch.cat([sample["coord"] for sample in samples], dim=0),
        "grid_coord": torch.cat(
            [sample["grid_coord"] for sample in samples], dim=0
        ),
        "feat": torch.cat([sample["feat"] for sample in samples], dim=0),
        "label": torch.cat([sample["label"] for sample in samples], dim=0),
        "offset": torch.cumsum(counts, dim=0),
        "sample_id": [sample["sample_id"] for sample in samples],
    }
