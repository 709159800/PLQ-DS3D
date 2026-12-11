from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import scipy.interpolate
import scipy.ndimage
import torch
from torch.utils.data import Dataset

from .constants import EXPECTED_SPLIT_HASHES, RAW_TO_PAPER6


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_split_file(path: Path) -> None:
    expected = EXPECTED_SPLIT_HASHES.get(path.name)
    if expected and file_sha256(path) != expected:
        raise RuntimeError(f"Fixed split SHA256 mismatch: {path}")


def read_split(split_root: Path, split_file: str) -> list[str]:
    path = split_root / split_file
    if not path.is_file():
        raise FileNotFoundError(path)
    verify_split_file(path)
    return [
        line.strip().replace("\\", "/")
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_points(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        points = archive["points"].astype(np.float32, copy=False)
    if points.ndim != 2 or points.shape[1] != 7:
        raise ValueError(f"Expected (N, 7) points in {path}, got {points.shape}")
    xyz = points[:, :3].copy()
    normal = points[:, 3:6].copy()
    raw = points[:, 6].astype(np.int64, copy=False)
    if raw.size == 0 or raw.min() < 0 or raw.max() >= len(RAW_TO_PAPER6):
        raise ValueError(f"Raw label outside 0..7 in {path}")
    return xyz, normal, RAW_TO_PAPER6[raw]


def voxel_groups(coord: np.ndarray, voxel_size: float):
    scaled = coord / np.float32(voxel_size)
    grid = np.floor(scaled).astype(np.int32)
    min_grid = grid.min(axis=0, keepdims=True)
    grid -= min_grid
    shifted = coord - min_grid.astype(np.float32) * np.float32(voxel_size)
    _, inverse, counts = np.unique(
        grid, axis=0, return_inverse=True, return_counts=True
    )
    order = np.argsort(inverse, kind="stable")
    starts = np.cumsum(np.insert(counts, 0, 0))[:-1]
    return shifted, grid, order, starts, counts


def center_shift(coord: np.ndarray, apply_z: bool) -> np.ndarray:
    coord = coord.copy()
    minimum = coord.min(axis=0)
    maximum = coord.max(axis=0)
    shift = np.asarray(
        [
            (minimum[0] + maximum[0]) / 2.0,
            (minimum[1] + maximum[1]) / 2.0,
            minimum[2] if apply_z else 0.0,
        ],
        dtype=np.float32,
    )
    coord -= shift
    return coord


def rotation_matrix(axis: str, angle: float) -> np.ndarray:
    cosine, sine = np.cos(angle), np.sin(angle)
    if axis == "x":
        matrix = [[1, 0, 0], [0, cosine, -sine], [0, sine, cosine]]
    elif axis == "y":
        matrix = [[cosine, 0, sine], [0, 1, 0], [-sine, 0, cosine]]
    elif axis == "z":
        matrix = [[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]]
    else:
        raise ValueError(f"Unsupported rotation axis: {axis}")
    return np.asarray(matrix, dtype=np.float32)


def rotate_points(
    coord: np.ndarray,
    normal: np.ndarray,
    axis: str,
    angle: float,
    center: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rotation = rotation_matrix(axis, angle)
    coord = (coord - center) @ rotation.T + center
    normal = normal @ rotation.T
    return coord, normal


def elastic_distortion(
    coord: np.ndarray,
    granularity: float,
    magnitude: float,
    rng: np.random.Generator,
) -> np.ndarray:
    blur_x = np.ones((3, 1, 1, 1), dtype=np.float32) / 3.0
    blur_y = np.ones((1, 3, 1, 1), dtype=np.float32) / 3.0
    blur_z = np.ones((1, 1, 3, 1), dtype=np.float32) / 3.0
    minimum = coord.min(axis=0)
    noise_dim = ((coord - minimum).max(axis=0) // granularity).astype(int) + 3
    noise = rng.normal(size=(*noise_dim.tolist(), 3)).astype(np.float32)
    for _ in range(2):
        noise = scipy.ndimage.convolve(noise, blur_x, mode="constant", cval=0)
        noise = scipy.ndimage.convolve(noise, blur_y, mode="constant", cval=0)
        noise = scipy.ndimage.convolve(noise, blur_z, mode="constant", cval=0)
    axes = [
        np.linspace(start, stop, count)
        for start, stop, count in zip(
            minimum - granularity,
            minimum + granularity * (noise_dim - 2),
            noise_dim,
        )
    ]
    interpolation = scipy.interpolate.RegularGridInterpolator(
        axes, noise, bounds_error=False, fill_value=0
    )
    return (coord + interpolation(coord) * magnitude).astype(np.float32, copy=False)


def random_sphere_crop(
    coord: np.ndarray,
    indices: np.ndarray,
    point_max: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if len(indices) <= point_max:
        return indices
    center = coord[indices[rng.integers(len(indices))]]
    distance = np.sum(np.square(coord[indices] - center), axis=1)
    keep = np.argpartition(distance, point_max - 1)[:point_max]
    return indices[keep]


def official_geometric_augmentation(
    coord: np.ndarray,
    normal: np.ndarray,
    label: np.ndarray,
    rng: np.random.Generator,
    cfg: dict,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coord = center_shift(coord, apply_z=True)
    if rng.random() < float(cfg["random_dropout_application_ratio"]):
        keep_count = int(len(coord) * (1.0 - float(cfg["random_dropout_ratio"])))
        keep = rng.choice(len(coord), keep_count, replace=False)
        coord, normal, label = coord[keep], normal[keep], label[keep]
    rotate_probability = float(cfg["rotate_probability"])
    if rng.random() < rotate_probability:
        angle = rng.uniform(*cfg["rotate_z"]) * np.pi
        coord, normal = rotate_points(
            coord, normal, "z", angle, np.zeros(3, dtype=np.float32)
        )
    for axis in ("x", "y"):
        if rng.random() < rotate_probability:
            angle = rng.uniform(*cfg["rotate_xy"]) * np.pi
            center = (coord.min(axis=0) + coord.max(axis=0)) / 2.0
            coord, normal = rotate_points(coord, normal, axis, angle, center)
    coord *= np.float32(rng.uniform(*cfg["scale"]))
    flip_probability = float(cfg["flip_probability"])
    if rng.random() < flip_probability:
        coord[:, 0] *= -1
        normal[:, 0] *= -1
    if rng.random() < flip_probability:
        coord[:, 1] *= -1
        normal[:, 1] *= -1
    jitter = np.clip(
        rng.normal(0.0, float(cfg["jitter_sigma"]), coord.shape),
        -float(cfg["jitter_clip"]),
        float(cfg["jitter_clip"]),
    )
    coord = coord + jitter.astype(np.float32)
    if rng.random() < float(cfg["elastic_probability"]):
        for granularity, magnitude in cfg["elastic_distortion"]:
            coord = elastic_distortion(
                coord, float(granularity), float(magnitude), rng
            )
    normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(min=1e-6)
    return (
        coord.astype(np.float32, copy=False),
        normal.astype(np.float32, copy=False),
        label,
    )


def make_train_fragment(
    xyz: np.ndarray,
    normal: np.ndarray,
    label: np.ndarray,
    voxel_size: float,
    sample_rate: float,
    voxel_max: int,
    rng: np.random.Generator,
    augmentation_cfg: dict,
) -> dict[str, torch.Tensor]:
    coord, normal, label = official_geometric_augmentation(
        xyz.copy(), normal.copy(), label.copy(), rng, augmentation_cfg
    )
    shifted, grid, order, starts, counts = voxel_groups(coord, voxel_size)
    chosen = order[starts + np.asarray([rng.integers(c) for c in counts])]
    sample_count = max(1, int(len(chosen) * sample_rate))
    chosen = random_sphere_crop(shifted, chosen, sample_count, rng)
    if voxel_max > 0:
        chosen = random_sphere_crop(shifted, chosen, voxel_max, rng)
    selected_coord = center_shift(coord[chosen], apply_z=False)
    selected_grid = grid[chosen]
    permutation = rng.permutation(len(chosen))
    selected_coord = selected_coord[permutation]
    selected_grid = selected_grid[permutation]
    selected_normal = normal[chosen][permutation]
    selected_label = label[chosen][permutation]
    feature = np.concatenate((selected_coord, selected_normal), axis=1)
    return {
        "grid_coord": torch.from_numpy(selected_grid.astype(np.int32, copy=False)),
        "feat": torch.from_numpy(feature.astype(np.float32, copy=False)),
        "segment": torch.from_numpy(selected_label.astype(np.int64, copy=False)),
    }


def full_resolution_fragments(
    xyz: np.ndarray, voxel_size: float
) -> tuple[np.ndarray, list[np.ndarray], int]:
    shifted, grid, order, starts, counts = voxel_groups(xyz, voxel_size)
    fragments = [
        order[starts + vote_index % counts] for vote_index in range(int(counts.max()))
    ]
    return grid, fragments, len(counts)


class OPTSNDTrainDataset(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        split_root: str | Path,
        split_file: str = "train.txt",
        voxel_size: float = 0.02,
        sample_rate: float = 0.8,
        voxel_max: int = 100000,
        loop: int = 1,
        seed: int = 107,
        augmentation_cfg: dict | None = None,
        limit: int = 0,
    ):
        self.data_root = Path(data_root)
        self.split_root = Path(split_root)
        self.relative_paths = read_split(self.split_root, split_file)
        if limit > 0:
            self.relative_paths = self.relative_paths[:limit]
        self.paths = [self.data_root / relative for relative in self.relative_paths]
        missing = [str(path) for path in self.paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing OPT-SND files: {missing[:3]}")
        self.voxel_size = voxel_size
        self.sample_rate = sample_rate
        self.voxel_max = voxel_max
        self.loop = loop
        self.seed = seed
        if augmentation_cfg is None:
            raise ValueError("Official augmentation configuration is required")
        self.augmentation_cfg = augmentation_cfg
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.paths) * self.loop

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        path = self.paths[index % len(self.paths)]
        xyz, normal, label = load_points(path)
        seed = self.seed + self.epoch * len(self) + index
        rng = np.random.default_rng(seed)
        return make_train_fragment(
            xyz,
            normal,
            label,
            self.voxel_size,
            self.sample_rate,
            self.voxel_max,
            rng,
            self.augmentation_cfg,
        )


def sparse_collate(
    batch: list[dict[str, torch.Tensor]], mix_prob: float = 0.0
) -> dict[str, torch.Tensor]:
    lengths = torch.tensor(
        [item["grid_coord"].shape[0] for item in batch], dtype=torch.long
    )
    if len(lengths) > 1 and np.random.random() < mix_prob:
        paired = [
            lengths[index : index + 2].sum()
            for index in range(0, len(lengths), 2)
        ]
        lengths = torch.stack(paired)
    return {
        "grid_coord": torch.cat([item["grid_coord"] for item in batch], dim=0),
        "feat": torch.cat([item["feat"] for item in batch], dim=0),
        "segment": torch.cat([item["segment"] for item in batch], dim=0),
        "offset": torch.cumsum(lengths, dim=0),
    }
