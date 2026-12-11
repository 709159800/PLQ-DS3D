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
    shifted = coord - coord.min(axis=0, keepdims=True)
    grid = np.floor(shifted / voxel_size).astype(np.int32)
    _, inverse, counts = np.unique(
        grid, axis=0, return_inverse=True, return_counts=True
    )
    order = np.argsort(inverse, kind="stable")
    starts = np.cumsum(np.insert(counts, 0, 0))[:-1]
    return shifted, grid, order, starts, counts


def augment_points(
    coord: np.ndarray, normal: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    angle = rng.uniform(-np.pi, np.pi)
    cosine, sine = np.cos(angle), np.sin(angle)
    rotation = np.asarray(
        [[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    coord = coord @ rotation.T
    normal = normal @ rotation.T
    if rng.random() < 0.5:
        coord[:, 0] *= -1
        normal[:, 0] *= -1
    if rng.random() < 0.5:
        coord[:, 1] *= -1
        normal[:, 1] *= -1
    coord *= np.float32(rng.uniform(0.9, 1.1))
    jitter = np.clip(rng.normal(0.0, 0.005, coord.shape), -0.02, 0.02)
    coord = coord + jitter.astype(np.float32)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(min=1e-6)
    return coord.astype(np.float32, copy=False), normal.astype(np.float32, copy=False)


def make_train_fragment(
    xyz: np.ndarray,
    normal: np.ndarray,
    label: np.ndarray,
    voxel_size: float,
    voxel_max: int,
    rng: np.random.Generator,
) -> dict[str, torch.Tensor]:
    coord, normal = augment_points(xyz.copy(), normal.copy(), rng)
    shifted, grid, order, starts, counts = voxel_groups(coord, voxel_size)
    chosen = order[starts + np.asarray([rng.integers(c) for c in counts])]
    if voxel_max > 0 and len(chosen) > voxel_max:
        center = shifted[chosen[rng.integers(len(chosen))]]
        distance = np.sum((shifted[chosen] - center) ** 2, axis=1)
        chosen = chosen[np.argpartition(distance, voxel_max - 1)[:voxel_max]]
    return {
        "coord": torch.from_numpy(
            shifted[chosen].astype(np.float32, copy=False)
        ),
        "feat": torch.from_numpy(normal[chosen].astype(np.float32, copy=False)),
        "segment": torch.from_numpy(label[chosen].astype(np.int64, copy=False)),
    }


def full_resolution_fragments(
    xyz: np.ndarray,
    voxel_size: float,
    point_max: int = 24000,
    core_points: int = 16000,
) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray, np.ndarray]], int]:
    shifted, grid, order, starts, counts = voxel_groups(xyz, voxel_size)
    fragments: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for vote_index in range(int(counts.max())):
        selected = order[starts + vote_index % counts]
        if point_max <= 0 or len(selected) <= point_max:
            local = np.arange(len(selected), dtype=np.int64)
            fragments.append((selected, selected, local))
            continue
        remaining = np.ones(len(selected), dtype=bool)
        while np.any(remaining):
            anchor = int(np.flatnonzero(remaining)[0])
            distance = np.sum(
                (shifted[selected] - shifted[selected[anchor]]) ** 2, axis=1
            )
            context_count = min(point_max, len(selected))
            context_pos = np.argpartition(
                distance, context_count - 1
            )[:context_count]
            context_pos = context_pos[np.argsort(distance[context_pos])]
            candidates = context_pos[remaining[context_pos]]
            core_pos = candidates[: min(core_points, len(candidates))]
            lookup = np.full(len(selected), -1, dtype=np.int64)
            lookup[context_pos] = np.arange(len(context_pos), dtype=np.int64)
            core_local = lookup[core_pos]
            if np.any(core_local < 0):
                raise RuntimeError("Internal full-cloud partition error")
            remaining[core_pos] = False
            fragments.append(
                (selected[context_pos], selected[core_pos], core_local)
            )
    return shifted, fragments, len(counts)


class OPTSNDTrainDataset(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        split_root: str | Path,
        split_file: str = "train.txt",
        voxel_size: float = 0.04,
        voxel_max: int = 24000,
        loop: int = 30,
        seed: int = 107,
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
        self.voxel_max = voxel_max
        self.loop = loop
        self.seed = seed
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
            xyz, normal, label, self.voxel_size, self.voxel_max, rng
        )


def sparse_collate(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    lengths = torch.tensor(
        [item["coord"].shape[0] for item in batch], dtype=torch.long
    )
    return {
        "coord": torch.cat([item["coord"] for item in batch], dim=0),
        "feat": torch.cat([item["feat"] for item in batch], dim=0),
        "segment": torch.cat([item["segment"] for item in batch], dim=0),
        "offset": torch.cumsum(lengths, dim=0),
    }
