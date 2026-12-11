from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import (
    BLOCK_SIZE_M,
    EXPECTED_SPLIT_HASHES,
    MIN_TRAIN_BLOCK_POINTS,
    POINTS_PER_BLOCK,
    SEED,
    TRAIN_LOOP,
)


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


def load_points(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    points = np.load(Path(path), allow_pickle=False).astype(np.float32, copy=False)
    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError(f"Expected RSRD XYZL array (N, 4), got {points.shape}: {path}")
    if not np.isfinite(points).all():
        raise ValueError(f"Non-finite RSRD values: {path}")
    xyz = np.ascontiguousarray(points[:, :3], dtype=np.float32)
    label = np.rint(points[:, 3]).astype(np.int64)
    if label.size == 0 or label.min() < 0 or label.max() > 1:
        raise ValueError(f"Binary label outside 0..1: {path}")
    return xyz, label


def align_metric_xyz(raw_xyz: np.ndarray) -> np.ndarray:
    xyz = raw_xyz.astype(np.float32, copy=True)
    xyz -= xyz.mean(axis=0, keepdims=True)
    xyz[:, 2] -= xyz[:, 2].min()
    return np.ascontiguousarray(xyz)


def grid_coordinates(
    aligned_xyz: np.ndarray, block_size: float
) -> tuple[np.ndarray, np.ndarray]:
    minimum = aligned_xyz.min(axis=0)
    grid = np.floor(
        (aligned_xyz[:, :2] - minimum[:2]) / np.float32(block_size)
    ).astype(np.int32)
    return grid, minimum


def block_codes(grid: np.ndarray) -> np.ndarray:
    return (grid[:, 0].astype(np.int64) << np.int64(32)) | (
        grid[:, 1].astype(np.uint32).astype(np.int64)
    )


def decode_block_code(code: int) -> tuple[int, int]:
    return int(np.int64(code) >> np.int64(32)), int(np.uint32(code & 0xFFFFFFFF))


def make_features(
    aligned_xyz: np.ndarray,
    cloud_minimum: np.ndarray,
    cloud_maximum: np.ndarray,
    block_code: int,
    block_size: float,
) -> np.ndarray:
    block_x, block_y = decode_block_code(block_code)
    center_x = cloud_minimum[0] + (block_x + 0.5) * block_size
    center_y = cloud_minimum[1] + (block_y + 0.5) * block_size
    local = aligned_xyz.copy()
    local[:, 0] = (local[:, 0] - center_x) / block_size
    local[:, 1] = (local[:, 1] - center_y) / block_size
    local[:, 2] = (local[:, 2] - cloud_minimum[2]) / block_size
    span = np.maximum(cloud_maximum - cloud_minimum, np.float32(1e-6))
    normalized = (aligned_xyz - cloud_minimum) / span
    return np.concatenate((local, normalized), axis=1).astype(
        np.float32, copy=False
    )


@dataclass
class LoadedCloud:
    raw_xyz: np.ndarray
    aligned_xyz: np.ndarray
    label: np.ndarray
    minimum: np.ndarray
    maximum: np.ndarray
    indices_by_code: dict[int, np.ndarray]


def load_cloud_blocks(path: Path, block_size: float) -> LoadedCloud:
    raw_xyz, label = load_points(path)
    aligned_xyz = align_metric_xyz(raw_xyz)
    grid, minimum = grid_coordinates(aligned_xyz, block_size)
    codes = block_codes(grid)
    order = np.argsort(codes, kind="stable")
    sorted_codes = codes[order]
    unique, starts, counts = np.unique(
        sorted_codes, return_index=True, return_counts=True
    )
    indices = {
        int(code): order[start : start + count]
        for code, start, count in zip(unique, starts, counts)
    }
    return LoadedCloud(
        raw_xyz=raw_xyz,
        aligned_xyz=aligned_xyz,
        label=label,
        minimum=minimum.astype(np.float32, copy=False),
        maximum=aligned_xyz.max(axis=0).astype(np.float32, copy=False),
        indices_by_code=indices,
    )


def build_or_load_block_index(
    paths: list[Path],
    cache_path: str | Path,
    block_size: float,
    minimum_points: int,
) -> list[list[int]]:
    cache_path = Path(cache_path)
    identity = {
        "block_size_m": float(block_size),
        "minimum_points": int(minimum_points),
        "paths": [str(path.resolve()) for path in paths],
    }
    if cache_path.is_file():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if payload.get("identity") == identity:
            return [[int(value) for value in row] for row in payload["block_codes"]]

    rows: list[list[int]] = []
    point_counts: list[int] = []
    for path in paths:
        raw_xyz, _ = load_points(path)
        aligned_xyz = align_metric_xyz(raw_xyz)
        grid, _ = grid_coordinates(aligned_xyz, block_size)
        unique, counts = np.unique(block_codes(grid), return_counts=True)
        keep = counts >= minimum_points
        rows.append([int(value) for value in unique[keep]])
        point_counts.extend(int(value) for value in counts[keep])

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "identity": identity,
        "clouds": len(paths),
        "occupied_blocks": sum(len(row) for row in rows),
        "points_per_block": {
            "minimum": min(point_counts),
            "median": float(np.median(point_counts)),
            "mean": float(np.mean(point_counts)),
            "maximum": max(point_counts),
        },
        "block_codes": rows,
    }
    cache_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return rows


class RSRDDGCNNTrainDataset(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        split_root: str | Path,
        cache_path: str | Path,
        block_size: float = BLOCK_SIZE_M,
        point_count: int = POINTS_PER_BLOCK,
        loop: int = TRAIN_LOOP,
        minimum_points: int = MIN_TRAIN_BLOCK_POINTS,
        seed: int = SEED,
        cache_clouds: int = 8,
        limit: int = 0,
    ):
        self.paths = resolve_paths(data_root, split_root, "train.txt", limit=limit)
        self.block_size = float(block_size)
        self.point_count = int(point_count)
        self.loop = int(loop)
        self.minimum_points = int(minimum_points)
        self.seed = int(seed)
        self.cache_clouds = int(cache_clouds)
        self.block_index = build_or_load_block_index(
            self.paths, cache_path, self.block_size, self.minimum_points
        )
        self.occupied_blocks = sum(len(row) for row in self.block_index)
        self._cache: OrderedDict[int, LoadedCloud] = OrderedDict()
        self.epoch = 0
        self.order: list[tuple[int, int, int]] = []
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        rng = np.random.default_rng(self.seed + self.epoch)
        clouds = rng.permutation(len(self.paths))
        order: list[tuple[int, int, int]] = []
        for start in range(0, len(clouds), self.cache_clouds):
            group = clouds[start : start + self.cache_clouds]
            entries = [
                (int(cloud), int(code), repeat)
                for cloud in group
                for code in self.block_index[int(cloud)]
                for repeat in range(self.loop)
            ]
            rng.shuffle(entries)
            order.extend(entries)
        self.order = order

    def __len__(self) -> int:
        return len(self.order)

    def _cloud(self, index: int) -> LoadedCloud:
        if index in self._cache:
            result = self._cache.pop(index)
            self._cache[index] = result
            return result
        result = load_cloud_blocks(self.paths[index], self.block_size)
        self._cache[index] = result
        while len(self._cache) > self.cache_clouds:
            self._cache.popitem(last=False)
        return result

    def __getitem__(self, item: int):
        cloud_index, code, repeat = self.order[item]
        cloud = self._cloud(cloud_index)
        indices = cloud.indices_by_code[code]
        rng = np.random.default_rng(
            self.seed
            + self.epoch * max(len(self), 1)
            + item
            + repeat * 1_000_003
        )
        if len(indices) >= self.point_count:
            chosen = rng.choice(indices, self.point_count, replace=False)
        else:
            padding = rng.choice(
                indices, self.point_count - len(indices), replace=True
            )
            chosen = np.concatenate((indices, padding))
        chosen = chosen[rng.permutation(self.point_count)]
        feature = make_features(
            cloud.aligned_xyz[chosen],
            cloud.minimum,
            cloud.maximum,
            code,
            self.block_size,
        )
        return {
            "feature": torch.from_numpy(feature.T.copy()),
            "label": torch.from_numpy(
                cloud.label[chosen].astype(np.int64, copy=False)
            ),
            "sample": self.paths[cloud_index].stem,
        }


def complete_cloud_tiles(
    path: str | Path,
    block_size: float = BLOCK_SIZE_M,
    point_count: int = POINTS_PER_BLOCK,
) -> tuple[np.ndarray, np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
    cloud = load_cloud_blocks(Path(path), block_size)
    tiles: list[tuple[np.ndarray, np.ndarray]] = []
    for code in sorted(cloud.indices_by_code):
        indices = cloud.indices_by_code[code]
        selected = cloud.aligned_xyz[indices]
        order = np.lexsort((selected[:, 2], selected[:, 1], selected[:, 0]))
        ordered = indices[order]
        for start in range(0, len(ordered), point_count):
            raw_indices = ordered[start : start + point_count]
            valid_count = len(raw_indices)
            if valid_count < point_count:
                padding = np.resize(raw_indices, point_count - valid_count)
                model_indices = np.concatenate((raw_indices, padding))
            else:
                model_indices = raw_indices
            feature = make_features(
                cloud.aligned_xyz[model_indices],
                cloud.minimum,
                cloud.maximum,
                code,
                block_size,
            )
            tiles.append((feature, raw_indices))
    return cloud.raw_xyz, cloud.label, tiles

