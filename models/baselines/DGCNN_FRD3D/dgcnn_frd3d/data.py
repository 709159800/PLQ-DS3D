from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import (
    BLOCK_SIZE,
    EXPECTED_SPLIT_HASHES,
    NUM_CLASSES,
    POINTS_PER_BLOCK,
    SEED,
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
    expected = EXPECTED_SPLIT_HASHES[path.name]
    if file_sha256(path).lower() != expected:
        raise RuntimeError(f"Fixed split SHA256 mismatch: {path}")
    return [line.strip().replace("/", os.sep) for line in path.read_text(
        encoding="utf-8"
    ).splitlines() if line.strip()]


def resolve_paths(
    root: str | Path,
    split_root: str | Path,
    split_file: str,
    limit: int = 0,
) -> tuple[list[str], list[Path]]:
    relative = read_split(split_root, split_file)
    if limit > 0:
        relative = relative[:limit]
    paths = [Path(root) / name for name in relative]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing FRD3D files: {missing[:3]}")
    return relative, paths


def encode_block(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    return (gx.astype(np.int64) << np.int64(32)) | gy.astype(np.uint32).astype(np.int64)


def decode_block(code: int) -> tuple[int, int]:
    return int(np.int64(code) >> np.int64(32)), int(np.uint32(code & 0xFFFFFFFF))


def atomic_save_npy(path: Path, value: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, value, allow_pickle=False)
    temporary.replace(path)


def atomic_save_npz(path: Path, **values) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, **values)
    temporary.replace(path)


def build_cloud_block_index(
    voxel_path: Path,
    relative: str,
    order_root: Path,
    meta_root: Path,
    block_size: float = BLOCK_SIZE,
    force: bool = False,
) -> dict:
    order_path = order_root / relative
    meta_path = (meta_root / relative).with_suffix(".npz")
    if order_path.is_file() and meta_path.is_file() and not force:
        with np.load(meta_path, allow_pickle=False) as meta:
            return {
                "codes": meta["codes"].astype(np.int64).tolist(),
                "counts": meta["counts"].astype(np.int64).tolist(),
                "minimum": meta["minimum"].astype(np.float32).tolist(),
                "maximum": meta["maximum"].astype(np.float32).tolist(),
            }

    points = np.load(voxel_path, allow_pickle=False, mmap_mode="r")
    if points.ndim != 2 or points.shape[1] != 5:
        raise ValueError(f"Expected cached [V,5] array in {voxel_path}, got {points.shape}")
    xyz = np.asarray(points[:, :3])
    minimum = xyz.min(axis=0).astype(np.float32)
    maximum = xyz.max(axis=0).astype(np.float32)
    grid = np.floor((xyz[:, :2] - minimum[:2]) / np.float32(block_size)).astype(np.int32)
    codes = encode_block(grid[:, 0], grid[:, 1])
    order = np.argsort(codes, kind="stable").astype(np.int32)
    sorted_codes = codes[order]
    unique, starts, counts = np.unique(sorted_codes, return_index=True, return_counts=True)
    atomic_save_npy(order_path, order)
    atomic_save_npz(
        meta_path,
        codes=unique.astype(np.int64),
        starts=starts.astype(np.int64),
        counts=counts.astype(np.int64),
        minimum=minimum,
        maximum=maximum,
        points=np.asarray([len(points)], dtype=np.int64),
    )
    return {
        "codes": unique.astype(np.int64).tolist(),
        "counts": counts.astype(np.int64).tolist(),
        "minimum": minimum.tolist(),
        "maximum": maximum.tolist(),
    }


def build_train_block_index(
    relative_paths: list[str],
    voxel_root: str | Path,
    index_root: str | Path,
    block_size: float = BLOCK_SIZE,
    force: bool = False,
) -> dict:
    voxel_root = Path(voxel_root)
    index_root = Path(index_root)
    order_root = index_root / "order"
    meta_root = index_root / "meta"
    rows = []
    all_counts: list[int] = []
    for number, relative in enumerate(relative_paths, start=1):
        voxel_path = voxel_root / relative
        if not voxel_path.is_file():
            raise FileNotFoundError(voxel_path)
        result = build_cloud_block_index(
            voxel_path, relative, order_root, meta_root, block_size, force
        )
        rows.append({"relative": relative, **result})
        all_counts.extend(int(value) for value in result["counts"])
        if number == 1 or number % 25 == 0 or number == len(relative_paths):
            print(f"[FRD3D] train block index {number}/{len(relative_paths)}")
    payload = {
        "protocol": "FRD3D_DGCNN_voxel001_block2mm_v1",
        "block_size_mm": float(block_size),
        "files": len(rows),
        "occupied_blocks": int(sum(len(row["codes"]) for row in rows)),
        "points_per_block": {
            "minimum": int(min(all_counts)),
            "median": float(np.median(all_counts)),
            "mean": float(np.mean(all_counts)),
            "maximum": int(max(all_counts)),
        },
        "rows": rows,
    }
    index_root.mkdir(parents=True, exist_ok=True)
    marker = index_root / "index_complete.json"
    temporary = marker.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(marker)
    return payload


def load_train_block_index(index_root: str | Path, relative_paths: list[str]) -> dict:
    marker = Path(index_root) / "index_complete.json"
    if not marker.is_file():
        raise FileNotFoundError(
            f"Training block index missing: {marker}. Run run_preflight.ps1 first."
        )
    payload = json.loads(marker.read_text(encoding="utf-8"))
    if payload.get("protocol") != "FRD3D_DGCNN_voxel001_block2mm_v1":
        raise RuntimeError(f"Unexpected training index protocol: {marker}")
    rows = payload.get("rows", [])
    if [row["relative"] for row in rows] != relative_paths:
        raise RuntimeError("Training index does not match fixed train split")
    return payload


def make_features(
    sampled: np.ndarray,
    minimum: np.ndarray,
    maximum: np.ndarray,
    block_code: int,
    block_size: float,
) -> np.ndarray:
    xyz = sampled[:, :3].astype(np.float32, copy=True)
    gx, gy = decode_block(block_code)
    center_x = minimum[0] + (gx + 0.5) * block_size
    center_y = minimum[1] + (gy + 0.5) * block_size
    local = xyz.copy()
    local[:, 0] = (local[:, 0] - center_x) / block_size
    local[:, 1] = (local[:, 1] - center_y) / block_size
    local[:, 2] = (local[:, 2] - local[:, 2].mean()) / block_size
    span = np.maximum(maximum - minimum, np.float32(1e-6))
    normalized = (xyz - minimum) / span
    luminance = sampled[:, 3:4].astype(np.float32, copy=False)
    return np.concatenate((local, luminance, normalized), axis=1).astype(np.float32)


@dataclass
class LoadedTrainCloud:
    points: np.ndarray
    order: np.ndarray
    codes: np.ndarray
    starts: np.ndarray
    counts: np.ndarray
    minimum: np.ndarray
    maximum: np.ndarray


class FRD3DDGCNNTrainDataset(Dataset):
    def __init__(
        self,
        split_root: str | Path,
        voxel_root: str | Path,
        index_root: str | Path,
        point_count: int = POINTS_PER_BLOCK,
        block_size: float = BLOCK_SIZE,
        seed: int = SEED,
        cache_clouds: int = 2,
        limit: int = 0,
    ):
        relative = read_split(split_root, "train.txt")
        if limit > 0:
            relative = relative[:limit]
        self.relative = relative
        self.voxel_root = Path(voxel_root)
        self.index_root = Path(index_root)
        full_relative = read_split(split_root, "train.txt")
        full_index = load_train_block_index(index_root, full_relative)
        selected_rows = full_index["rows"][: len(relative)]
        self.rows = selected_rows
        self.point_count = int(point_count)
        self.block_size = float(block_size)
        self.seed = int(seed)
        self.cache_clouds = int(cache_clouds)
        self._cache: OrderedDict[int, LoadedTrainCloud] = OrderedDict()
        self.epoch = 0
        self.order: list[tuple[int, int]] = []
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        rng = np.random.default_rng(self.seed + self.epoch)
        cloud_order = rng.permutation(len(self.rows))
        entries: list[tuple[int, int]] = []
        for cloud_index in cloud_order:
            block_order = rng.permutation(len(self.rows[int(cloud_index)]["codes"]))
            entries.extend((int(cloud_index), int(block_index)) for block_index in block_order)
        self.order = entries

    def __len__(self) -> int:
        return len(self.order)

    def _load(self, cloud_index: int) -> LoadedTrainCloud:
        if cloud_index in self._cache:
            value = self._cache.pop(cloud_index)
            self._cache[cloud_index] = value
            return value
        relative = self.relative[cloud_index]
        points = np.load(self.voxel_root / relative, mmap_mode="r", allow_pickle=False)
        order = np.load(self.index_root / "order" / relative, mmap_mode="r", allow_pickle=False)
        meta_path = (self.index_root / "meta" / relative).with_suffix(".npz")
        with np.load(meta_path, allow_pickle=False) as meta:
            value = LoadedTrainCloud(
                points=points,
                order=order,
                codes=meta["codes"].astype(np.int64),
                starts=meta["starts"].astype(np.int64),
                counts=meta["counts"].astype(np.int64),
                minimum=meta["minimum"].astype(np.float32),
                maximum=meta["maximum"].astype(np.float32),
            )
        self._cache[cloud_index] = value
        while len(self._cache) > self.cache_clouds:
            self._cache.popitem(last=False)
        return value

    def __getitem__(self, item: int) -> dict:
        cloud_index, block_index = self.order[item]
        cloud = self._load(cloud_index)
        start = int(cloud.starts[block_index])
        count = int(cloud.counts[block_index])
        indices = np.asarray(cloud.order[start : start + count], dtype=np.int64)
        rng = np.random.default_rng(
            self.seed + self.epoch * max(len(self), 1) + item
        )
        if count >= self.point_count:
            chosen = rng.choice(indices, self.point_count, replace=False)
            valid = np.ones(self.point_count, dtype=bool)
        else:
            padding = rng.choice(indices, self.point_count - count, replace=True)
            chosen = np.concatenate((indices, padding))
            valid = np.arange(self.point_count) < count
        permutation = rng.permutation(self.point_count)
        chosen = chosen[permutation]
        valid = valid[permutation]
        sampled = np.asarray(cloud.points[chosen], dtype=np.float32)
        labels = sampled[:, 4].astype(np.int64)
        if labels.min() < 0 or labels.max() >= NUM_CLASSES:
            raise ValueError(f"Label outside 0..{NUM_CLASSES - 1}")
        feature = make_features(
            sampled,
            cloud.minimum,
            cloud.maximum,
            int(cloud.codes[block_index]),
            self.block_size,
        )
        return {
            "feature": torch.from_numpy(feature.T.copy()),
            "label": torch.from_numpy(labels),
            "valid": torch.from_numpy(valid),
            "sample": self.relative[cloud_index].replace(os.sep, "/"),
        }

