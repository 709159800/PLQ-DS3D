from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import EXPECTED_HASHES


VOXEL_CACHE_VERSION = 1


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_protocol_file(path: Path) -> None:
    expected = EXPECTED_HASHES.get(path.name)
    if expected and file_sha256(path) != expected:
        raise RuntimeError(f"Protocol SHA256 mismatch: {path}")


def read_split(data_root: Path, split_file: str) -> list[str]:
    path = data_root / "splits" / split_file
    if not path.is_file():
        raise FileNotFoundError(path)
    verify_protocol_file(path)
    sample_ids = [
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    if len(sample_ids) != len(set(sample_ids)):
        raise RuntimeError(f"Duplicate sample IDs: {path}")
    return sample_ids


def load_raw_cloud(data_root: Path, sample_id: str):
    path = data_root / "raw" / f"{sample_id}.npy"
    points = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError(f"Expected (N, 4) x/y/z/label in {path}, got {points.shape}")
    if not np.isfinite(points).all():
        raise ValueError(f"Non-finite values in {path}")
    xyz = points[:, :3].copy()
    label = points[:, 3].astype(np.int64, copy=False)
    if label.size == 0 or label.min() < 0 or label.max() > 1:
        raise ValueError(f"Labels outside 0/1 in {path}")
    return xyz, label


def normalize_xyz(xyz: np.ndarray) -> np.ndarray:
    normalized = xyz.astype(np.float32, copy=True)
    normalized -= normalized.min(axis=0, keepdims=True)
    span = normalized.max(axis=0, keepdims=True)
    span[span < 1.0e-6] = 1.0
    normalized /= span
    return normalized


def augment_xyz(coord: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    scale = np.float32(rng.uniform(0.95, 1.05))
    coord = coord * scale
    jitter = np.clip(rng.normal(0.0, 0.002, coord.shape), -0.01, 0.01)
    return (coord + jitter.astype(np.float32)).astype(np.float32, copy=False)


def voxelize_cloud(
    coord: np.ndarray,
    label: np.ndarray,
    voxel_size: float,
):
    shifted = coord - coord.min(axis=0, keepdims=True)
    grid = np.floor(shifted / voxel_size).astype(np.int32)
    unique_grid, inverse, counts = np.unique(
        grid, axis=0, return_inverse=True, return_counts=True
    )
    voxel_coord = np.stack(
        [
            np.bincount(
                inverse, weights=coord[:, axis], minlength=len(unique_grid)
            )
            for axis in range(3)
        ],
        axis=1,
    ).astype(np.float32)
    voxel_coord /= counts[:, None].astype(np.float32)
    feature_z = np.bincount(
        inverse, weights=coord[:, 2], minlength=len(unique_grid)
    ).astype(np.float32)
    feature_z /= counts.astype(np.float32)
    voxel_label = np.zeros(len(unique_grid), dtype=np.int64)
    np.maximum.at(voxel_label, inverse, label)
    unique_grid -= unique_grid.min(axis=0, keepdims=True)
    return (
        voxel_coord.astype(np.float32, copy=False),
        feature_z[:, None],
        voxel_label,
        inverse.astype(np.int64, copy=False),
    )


def voxel_cache_root(data_root: str | Path, voxel_size: float) -> Path:
    tag = f"{float(voxel_size):.6f}".replace(".", "p")
    return Path(data_root) / "voxel_cache" / f"v{tag}"


def voxel_cache_path(
    data_root: str | Path, sample_id: str, voxel_size: float
) -> Path:
    return voxel_cache_root(data_root, voxel_size) / f"{sample_id}.npz"


def _cache_is_current(
    cache_path: Path, source_path: Path, voxel_size: float
) -> bool:
    if not cache_path.is_file():
        return False
    source_stat = source_path.stat()
    try:
        with np.load(cache_path, allow_pickle=False) as cached:
            return (
                int(cached["cache_version"]) == VOXEL_CACHE_VERSION
                and float(cached["voxel_size"]) == float(voxel_size)
                and int(cached["source_size"]) == source_stat.st_size
                and int(cached["source_mtime_ns"])
                == source_stat.st_mtime_ns
            )
    except (OSError, ValueError, KeyError, EOFError):
        return False


def build_voxel_cache(
    data_root: str | Path,
    voxel_size: float,
    split_files: tuple[str, ...] = ("train.txt", "val.txt", "test.txt"),
    force: bool = False,
    limit: int = 0,
) -> dict[str, int | str]:
    """Build deterministic voxelization once for train/val/test.

    Random augmentation and train cropping are intentionally not cached.
    """
    data_root = Path(data_root)
    cache_root = voxel_cache_root(data_root, voxel_size)
    cache_root.mkdir(parents=True, exist_ok=True)
    sample_ids: list[str] = []
    seen: set[str] = set()
    for split_file in split_files:
        for sample_id in read_split(data_root, split_file):
            if sample_id not in seen:
                sample_ids.append(sample_id)
                seen.add(sample_id)
    if limit > 0:
        sample_ids = sample_ids[:limit]

    built = 0
    reused = 0
    print(
        f"[CPS3D] Voxel cache: {cache_root} | samples={len(sample_ids)}"
    )
    for index, sample_id in enumerate(sample_ids, start=1):
        source_path = data_root / "raw" / f"{sample_id}.npy"
        cache_path = cache_root / f"{sample_id}.npz"
        if not force and _cache_is_current(
            cache_path, source_path, voxel_size
        ):
            reused += 1
            continue
        xyz, label = load_raw_cloud(data_root, sample_id)
        coord = normalize_xyz(xyz)
        voxel_coord, _, voxel_label, inverse = voxelize_cloud(
            coord, label, voxel_size
        )
        source_stat = source_path.stat()
        temporary_path = cache_path.with_suffix(".npz.tmp")
        with temporary_path.open("wb") as stream:
            np.savez(
                stream,
                coord=voxel_coord.astype(np.float32, copy=False),
                label=voxel_label.astype(np.uint8, copy=False),
                inverse=inverse.astype(np.int32, copy=False),
                cache_version=np.asarray(VOXEL_CACHE_VERSION),
                voxel_size=np.asarray(float(voxel_size), dtype=np.float64),
                source_size=np.asarray(source_stat.st_size, dtype=np.int64),
                source_mtime_ns=np.asarray(
                    source_stat.st_mtime_ns, dtype=np.int64
                ),
            )
        os.replace(temporary_path, cache_path)
        built += 1
        if index % 100 == 0 or index == len(sample_ids):
            print(
                f"[CPS3D] Voxel cache progress {index}/{len(sample_ids)} | "
                f"built={built}, reused={reused}"
            )
    print(
        f"[CPS3D] Voxel cache ready | built={built}, reused={reused}"
    )
    return {
        "root": str(cache_root.resolve()),
        "samples": len(sample_ids),
        "built": built,
        "reused": reused,
    }


def load_cached_voxels(
    data_root: str | Path, sample_id: str, voxel_size: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data_root = Path(data_root)
    source_path = data_root / "raw" / f"{sample_id}.npy"
    cache_path = voxel_cache_path(data_root, sample_id, voxel_size)
    if not _cache_is_current(cache_path, source_path, voxel_size):
        raise RuntimeError(
            f"Missing or stale voxel cache for {sample_id}: {cache_path}. "
            "Run the launcher again so its cache preflight can rebuild it."
        )
    with np.load(cache_path, allow_pickle=False) as cached:
        coord = cached["coord"].astype(np.float32, copy=False)
        label = cached["label"].astype(np.int64, copy=False)
        inverse = cached["inverse"].astype(np.int64, copy=False)
    return coord, label, inverse


def spatial_crop(
    coord: np.ndarray,
    label: np.ndarray,
    max_points: int,
    rng: np.random.Generator,
    defect_center_probability: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Official-style contiguous crop with optional defect-centred sampling."""
    if max_points <= 0 or len(coord) <= max_points:
        return coord, label
    defect_indices = np.flatnonzero(label > 0)
    use_defect_center = (
        len(defect_indices) > 0
        and rng.random() < float(defect_center_probability)
    )
    if use_defect_center:
        center_index = int(rng.choice(defect_indices))
    else:
        center_index = int(rng.integers(0, len(coord)))
    delta = coord - coord[center_index]
    squared_distance = np.einsum("ij,ij->i", delta, delta)
    selected = np.argpartition(squared_distance, max_points - 1)[:max_points]
    selected.sort()
    return coord[selected], label[selected]


class CPS3DTrainDataset(Dataset):
    def __init__(
        self,
        data_root: str | Path,
        voxel_size: float = 0.0025,
        seed: int = 7573,
        limit: int = 0,
        max_points: int = 40000,
        defect_center_probability: float = 0.5,
        use_voxel_cache: bool = True,
    ):
        self.data_root = Path(data_root)
        self.sample_ids = read_split(self.data_root, "train.txt")
        if limit > 0:
            self.sample_ids = self.sample_ids[:limit]
        self.voxel_size = float(voxel_size)
        self.seed = int(seed)
        self.max_points = int(max_points)
        self.defect_center_probability = float(defect_center_probability)
        self.use_voxel_cache = bool(use_voxel_cache)
        self.epoch = 0
        missing = [
            sample_id
            for sample_id in self.sample_ids
            if not (self.data_root / "raw" / f"{sample_id}.npy").is_file()
        ]
        if missing:
            raise FileNotFoundError(f"Missing CPS3D-Seg samples: {missing[:3]}")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, index: int):
        sample_id = self.sample_ids[index]
        if self.use_voxel_cache:
            voxel_coord, voxel_label, _ = load_cached_voxels(
                self.data_root, sample_id, self.voxel_size
            )
        else:
            xyz, label = load_raw_cloud(self.data_root, sample_id)
            coord = normalize_xyz(xyz)
            voxel_coord, _, voxel_label, _ = voxelize_cloud(
                coord, label, self.voxel_size
            )
        rng = np.random.default_rng(self.seed + self.epoch * len(self) + index)
        voxel_coord = augment_xyz(voxel_coord, rng)
        voxel_coord, voxel_label = spatial_crop(
            voxel_coord,
            voxel_label,
            self.max_points,
            rng,
            self.defect_center_probability,
        )
        feature = voxel_coord[:, 2:3].copy()
        return {
            "coord": torch.from_numpy(voxel_coord),
            "feat": torch.from_numpy(feature),
            "segment": torch.from_numpy(voxel_label),
        }


def sparse_collate(batch: list[dict[str, torch.Tensor]]):
    lengths = torch.tensor(
        [item["coord"].shape[0] for item in batch], dtype=torch.long
    )
    return {
        "coord": torch.cat([item["coord"] for item in batch], dim=0),
        "feat": torch.cat([item["feat"] for item in batch], dim=0),
        "segment": torch.cat([item["segment"] for item in batch], dim=0),
        "offset": torch.cumsum(lengths, dim=0),
    }
