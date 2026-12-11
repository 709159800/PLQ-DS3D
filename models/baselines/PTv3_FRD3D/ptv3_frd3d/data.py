from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import (
    DEFECT_CENTER_PROBABILITY,
    JITTER_CLIP_MM,
    JITTER_SIGMA_MM,
    NUM_CLASSES,
    SEED,
    TRAIN_LOOP,
    TRAIN_POINT_MAX,
    VOXEL_SIZE_MM,
)


def read_manifest(path: str | Path) -> list[Path]:
    return [
        Path(line.strip().replace("\\", "/"))
        for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def center_coordinates(xyz: np.ndarray) -> np.ndarray:
    """Center continuous metric coordinates while preserving shape and scale."""
    return xyz - xyz.mean(axis=0, keepdims=True, dtype=np.float64).astype(np.float32)


def build_feature(xyz_centered: np.ndarray, luminance: np.ndarray) -> np.ndarray:
    """PTv3 input feature: centered XYZ plus normalized luminance."""
    return np.concatenate((xyz_centered, luminance), axis=1).astype(np.float32, copy=False)


def grid_coordinates(xyz: np.ndarray, origin: np.ndarray | None = None) -> np.ndarray:
    """Build integer sparse coordinates with one explicit cloud-level origin."""
    if origin is None:
        origin = xyz.min(axis=0, keepdims=True)
    else:
        origin = np.asarray(origin, dtype=np.float32).reshape(1, 3)
    grid = np.floor((xyz - origin) / np.float32(VOXEL_SIZE_MM)).astype(np.int32)
    return grid - grid.min(axis=0, keepdims=True)


class FRD3DPTv3TrainDataset(Dataset):
    """Continuous 80k-voxel crops from the shared deterministic 0.01 mm cache."""

    def __init__(
        self,
        cache_root: str | Path,
        index_root: str | Path,
        manifest: str | Path,
        points_per_crop: int = TRAIN_POINT_MAX,
        loop: int = TRAIN_LOOP,
        seed: int = SEED,
        defect_center_probability: float = DEFECT_CENTER_PROBABILITY,
        augment: bool = True,
        limit: int = 0,
    ) -> None:
        self.cache_root = Path(cache_root)
        self.index_root = Path(index_root)
        relative = read_manifest(manifest)
        if limit > 0:
            relative = relative[:limit]
        self.relative_files = relative
        self.files = [self.cache_root / item for item in relative]
        self.index_files = [self.index_root / item.with_suffix(".npz") for item in relative]
        self.points_per_crop = int(points_per_crop)
        self.loop = int(loop)
        self.seed = int(seed)
        self.defect_center_probability = float(defect_center_probability)
        self.augment = bool(augment)
        self.epoch = 0
        for path in self.files + self.index_files:
            if not path.is_file():
                raise FileNotFoundError(path)

    @property
    def cloud_count(self) -> int:
        return len(self.files)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.cloud_count * self.loop

    def _choose_center(
        self,
        rng: np.random.Generator,
        count: int,
        cloud_index: int,
    ) -> tuple[int, bool]:
        center = int(rng.integers(0, count))
        defect_centered = False
        if rng.random() < self.defect_center_probability:
            with np.load(self.index_files[cloud_index], allow_pickle=False) as index_data:
                available = [
                    index_data[key]
                    for key in index_data.files
                    if key not in {"class_0", "0"} and index_data[key].size > 0
                ]
                if available:
                    pool = available[int(rng.integers(0, len(available)))]
                    center = int(pool[int(rng.integers(0, len(pool)))])
                    defect_centered = True
        return center, defect_centered

    def __getitem__(self, index: int) -> dict:
        cloud_index = index // self.loop
        loop_index = index % self.loop
        path = self.files[cloud_index]
        cached = np.load(path, mmap_mode="r", allow_pickle=False)
        if cached.ndim != 2 or cached.shape[1] != 5:
            raise ValueError(f"Expected cached Nx5 [x,y,z,I,label], got {cached.shape}: {path}")
        count = int(cached.shape[0])
        rng = np.random.default_rng(
            self.seed + self.epoch * 10_000_019 + cloud_index * 101 + loop_index
        )
        take = min(self.points_per_crop, count)
        center, defect_centered = self._choose_center(rng, count, cloud_index)
        # The shared cache is stably sorted by Y. A contiguous interval is a
        # continuous measured surface stripe, not an unordered random subset.
        start = max(0, min(center - take // 2, count - take))
        stop = start + take
        selected = np.asarray(cached[start:stop], dtype=np.float32).copy()
        xyz = selected[:, :3]
        luminance = selected[:, 3:4]
        label = np.rint(selected[:, 4]).astype(np.int64, copy=False)
        if label.min(initial=0) < 0 or label.max(initial=0) >= NUM_CLASSES:
            raise ValueError(f"Label outside 0..{NUM_CLASSES - 1}: {path}")

        if self.augment:
            if rng.random() < 0.5:
                xyz[:, 0] *= -1.0
            if rng.random() < 0.5:
                xyz[:, 1] *= -1.0
            xyz *= np.float32(rng.uniform(0.9, 1.1))
            xyz += np.clip(
                rng.normal(0.0, JITTER_SIGMA_MM, size=xyz.shape),
                -JITTER_CLIP_MM,
                JITTER_CLIP_MM,
            ).astype(np.float32)

        # PTv3 officially grid-samples after geometric augmentation.  The
        # shared cache was voxelized before augmentation, so scale/jitter can
        # move neighbouring representatives into the same new cell.  Collapse
        # those collisions here and prefer a defect label at mixed boundaries.
        grid_coord = grid_coordinates(xyz)
        order = np.lexsort(
            (
                -(label > 0).astype(np.int8),
                grid_coord[:, 2],
                grid_coord[:, 1],
                grid_coord[:, 0],
            )
        )
        sorted_grid = grid_coord[order]
        keep = np.ones(len(order), dtype=bool)
        if len(order) > 1:
            keep[1:] = np.any(sorted_grid[1:] != sorted_grid[:-1], axis=1)
        representative = order[keep]
        xyz = xyz[representative]
        luminance = luminance[representative]
        label = label[representative]
        grid_coord = grid_coord[representative]

        coord = center_coordinates(xyz)
        feat = build_feature(coord, luminance)
        return {
            "coord": torch.from_numpy(np.ascontiguousarray(coord)),
            "grid_coord": torch.from_numpy(np.ascontiguousarray(grid_coord)),
            "feat": torch.from_numpy(np.ascontiguousarray(feat)),
            "label": torch.from_numpy(np.ascontiguousarray(label)),
            "sample_id": path.stem,
            "relative_path": self.relative_files[cloud_index].as_posix(),
            "crop_start": start,
            "crop_stop": stop,
            "defect_centered": defect_centered,
        }


def collate_clouds(samples: list[dict]) -> dict:
    counts = torch.as_tensor([len(item["coord"]) for item in samples], dtype=torch.int32)
    return {
        "coord": torch.cat([item["coord"] for item in samples], dim=0),
        "grid_coord": torch.cat([item["grid_coord"] for item in samples], dim=0),
        "feat": torch.cat([item["feat"] for item in samples], dim=0),
        "label": torch.cat([item["label"] for item in samples], dim=0),
        "offset": torch.cumsum(counts, dim=0),
        "sample_id": [item.get("sample_id", "eval_fragment") for item in samples],
    }


def prepare_eval_fragment(part: np.ndarray, cloud_origin: np.ndarray) -> dict:
    part = np.asarray(part, dtype=np.float32)
    xyz = np.array(part[:, :3], dtype=np.float32, copy=True)
    luminance = np.array(part[:, 3:4], dtype=np.float32, copy=True)
    label = np.rint(part[:, 4]).astype(np.int64, copy=True)
    coord = center_coordinates(xyz)
    return {
        "coord": torch.from_numpy(np.ascontiguousarray(coord)),
        "grid_coord": torch.from_numpy(
            np.ascontiguousarray(grid_coordinates(xyz, cloud_origin))
        ),
        "feat": torch.from_numpy(np.ascontiguousarray(build_feature(coord, luminance))),
        "label": torch.from_numpy(np.ascontiguousarray(label)),
    }
