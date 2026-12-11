from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import Dataset


CLASS_NAMES = ["Background", "Scratch", "Pit", "Bump", "Stain"]


class FRD3DTrainDataset(Dataset):
    """Global random occupied-voxel sampling from the shared 0.01 mm cache."""

    def __init__(
        self,
        cache_root: str,
        index_root: str,
        manifest: str,
        points_per_loop: int = 120_000,
        loop: int = 8,
        seed: int = 20260817,
        augment: bool = True,
    ) -> None:
        self.cache_root = Path(cache_root)
        self.index_root = Path(index_root)
        self.manifest = Path(manifest)
        self.points_per_loop = int(points_per_loop)
        self.loop = int(loop)
        self.seed = int(seed)
        self.augment = bool(augment)
        self.epoch = 0
        self.relative_files = [
            Path(line.strip())
            for line in self.manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.files = [self.cache_root / relative for relative in self.relative_files]
        self.index_files = [
            self.index_root / relative.with_suffix(".npz")
            for relative in self.relative_files
        ]
        missing = [str(path) for path in self.files if not path.is_file()]
        if missing:
            raise FileNotFoundError(
                f"Shared FRD3D cache is incomplete: {len(missing)} missing; first={missing[0]}"
            )
        missing_indices = [str(path) for path in self.index_files if not path.is_file()]
        if missing_indices:
            raise FileNotFoundError(
                "Shared FRD3D class-index cache is incomplete: "
                f"{len(missing_indices)} missing; first={missing_indices[0]}"
            )

    @property
    def cloud_count(self) -> int:
        return len(self.files)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.files) * self.loop

    def __getitem__(self, index: int) -> Dict[str, object]:
        cloud_index = index // self.loop
        loop_index = index % self.loop
        path = self.files[cloud_index]
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        count = int(array.shape[0])
        rng = np.random.default_rng(
            self.seed + self.epoch * 10_000_019 + cloud_index * 101 + loop_index
        )
        take = min(self.points_per_loop, count)

        # The shared voxel cache is stably sorted by Y.  A contiguous interval
        # is therefore a spatially continuous stripe through the measured
        # surface, matching OneFormer3D's official continuous-scene crop
        # principle without scanning the multi-million-point cloud for KNN.
        # Half of defect-containing samples are centred on a defect voxel;
        # the other half (and all background clouds) use an ordinary centre.
        center = int(rng.integers(0, count))
        if rng.random() < 0.5:
            with np.load(self.index_files[cloud_index], allow_pickle=False) as index_data:
                available = [
                    values
                    for key in index_data.files
                    if (values := index_data[key]).size > 0
                ]
                if available:
                    defect_pool = available[int(rng.integers(0, len(available)))]
                    center = int(defect_pool[int(rng.integers(0, len(defect_pool)))])
        start = max(0, min(center - take // 2, count - take))
        stop = start + take
        selected = np.asarray(array[start:stop], dtype=np.float32).copy()
        xyz = selected[:, :3]
        luminance = selected[:, 3:4]
        labels = selected[:, 4].astype(np.int64, copy=True)

        if self.augment:
            if rng.random() < 0.5:
                xyz[:, 0] *= -1.0
            if rng.random() < 0.5:
                xyz[:, 1] *= -1.0
            scale = np.float32(rng.uniform(0.95, 1.05))
            xyz *= scale
            xyz += rng.normal(0.0, 0.05, size=(1, 3)).astype(np.float32)

        points = np.concatenate((xyz, luminance), axis=1)
        return {
            "points": torch.from_numpy(points),
            "labels": torch.from_numpy(labels),
            "path": str(path),
            "sample_id": path.stem,
            "cloud_index": cloud_index,
            "loop_index": loop_index,
            "crop_start": start,
            "crop_stop": stop,
        }


def list_collate(batch: List[Dict[str, object]]) -> List[Dict[str, object]]:
    return batch

