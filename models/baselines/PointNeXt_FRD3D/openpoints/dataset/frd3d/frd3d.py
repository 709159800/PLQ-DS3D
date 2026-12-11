from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from ..build import DATASETS
from ..data_util import voxelize


@DATASETS.register_module()
class FRD3D(Dataset):
    classes = ["Background", "Scratch", "Pit", "Bump", "Stain"]
    num_classes = 5
    cmap = [
        [160, 160, 160],
        [230, 25, 75],
        [255, 165, 0],
        [0, 130, 255],
        [40, 200, 80],
    ]

    def __init__(
        self,
        data_root: str,
        split_root: str,
        metadata_root: str,
        sampling_index_root: str,
        train_cache_root: str | None = None,
        cache_sampling_index_root: str | None = None,
        use_train_cache: bool = True,
        voxel_size: float = 0.01,
        voxel_max: int | None = 24000,
        split: str = "train",
        split_file: str | None = None,
        transform=None,
        loop: int = 1,
        presample: bool = False,
        variable: bool = False,
        shuffle: bool = True,
        sampling_mode: str = "hybrid50",
        defect_crop_probability: float = 0.5,
        crop_span_mm: float = 2.0,
    ):
        super().__init__()
        if presample:
            raise ValueError("FRD3D reads the authoritative NPY files directly; presample must be False")
        if voxel_size <= 0:
            raise ValueError("voxel_size must be positive")
        if split == "train" and (voxel_max is None or voxel_max <= 0):
            raise ValueError("training requires a positive voxel_max")
        if sampling_mode not in {"hybrid50", "official_random"}:
            raise ValueError(f"Unknown sampling_mode: {sampling_mode}")

        self.data_root = Path(data_root)
        self.split_root = Path(split_root)
        self.metadata_root = Path(metadata_root)
        self.sampling_index_root = Path(sampling_index_root)
        self.train_cache_root = Path(train_cache_root) if train_cache_root else None
        self.cache_sampling_index_root = (
            Path(cache_sampling_index_root) if cache_sampling_index_root else None
        )
        self.voxel_size = float(voxel_size)
        self.voxel_max = None if voxel_max is None else int(voxel_max)
        self.split = split
        self.transform = transform
        self.loop = int(loop)
        self.variable = bool(variable)
        self.shuffle = bool(shuffle)
        self.sampling_mode = sampling_mode
        self.defect_crop_probability = float(defect_crop_probability)
        self.crop_span_mm = float(crop_span_mm)

        split_file = split_file or f"{split}.txt"
        manifest = self.split_root / split_file
        if not manifest.is_file():
            raise FileNotFoundError(manifest)
        self.relative_paths = [
            line.strip().replace("\\", "/")
            for line in manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.source_data_paths = [self.data_root / relative for relative in self.relative_paths]
        missing = [str(path) for path in self.source_data_paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing FRD3D NPY files, first entries: {missing[:3]}")
        self.using_train_cache = bool(use_train_cache and split == "train")
        if self.using_train_cache:
            if self.train_cache_root is None or self.cache_sampling_index_root is None:
                raise ValueError("Training cache roots are required when use_train_cache=True")
            complete = self.train_cache_root / "cache_complete.json"
            if not complete.is_file():
                raise FileNotFoundError(
                    f"Missing completed FRD3D training cache: {complete}. Run run_build_cache.ps1."
                )
            self.data_paths = [self.train_cache_root / relative for relative in self.relative_paths]
            cache_missing = [str(path) for path in self.data_paths if not path.is_file()]
            if cache_missing:
                raise FileNotFoundError(f"Missing cached FRD3D files: {cache_missing[:3]}")
        else:
            self.data_paths = self.source_data_paths
        self.sample_ids = [path.stem for path in self.data_paths]
        self.data_idx = np.arange(len(self.data_paths))

        stats_path = self.metadata_root / "luminance_stats.json"
        if not stats_path.is_file():
            raise FileNotFoundError(
                f"Missing training-only luminance statistics: {stats_path}. Run run_preflight.ps1 first."
            )
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        self.luminance_p1 = float(stats["p1"])
        self.luminance_p99 = float(stats["p99"])
        if self.luminance_p99 <= self.luminance_p1:
            raise ValueError(f"Invalid luminance statistics: {stats}")

        split_summary = json.loads((self.split_root / "split_summary.json").read_text(encoding="utf-8"))
        counts = split_summary["point_label_counts"][split]
        self.num_per_class = np.asarray(
            [counts[name] for name in self.classes], dtype=np.int64
        )
        logging.info(
            "FRD3D split=%s files=%d loop=%d voxel=%.4f voxel_max=%s sampling=%s",
            split,
            len(self.data_paths),
            self.loop,
            self.voxel_size,
            self.voxel_max,
            self.sampling_mode,
        )

    def _normalize_luminance(self, values: np.ndarray) -> np.ndarray:
        normalized = (values.astype(np.float32, copy=False) - self.luminance_p1) / (
            self.luminance_p99 - self.luminance_p1
        )
        return np.clip(normalized, 0.0, 1.0).astype(np.float32, copy=False)

    def _choose_center_index(
        self, points: np.ndarray, relative_path: str, index_root: Path
    ) -> int:
        if self.sampling_mode != "hybrid50" or np.random.random() >= self.defect_crop_probability:
            return int(np.random.randint(len(points)))
        index_path = index_root / Path(relative_path).with_suffix(".npz")
        if not index_path.is_file():
            return int(np.random.randint(len(points)))
        with np.load(index_path, allow_pickle=False) as archive:
            available = [name for name in archive.files if archive[name].size]
            if not available:
                return int(np.random.randint(len(points)))
            key = available[int(np.random.randint(len(available)))]
            indices = archive[key]
            return int(indices[int(np.random.randint(len(indices)))])

    def _candidate_indices(
        self, points: np.ndarray, center_index: int, target_candidates: int
    ) -> np.ndarray:
        center_x = float(points[center_index, 0])
        center_y = float(points[center_index, 1])
        y_values = points[:, 1]
        spans = [self.crop_span_mm, 2.5, 3.0, 4.0, 6.0]
        best = None
        for span in spans:
            half = span / 2.0
            lo = int(np.searchsorted(y_values, center_y - half, side="left"))
            hi = int(np.searchsorted(y_values, center_y + half, side="right"))
            local_x = np.asarray(points[lo:hi, 0])
            local = np.flatnonzero((local_x >= center_x - half) & (local_x <= center_x + half)) + lo
            if local.size:
                best = local
            if local.size >= target_candidates:
                return local
        if best is None or best.size == 0:
            return np.arange(len(points), dtype=np.int64)
        return best

    def _train_item(self, path: Path, relative_path: str, cached: bool = False):
        points = np.load(path, allow_pickle=False, mmap_mode="r")
        if points.ndim != 2 or points.shape[1] != 5:
            raise ValueError(f"Expected [N,5] FRD3D array in {path}, got {points.shape}")
        index_root = self.cache_sampling_index_root if cached else self.sampling_index_root
        center_index = self._choose_center_index(points, relative_path, index_root)
        center_xyz = np.asarray(points[center_index, :3], dtype=np.float32)
        target_candidates = max(int(self.voxel_max * 1.25), self.voxel_max) if cached else 60000
        candidate_indices = self._candidate_indices(points, center_index, target_candidates)
        candidates = np.asarray(points[candidate_indices], dtype=np.float32)
        coord = candidates[:, :3].copy()
        feature = (
            np.clip(candidates[:, 3], 0.0, 1.0).astype(np.float32, copy=False)[:, None]
            if cached
            else self._normalize_luminance(candidates[:, 3])[:, None]
        )
        label = candidates[:, 4].astype(np.int64, copy=False)
        if label.size == 0 or label.min() < 0 or label.max() >= self.num_classes:
            raise ValueError(f"Label outside 0..4 in {path}")

        coord -= coord.min(axis=0, keepdims=True)
        if not cached:
            unique = voxelize(coord, self.voxel_size, mode=0)
            coord, feature, label = coord[unique], feature[unique], label[unique]
        center_local = center_xyz - candidates[:, :3].min(axis=0)
        n = len(coord)
        if n >= self.voxel_max:
            distance = np.sum((coord - center_local[None, :]) ** 2, axis=1)
            chosen = np.argpartition(distance, self.voxel_max - 1)[: self.voxel_max]
        else:
            base = np.arange(n, dtype=np.int64)
            extra = np.random.choice(base, self.voxel_max - n, replace=True)
            chosen = np.concatenate([base, extra])
        if self.shuffle:
            np.random.shuffle(chosen)
        coord, feature, label = coord[chosen], feature[chosen], label[chosen]
        coord -= coord.min(axis=0, keepdims=True)
        data = {
            "pos": coord.astype(np.float32, copy=False),
            "x": feature.astype(np.float32, copy=False),
            "y": label.astype(np.int64, copy=False),
        }
        if self.transform is not None:
            data = self.transform(data)
        return data

    def __getitem__(self, idx: int):
        data_index = int(self.data_idx[idx % len(self.data_idx)])
        path = self.data_paths[data_index]
        relative = self.relative_paths[data_index]
        if self.split == "train":
            return self._train_item(path, relative, cached=self.using_train_cache)
        # Full-cloud validation/test is performed by the dedicated streaming evaluator.
        # Returning a deterministic crop here keeps accidental loader iteration bounded.
        state = np.random.get_state()
        np.random.seed(data_index)
        try:
            return self._train_item(path, relative, cached=False)
        finally:
            np.random.set_state(state)

    def __len__(self):
        return len(self.data_idx) * self.loop
