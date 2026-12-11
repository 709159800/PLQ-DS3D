from __future__ import annotations

from pathlib import Path

import numpy as np

from common import PointCloudDataset
from s3dis_base import S3DISCollate, S3DISCustomBatch

from .config import CLASS_NAMES


def read_split(split_root, split_name):
    path = Path(split_root) / split_name
    return [
        line.strip().replace("\\", "/")
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


class FRD3DSphereDataset(PointCloudDataset):
    """Memory-bounded official-style local-sphere input pipeline for FRD3D."""

    def __init__(
        self,
        config,
        split_root,
        split_file,
        set_name,
        cache_root,
        index_root=None,
        sampling_mode="hybrid50",
        candidate_count=512,
    ):
        super().__init__("FRD3D")
        self.config = config
        self.set = set_name
        self.use_potentials = True
        self.dataset_task = "cloud_segmentation"
        self.label_to_names = {i: name for i, name in enumerate(CLASS_NAMES)}
        self.init_labels()
        self.ignored_labels = np.asarray([], dtype=np.int32)
        self.split_root = Path(split_root).resolve()
        self.relative_files = read_split(self.split_root, split_file)
        self.cache_root = Path(cache_root).resolve()
        self.files = [self.cache_root / relative for relative in self.relative_files]
        missing = [str(path) for path in self.files if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing FRD3D 0.01 mm cache: {missing[0]}")
        self.cloud_names = [Path(relative).with_suffix("").as_posix().replace("/", "__") for relative in self.relative_files]
        self.num_clouds = len(self.files)
        self.path = str(Path(__file__).resolve().parents[1] / "data_cache" / "calibration")
        Path(self.path).mkdir(parents=True, exist_ok=True)
        self.sampling_mode = sampling_mode if set_name == "training" else "official_potential"
        if self.sampling_mode not in {"official_potential", "hybrid50"}:
            raise ValueError(f"Unknown sampling mode: {self.sampling_mode}")
        self.steps = config.epoch_steps if set_name == "training" else config.validation_size
        self.candidate_count = int(candidate_count)
        self.rng = np.random.default_rng(20260817 if set_name == "training" else 20260818)
        self.neighborhood_limits = []
        self._build_potential_candidates()
        self.index_root = Path(index_root).resolve() if index_root else None
        self.class_indices = None
        self.class_clouds = None
        if self.sampling_mode == "hybrid50":
            self._load_defect_indices()
        self.defect_class_cursor = 0

    def __len__(self):
        return int(self.steps)

    def _load_array(self, cloud_index):
        array = np.load(self.files[int(cloud_index)], allow_pickle=False, mmap_mode="r")
        if array.ndim != 2 or array.shape[1] != 5:
            raise ValueError(f"Expected cached [N,5], got {array.shape}: {self.files[int(cloud_index)]}")
        return array

    def _build_potential_candidates(self):
        candidate_xyz = []
        candidate_indices = []
        for cloud_index in range(self.num_clouds):
            array = self._load_array(cloud_index)
            count = min(self.candidate_count, len(array))
            indices = np.linspace(0, len(array) - 1, count, dtype=np.int64)
            if count < self.candidate_count:
                indices = np.resize(indices, self.candidate_count)
            candidate_indices.append(indices.astype(np.int32))
            candidate_xyz.append(np.asarray(array[indices, :3], dtype=np.float32))
        self.candidate_indices = np.stack(candidate_indices, axis=0)
        self.candidate_xyz = np.stack(candidate_xyz, axis=0)
        self.candidate_potentials = self.rng.random(
            (self.num_clouds, self.candidate_count), dtype=np.float64
        ) * 1e-3
        self.min_potentials = self.candidate_potentials.min(axis=1)

    def _load_defect_indices(self):
        if self.index_root is None:
            raise ValueError("hybrid50 sampling requires an index_root")
        self.class_indices = []
        class_clouds = {class_id: [] for class_id in range(1, 5)}
        for cloud_index, relative in enumerate(self.relative_files):
            index_path = self.index_root / Path(relative).with_suffix(".npz")
            if not index_path.is_file():
                raise FileNotFoundError(f"Missing train class-index cache: {index_path}")
            with np.load(index_path, allow_pickle=False) as archive:
                mapping = {
                    class_id: np.asarray(archive[f"class_{class_id}"], dtype=np.int32)
                    for class_id in range(1, 5)
                }
            self.class_indices.append(mapping)
            for class_id, indices in mapping.items():
                if indices.size:
                    class_clouds[class_id].append(cloud_index)
        self.class_clouds = {
            key: np.asarray(value, dtype=np.int32) for key, value in class_clouds.items()
        }
        empty = [class_id for class_id, clouds in self.class_clouds.items() if not clouds.size]
        if empty:
            raise RuntimeError(f"No cached train points for defect classes: {empty}")

    def potential_state(self):
        return np.asarray(self.candidate_potentials, dtype=np.float32)

    def restore_potential_state(self, state):
        if state is None:
            return
        state = np.asarray(state, dtype=np.float64)
        if state.shape != self.candidate_potentials.shape:
            return
        self.candidate_potentials[...] = state
        self.min_potentials = self.candidate_potentials.min(axis=1)

    def _official_center(self):
        cloud_index = int(np.argmin(self.min_potentials))
        candidate_index = int(np.argmin(self.candidate_potentials[cloud_index]))
        center = self.candidate_xyz[cloud_index, candidate_index].copy()
        distances2 = np.sum((self.candidate_xyz[cloud_index] - center) ** 2, axis=1)
        radius2 = float(self.config.in_radius) ** 2
        weights = np.square(1.0 - distances2 / radius2)
        weights[distances2 > radius2] = 0.0
        self.candidate_potentials[cloud_index] += weights
        self.min_potentials[cloud_index] = self.candidate_potentials[cloud_index].min()
        return cloud_index, center, int(self.candidate_indices[cloud_index, candidate_index])

    def _defect_center(self):
        class_id = 1 + (self.defect_class_cursor % 4)
        self.defect_class_cursor += 1
        clouds = self.class_clouds[class_id]
        cloud_index = int(clouds[int(self.rng.integers(len(clouds)))])
        indices = self.class_indices[cloud_index][class_id]
        point_index = int(indices[int(self.rng.integers(len(indices)))])
        array = self._load_array(cloud_index)
        center = np.asarray(array[point_index, :3], dtype=np.float32).copy()
        return cloud_index, center, point_index

    def _choose_center(self):
        if self.sampling_mode == "hybrid50" and self.rng.random() < 0.5:
            return self._defect_center()
        return self._official_center()

    def query_sphere(self, cloud_index, center):
        array = self._load_array(cloud_index)
        radius = float(self.config.in_radius)
        y = array[:, 1]
        low = int(np.searchsorted(y, center[1] - radius, side="left"))
        high = int(np.searchsorted(y, center[1] + radius, side="right"))
        band_xyz = np.asarray(array[low:high, :3], dtype=np.float32)
        inside = np.sum((band_xyz - center.reshape(1, 3)) ** 2, axis=1) <= radius * radius
        indices = np.flatnonzero(inside).astype(np.int64) + low
        if not indices.size:
            nearest = int(np.argmin(np.sum((band_xyz - center.reshape(1, 3)) ** 2, axis=1)))
            indices = np.asarray([low + nearest], dtype=np.int64)
        return indices.astype(np.int32)

    def build_batch(self, sphere_specs, augment=False):
        point_parts = []
        feature_parts = []
        label_parts = []
        index_parts = []
        lengths = []
        cloud_indices = []
        center_indices = []
        scales = []
        rotations = []
        for cloud_index, center, center_index, input_indices in sphere_specs:
            array = self._load_array(cloud_index)
            xyz = np.asarray(array[input_indices, :3], dtype=np.float32)
            points = xyz - np.asarray(center, dtype=np.float32).reshape(1, 3)
            luminance = np.asarray(array[input_indices, 3:4], dtype=np.float32)
            labels = np.asarray(np.rint(array[input_indices, 4]), dtype=np.int64)
            if labels.min(initial=0) < 0 or labels.max(initial=0) >= len(CLASS_NAMES):
                raise ValueError(f"Label outside [0,4]: {self.files[int(cloud_index)]}")
            if augment:
                points, scale, rotation = self.augmentation_transform(points)
            else:
                scale = np.ones(3, dtype=np.float32)
                rotation = np.eye(3, dtype=np.float32)
            point_parts.append(np.ascontiguousarray(points, dtype=np.float32))
            feature_parts.append(luminance)
            label_parts.append(labels)
            index_parts.append(np.asarray(input_indices, dtype=np.int32))
            lengths.append(len(points))
            cloud_indices.append(int(cloud_index))
            center_indices.append(int(center_index))
            scales.append(scale)
            rotations.append(rotation)
        stacked_points = np.concatenate(point_parts, axis=0)
        luminance = np.concatenate(feature_parts, axis=0)
        stacked_features = np.hstack(
            (np.ones((len(stacked_points), 1), dtype=np.float32), luminance)
        )
        labels = np.concatenate(label_parts, axis=0)
        lengths = np.asarray(lengths, dtype=np.int32)
        result = self.segmentation_inputs(stacked_points, stacked_features, labels, lengths)
        result += [
            np.asarray(scales, dtype=np.float32),
            np.asarray(rotations, dtype=np.float32),
            np.asarray(cloud_indices, dtype=np.int32),
            np.asarray(center_indices, dtype=np.int32),
            np.concatenate(index_parts).astype(np.int32, copy=False),
        ]
        return result

    def __getitem__(self, batch_index):
        spheres = []
        for _ in range(int(self.config.batch_num)):
            cloud_index, center, center_index = self._choose_center()
            input_indices = self.query_sphere(cloud_index, center)
            spheres.append((cloud_index, center, center_index, input_indices))
        return self.build_batch(spheres, augment=self.set == "training")


__all__ = [
    "CLASS_NAMES",
    "FRD3DSphereDataset",
    "S3DISCollate",
    "S3DISCustomBatch",
    "read_split",
]
