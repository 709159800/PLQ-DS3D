from multiprocessing import Lock
from pathlib import Path

import numpy as np
import torch
from sklearn.neighbors import KDTree

from common import PointCloudDataset, grid_subsampling
from s3dis_base import S3DISCollate, S3DISCustomBatch, S3DISSampler, S3DISDataset


CLASS_NAMES = ["Background", "BumpPothole"]


def read_split(split_root, split_name):
    path = Path(split_root) / split_name
    rows = [
        line.strip().replace("\\", "/")
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]
    sample_ids = [Path(row).stem for row in rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise RuntimeError(f"Duplicate RSRD sample IDs: {path}")
    return rows


def load_cloud(path):
    data = np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
    if data.ndim != 2 or data.shape[1] != 4:
        raise ValueError(f"Expected N x 4 RSRD XYZL array: {path}, got {data.shape}")
    if not np.isfinite(data).all():
        raise ValueError(f"Non-finite RSRD values: {path}")
    raw_xyz = np.ascontiguousarray(data[:, :3], dtype=np.float32)
    labels = np.asarray(np.rint(data[:, 3]), dtype=np.int32)
    if labels.min(initial=0) < 0 or labels.max(initial=0) > 1:
        raise ValueError(f"Binary label outside [0,1]: {path}")
    xyz = raw_xyz - raw_xyz.mean(axis=0, keepdims=True)
    xyz[:, 2] -= xyz[:, 2].min()
    xyz = np.ascontiguousarray(xyz, dtype=np.float32)
    return xyz, labels, raw_xyz


def defect_priority_grid(xyz, labels, voxel_size, return_inverse=False):
    keys = np.floor(xyz / voxel_size).astype(np.int32)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    count = np.bincount(inverse).astype(np.float32)
    sub_xyz = np.zeros((len(count), 3), dtype=np.float32)
    for axis in range(3):
        sub_xyz[:, axis] = np.bincount(inverse, weights=xyz[:, axis], minlength=len(count)) / count
    sub_labels = np.zeros(len(count), dtype=np.int32)
    np.maximum.at(sub_labels, inverse, labels)
    if return_inverse:
        return sub_xyz, sub_labels, inverse.astype(np.int32)
    return sub_xyz, sub_labels


class RSRDDataset(S3DISDataset):
    def __init__(self, config, data_root, split_root, split_file, set_name, use_potentials=True):
        PointCloudDataset.__init__(self, "RSRD")
        self.label_to_names = {i: name for i, name in enumerate(CLASS_NAMES)}
        self.init_labels()
        self.ignored_labels = np.array([], dtype=np.int32)
        self.path = str(Path(split_root).resolve().parent / "data_cache")
        Path(self.path).mkdir(parents=True, exist_ok=True)
        self.dataset_task = "cloud_segmentation"
        config.num_classes = self.num_classes
        config.dataset_task = self.dataset_task
        self.config = config
        self.set = set_name
        self.use_potentials = use_potentials
        self.feature_mode = "z"
        self.data_root = Path(data_root).resolve()
        self.split_root = Path(split_root).resolve()
        self.relative_paths = read_split(self.split_root, split_file)
        self.cloud_names = [Path(relative_path).stem for relative_path in self.relative_paths]
        self.files = [self.data_root / relative_path for relative_path in self.relative_paths]
        missing = [str(path) for path in self.files if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing RSRD file: {missing[0]}")
        self.epoch_n = (
            config.epoch_steps * config.batch_num
            if set_name == "training"
            else config.validation_size * config.batch_num
        )

        self.input_trees = []
        self.input_colors = []
        self.input_labels = []
        self.pot_trees = []
        self.test_proj = []
        self.validation_labels = []
        self.raw_points = []
        self.cloud_z_mean = []
        self.cloud_z_std = []
        self.num_clouds = 0
        self.load_subsampled_clouds()

        self.batch_limit = torch.tensor([1], dtype=torch.float32)
        self.batch_limit.share_memory_()
        self.neighborhood_limits = []
        if use_potentials:
            self.potentials = []
            self.min_potentials = []
            self.argmin_potentials = []
            rng = np.random.default_rng(20260724 if set_name == "training" else 20270724)
            for tree in self.pot_trees:
                potential = torch.from_numpy(rng.random(tree.data.shape[0]) * 1e-3)
                index = int(torch.argmin(potential))
                self.potentials.append(potential)
                self.argmin_potentials.append(index)
                self.min_potentials.append(float(potential[index]))
            self.argmin_potentials = torch.tensor(self.argmin_potentials, dtype=torch.int64)
            self.min_potentials = torch.tensor(self.min_potentials, dtype=torch.float64)
            self.argmin_potentials.share_memory_()
            self.min_potentials.share_memory_()
            for potential in self.potentials:
                potential.share_memory_()
            self.worker_waiting = torch.zeros(config.input_threads, dtype=torch.int32)
            self.worker_waiting.share_memory_()
            self.epoch_inds = None
            self.epoch_i = 0
        else:
            count = config.epoch_steps * config.batch_num
            self.potentials = None
            self.min_potentials = None
            self.argmin_potentials = None
            self.epoch_inds = torch.zeros((2, count), dtype=torch.int64)
            self.epoch_i = torch.zeros(1, dtype=torch.int64)
            self.epoch_i.share_memory_()
            self.epoch_inds.share_memory_()
        self.worker_lock = Lock()

    def load_subsampled_clouds(self):
        voxel = self.config.first_subsampling_dl
        cache_dir = Path(self.path) / f"rsrd_input_{voxel:.4f}_defect_priority_v1"
        cache_dir.mkdir(parents=True, exist_ok=True)
        for cloud_name, file_path in zip(self.cloud_names, self.files):
            cache_file = cache_dir / f"{cloud_name}.npz"
            if cache_file.is_file():
                with np.load(cache_file) as data:
                    sub_xyz = np.asarray(data["xyz"], dtype=np.float32)
                    sub_labels = np.asarray(data["labels"], dtype=np.int32)
            else:
                xyz, labels, _ = load_cloud(file_path)
                sub_xyz, sub_labels = defect_priority_grid(xyz, labels, voxel)
                np.savez_compressed(cache_file, xyz=sub_xyz, labels=sub_labels)
            tree = KDTree(sub_xyz, leaf_size=20)
            self.input_trees.append(tree)
            self.input_colors.append(np.empty((len(sub_xyz), 0), dtype=np.float32))
            self.input_labels.append(sub_labels)
            self.cloud_z_mean.append(0.0)
            self.cloud_z_std.append(1.0)

            coarse_file = cache_dir / f"{cloud_name}_coarse.npz"
            if coarse_file.is_file():
                with np.load(coarse_file) as data:
                    coarse_xyz = np.asarray(data["xyz"], dtype=np.float32)
            else:
                coarse_xyz = grid_subsampling(
                    sub_xyz.astype(np.float32), sampleDl=self.config.in_radius / 10
                )
                np.savez_compressed(coarse_file, xyz=coarse_xyz)
            self.pot_trees.append(KDTree(coarse_xyz, leaf_size=20))

            if self.set in ("validation", "test"):
                xyz, labels, raw_xyz = load_cloud(file_path)
                projection_file = cache_dir / f"{cloud_name}_proj.npz"
                if projection_file.is_file():
                    with np.load(projection_file) as data:
                        projection = np.asarray(data["proj"], dtype=np.int32)
                else:
                    rebuilt_xyz, _, projection = defect_priority_grid(
                        xyz, labels, voxel, return_inverse=True
                    )
                    if rebuilt_xyz.shape != sub_xyz.shape or not np.allclose(
                        rebuilt_xyz, sub_xyz, atol=1e-6
                    ):
                        raise RuntimeError(f"Voxel inverse-map mismatch: {cloud_name}")
                    np.savez_compressed(projection_file, proj=projection)
                self.test_proj.append(projection)
                self.validation_labels.append(labels)
                self.raw_points.append(raw_xyz)
        self.num_clouds = len(self.input_trees)

    def load_evaluation_points(self, file_path):
        return load_cloud(file_path)[2]


__all__ = [
    "CLASS_NAMES",
    "RSRDDataset",
    "S3DISCollate",
    "S3DISCustomBatch",
    "S3DISSampler",
    "defect_priority_grid",
    "load_cloud",
    "read_split",
]
