import pickle
from multiprocessing import Lock
from pathlib import Path

import numpy as np
import torch
from sklearn.neighbors import KDTree

from common import PointCloudDataset, grid_subsampling
from s3dis_base import S3DISCollate, S3DISCustomBatch, S3DISSampler, S3DISDataset


CLASS_NAMES = ["Normal", "Burst", "Pit", "Stain", "Warpage", "Pinhole"]
RAW_TO_MERGED = np.asarray([0, 1, 2, 3, 4, 0, 1, 5], dtype=np.int32)


def read_split(split_root, split_name):
    path = Path(split_root) / split_name
    return [line.strip().replace("\\", "/") for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def load_npz(path):
    with np.load(path) as data:
        points = np.asarray(data["points"], dtype=np.float32)
    xyz = np.ascontiguousarray(points[:, :3], dtype=np.float32)
    normals = np.ascontiguousarray(points[:, 3:6], dtype=np.float32)
    raw = np.asarray(np.rint(points[:, 6]), dtype=np.int32)
    if raw.min(initial=0) < 0 or raw.max(initial=0) >= RAW_TO_MERGED.size:
        raise ValueError(f"Raw label outside [0,7]: {path}")
    labels = RAW_TO_MERGED[raw]
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.maximum(norms, 1e-6)
    return xyz, normals.astype(np.float32), labels.astype(np.int32)


class OPTSNDDataset(S3DISDataset):
    def __init__(self, config, data_root, split_root, split_file, set_name, use_potentials=True):
        PointCloudDataset.__init__(self, "OPT-SND")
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
        self.data_root = Path(data_root).resolve()
        self.split_root = Path(split_root).resolve()
        self.relative_files = read_split(self.split_root, split_file)
        self.files = [self.data_root / rel for rel in self.relative_files]
        missing = [str(p) for p in self.files if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing OPT-SND file: {missing[0]}")
        self.cloud_names = [f"{i:04d}_{p.stem}" for i, p in enumerate(self.files)]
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
            rng = np.random.default_rng(1234 if set_name == "training" else 5678)
            for tree in self.pot_trees:
                potential = torch.from_numpy(rng.random(tree.data.shape[0]) * 1e-3)
                min_ind = int(torch.argmin(potential))
                self.potentials.append(potential)
                self.argmin_potentials.append(min_ind)
                self.min_potentials.append(float(potential[min_ind]))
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
            self.potentials = None
            self.min_potentials = None
            self.argmin_potentials = None
            count = config.epoch_steps * config.batch_num
            self.epoch_inds = torch.zeros((2, count), dtype=torch.int64)
            self.epoch_i = torch.zeros(1, dtype=torch.int64)
            self.epoch_i.share_memory_()
            self.epoch_inds.share_memory_()
        self.worker_lock = Lock()

    def load_subsampled_clouds(self):
        dl = self.config.first_subsampling_dl
        cache_dir = Path(self.path) / f"input_{dl:.3f}"
        cache_dir.mkdir(parents=True, exist_ok=True)
        for cloud_name, file_path in zip(self.cloud_names, self.files):
            cache_file = cache_dir / f"{cloud_name}.npz"
            if cache_file.is_file():
                with np.load(cache_file) as data:
                    sub_xyz = np.asarray(data["xyz"], dtype=np.float32)
                    sub_normals = np.asarray(data["normals"], dtype=np.float32)
                    sub_labels = np.asarray(data["labels"], dtype=np.int32)
            else:
                xyz, normals, labels = load_npz(file_path)
                sub_xyz, sub_normals, sub_labels = grid_subsampling(
                    xyz, features=normals, labels=labels, sampleDl=dl
                )
                sub_labels = np.asarray(sub_labels).reshape(-1).astype(np.int32)
                sub_normals = np.asarray(sub_normals, dtype=np.float32)
                sub_normals /= np.maximum(np.linalg.norm(sub_normals, axis=1, keepdims=True), 1e-6)
                np.savez_compressed(cache_file, xyz=sub_xyz, normals=sub_normals, labels=sub_labels)
            tree = KDTree(sub_xyz, leaf_size=20)
            self.input_trees.append(tree)
            self.input_colors.append(sub_normals)
            self.input_labels.append(sub_labels)
            self.cloud_z_mean.append(float(np.mean(sub_xyz[:, 2])))
            self.cloud_z_std.append(float(max(np.std(sub_xyz[:, 2]), 1e-3)))

            coarse_file = cache_dir / f"{cloud_name}_coarse.npz"
            if coarse_file.is_file():
                with np.load(coarse_file) as data:
                    coarse_xyz = np.asarray(data["xyz"], dtype=np.float32)
            else:
                coarse_xyz = grid_subsampling(
                    np.asarray(sub_xyz, dtype=np.float32),
                    sampleDl=self.config.in_radius / 10,
                )
                np.savez_compressed(coarse_file, xyz=coarse_xyz)
            self.pot_trees.append(KDTree(coarse_xyz, leaf_size=20))

            if self.set in ("validation", "test"):
                xyz, _, labels = load_npz(file_path)
                proj_file = cache_dir / f"{cloud_name}_proj.npz"
                if proj_file.is_file():
                    with np.load(proj_file) as data:
                        proj = np.asarray(data["proj"], dtype=np.int32)
                else:
                    proj = tree.query(xyz, return_distance=False).reshape(-1).astype(np.int32)
                    np.savez_compressed(proj_file, proj=proj)
                self.test_proj.append(proj)
                self.validation_labels.append(labels)
                self.raw_points.append(xyz)
        self.num_clouds = len(self.input_trees)

    def load_evaluation_points(self, file_path):
        return load_npz(file_path)[0]


__all__ = [
    "CLASS_NAMES",
    "OPTSNDDataset",
    "S3DISCollate",
    "S3DISCustomBatch",
    "S3DISSampler",
    "load_npz",
    "read_split",
]
