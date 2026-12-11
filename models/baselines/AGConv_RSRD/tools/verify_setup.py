import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agconv_core"))
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from common import PointCloudDataset, batch_neighbors
from models.architectures import Net
from s3dis_base import S3DISCustomBatch
from agconv_rsrd.config import RSRDConfig
from agconv_rsrd.dataset import defect_priority_grid, load_cloud, read_split


EXPECTED_HASHES = {
    "train.txt": "b8bac0f252e59e691b660bf50792066b43f5beb2f87c95d0dbab43ce296569c2",
    "val.txt": "951a6da73483049df743911665719861cd09a158e783841bff00431e95f41110",
    "test.txt": "c153840ca8fe45a77535d8611cc67f5570133d3274787953661d3e918d251a23",
}


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class MiniDataset(PointCloudDataset):
    def __init__(self, config):
        super().__init__("verify")
        self.config = config
        self.neighborhood_limits = [32, 40, 48, 56, 64]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--skip-gpu", action="store_true")
    args = parser.parse_args()
    data_root = ROOT / "data_cache" / "rsrd_official90_v1"
    split_root = ROOT / "data_splits"
    expected_counts = {"train.txt": 496, "val.txt": 124, "test.txt": 90}
    split_sets = {}
    for name, count in expected_counts.items():
        rows = read_split(split_root, name)
        assert len(rows) == count, (name, len(rows), count)
        assert all((data_root / row).is_file() for row in rows)
        actual_hash = file_hash(split_root / name)
        assert actual_hash == EXPECTED_HASHES[name], (name, actual_hash)
        split_sets[name] = set(rows)
        print(f"[OK] {name}: {count} | sha256={actual_hash}")
    assert not split_sets["train.txt"] & split_sets["val.txt"]
    assert not split_sets["train.txt"] & split_sets["test.txt"]
    assert not split_sets["val.txt"] & split_sets["test.txt"]
    print("[OK] Train/Val/Test overlap: 0")

    first = read_split(split_root, "train.txt")[0]
    xyz, labels, _ = load_cloud(data_root / first)
    sub_xyz, sub_labels = defect_priority_grid(xyz, labels, 0.01)
    assert set(np.unique(sub_labels)).issubset({0, 1})
    print(
        f"[OK] voxel 0.0100 defect-priority: raw={len(xyz):,}, "
        f"occupied={len(sub_xyz):,}, points/voxel={len(xyz)/len(sub_xyz):.3f}"
    )
    query = sub_xyz[:32].astype(np.float32)
    neighbors = batch_neighbors(
        query, sub_xyz.astype(np.float32), np.array([len(query)], np.int32),
        np.array([len(sub_xyz)], np.int32), 0.025,
    )
    print(f"[OK] compiled radius-neighbor extension: {neighbors.shape}")
    if args.skip_gpu:
        print("[SKIP] model forward")
        return

    config = RSRDConfig(weighted=True)
    mini = MiniDataset(config)
    rng = np.random.default_rng(7573)
    points = rng.normal(size=(2200, 3)).astype(np.float32) * 0.20
    features = np.concatenate([
        np.ones((len(points), 1), np.float32),
        points[:, 2:3],
    ], axis=1)
    labels = rng.integers(0, 2, len(points), dtype=np.int32)
    input_list = mini.segmentation_inputs(points, features, labels, np.array([len(points)], np.int32))
    input_list += [
        np.ones((1, 3), np.float32), np.eye(3, dtype=np.float32)[None],
        np.array([0], np.int32), np.array([0], np.int32), np.arange(len(points), dtype=np.int32),
    ]
    batch = S3DISCustomBatch([input_list])
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu")
    batch.to(device)
    model = Net(config, np.arange(2, dtype=np.int32), np.array([], dtype=np.int32)).to(device)
    with torch.inference_mode():
        output = model(batch, config)
    assert output.shape == (len(points), 2), output.shape
    print(f"[OK] model forward on {device}: {tuple(output.shape)}")


if __name__ == "__main__":
    main()
