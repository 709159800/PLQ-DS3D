import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agconv_core"))
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from common import PointCloudDataset, batch_neighbors, grid_subsampling
from models.architectures import Net
from s3dis_base import S3DISCustomBatch
from agconv_optsnd.config import OPTSNDConfig
from agconv_optsnd.dataset import load_npz, read_split


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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
    data_root = Path(r"__PUBLIC_DATA_ROOT__/OPT-SND")
    split_root = ROOT / "data_splits"
    expected = {"train.txt": 593, "val.txt": 149, "test_unique.txt": 163}
    for name, count in expected.items():
        rows = read_split(split_root, name)
        assert len(rows) == count, (name, len(rows), count)
        assert all((data_root / row).is_file() for row in rows)
        print(f"[OK] {name}: {count} | sha256={file_hash(split_root / name)}")

    first = read_split(split_root, "train.txt")[0]
    xyz, normals, labels = load_npz(data_root / first)
    subsampled = grid_subsampling(xyz, features=normals, labels=labels, sampleDl=0.03)
    print(f"[OK] voxel 0.03: raw={len(xyz):,}, retained={len(subsampled[0]):,}")
    query = xyz[:32].astype(np.float32)
    neighbors = batch_neighbors(
        query, xyz.astype(np.float32), np.array([len(query)], np.int32),
        np.array([len(xyz)], np.int32), 0.075,
    )
    print(f"[OK] compiled radius-neighbor extension: {neighbors.shape}")
    if args.skip_gpu:
        print("[SKIP] model forward")
        return

    config = OPTSNDConfig()
    mini = MiniDataset(config)
    rng = np.random.default_rng(7)
    points = rng.normal(size=(2200, 3)).astype(np.float32) * 0.5
    features = np.concatenate([
        np.ones((len(points), 1), np.float32),
        rng.normal(size=(len(points), 3)).astype(np.float32),
        points[:, 2:3],
    ], axis=1)
    labels = rng.integers(0, 6, len(points), dtype=np.int32)
    input_list = mini.segmentation_inputs(points, features, labels, np.array([len(points)], np.int32))
    input_list += [
        np.ones((1, 3), np.float32), np.eye(3, dtype=np.float32)[None],
        np.array([0], np.int32), np.array([0], np.int32), np.arange(len(points), dtype=np.int32),
    ]
    batch = S3DISCustomBatch([input_list])
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu")
    batch.to(device)
    model = Net(config, np.arange(6, dtype=np.int32), np.array([], dtype=np.int32)).to(device)
    with torch.inference_mode():
        output = model(batch, config)
    assert output.shape == (len(points), 6), output.shape
    print(f"[OK] model forward on {device}: {tuple(output.shape)}")


if __name__ == "__main__":
    main()
