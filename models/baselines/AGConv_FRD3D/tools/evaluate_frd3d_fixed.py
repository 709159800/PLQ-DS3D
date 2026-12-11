from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agconv_core"))
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from models.architectures import Net
from agconv_frd3d.config import CLASS_NAMES, FRD3DConfig
from agconv_frd3d.dataset import FRD3DSphereDataset
from agconv_frd3d.evaluation import evaluate_full_split, save_metric_artifacts


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Fixed FRD3D Test-152 for AGConv")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument(
        "--data-root",
        default=r"__FRD3D_ROOT__/PointCloud_NPY",
    )
    parser.add_argument(
        "--split-root",
        default=str(ROOT / "data_splits" / "FRD3D_fixed_v1"),
    )
    parser.add_argument("--eval-cache-root", default=str(ROOT / "data_cache" / "voxel001_v1"))
    parser.add_argument("--no-ply", action="store_true")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint).resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = FRD3DConfig(weighted=bool(checkpoint.get("weighted", True)))
    cache_base = Path(args.eval_cache_root).resolve()
    test_cache = cache_base / "test"
    test_inverse = cache_base / "test_inverse"
    marker = test_cache / "cache_complete.json"
    if not marker.is_file():
        raise FileNotFoundError(f"Complete Test-152 cache missing: {marker}")
    dataset = FRD3DSphereDataset(
        config,
        args.split_root,
        "test.txt",
        "test",
        test_cache,
        sampling_mode="official_potential",
    )
    calibration = ROOT / "data_cache" / "calibration" / "neighbors_voxel001_radius090.json"
    if not calibration.is_file():
        raise FileNotFoundError(f"Run training preflight/calibration first: {calibration}")
    dataset.neighborhood_limits = [
        int(value) for value in json.loads(calibration.read_text(encoding="utf-8"))["neighbor_limits"]
    ]
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu")
    model = Net(config, np.arange(len(CLASS_NAMES), dtype=np.int32), np.asarray([], dtype=np.int32)).to(device)
    model.load_state_dict({key.removeprefix("module."): value for key, value in checkpoint["model"].items()})
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_dir = ROOT / "test_results" / "fixed_152" / f"{checkpoint_path.parent.parent.name}-{checkpoint_path.stem}-{stamp}"
    ply_dir = None if args.no_ply else output_dir / "ply"
    metrics, per_cloud = evaluate_full_split(
        model,
        dataset,
        config,
        device,
        args.data_root,
        test_inverse,
        output_ply_dir=ply_dir,
    )
    split_path = Path(args.split_root) / "test.txt"
    metadata = {
        "model": "official AGConv/AdaptConv semantic architecture",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "fixed_test_protocol": "FRD3D_fixed_v1",
        "fixed_test_split": str(split_path),
        "fixed_test_split_sha256": sha256(split_path),
        "test_clouds": 152,
        "complete_raw_points": True,
        "voxel_size_mm": 0.01,
        "inverse_map_to_every_raw_point": True,
        "class_weight": config.class_w or None,
    }
    save_metric_artifacts(output_dir, metrics, per_cloud, metadata)
    print(
        f"[FRD3D] Fixed Test-152 OA {metrics['oa']:.2f} mAcc {metrics['macc']:.2f} "
        f"mIoU {metrics['miou']:.2f} defect_mIoU {metrics['defect_miou']:.2f} "
        f"mAP {metrics['map']:.2f} defect_mAP {metrics['defect_map']:.2f}"
    )
    print(f"[FRD3D] IoU per class: {np.round(metrics['iou_per_class'], 2)}")
    print(f"[FRD3D] AP per class: {np.round(metrics['ap_per_class'], 2)}")
    print(f"[FRD3D] P/R/F1 per class: {np.round(metrics['precision_per_class'], 2)} / {np.round(metrics['recall_per_class'], 2)} / {np.round(metrics['f1_per_class'], 2)}")
    print(f"[FRD3D] Union defect P/R/F1: {metrics['defect_precision']:.2f}/{metrics['defect_recall']:.2f}/{metrics['defect_f1']:.2f}")
    print(f"[FRD3D] Results: {output_dir}")


if __name__ == "__main__":
    main()
