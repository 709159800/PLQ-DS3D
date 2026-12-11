from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("CUMM_CUDA_ARCH_LIST", "12.0")
os.environ.setdefault("CUMM_DISABLE_JIT", "1")
os.environ.setdefault("SPCONV_DISABLE_JIT", "1")

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cps3d_oacnns.constants import CLASS_WEIGHTS, EXPECTED_HASHES
from cps3d_oacnns.data import file_sha256, read_split
from cps3d_oacnns.evaluation import evaluate_split, save_evaluation_outputs
from cps3d_oacnns.model import OACNNs


def parse_args():
    parser = argparse.ArgumentParser("CPS3D-Seg fixed Test-195 evaluation")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "cps3dseg_oacnns_v1m1_z.yaml"),
    )
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-ply", action="store_true")
    parser.add_argument("--no-probabilities", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    data_root = Path(cfg["data_root"])
    test_path = data_root / "splits" / "test.txt"
    test_hash = file_sha256(test_path)
    if test_hash != EXPECTED_HASHES["test.txt"]:
        raise RuntimeError(f"Fixed Test manifest SHA256 mismatch: {test_hash}")

    checkpoint_path = Path(args.checkpoint).resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = OACNNs(
        in_channels=int(cfg["in_channels"]),
        num_classes=int(cfg["num_classes"]),
        **cfg["model"],
    )
    model.load_state_dict(
        {
            key.removeprefix("module."): value
            for key, value in checkpoint["model"].items()
        },
        strict=True,
    )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    model.to(device).eval()

    out_dir = (
        Path(args.out_dir).resolve()
        if args.out_dir
        else ROOT
        / "test_results"
        / "fixed_195"
        / f"{checkpoint_path.parent.parent.name}-{checkpoint_path.stem}"
    )
    metrics = evaluate_split(
        model=model,
        data_root=data_root,
        split_file="test.txt",
        voxel_size=float(cfg["voxel_size"]),
        device=device,
        description="CPS3D-Seg fixed Test (full original points)",
        limit=args.limit,
        out_dir=out_dir,
        save_ply=not args.no_ply,
        save_probabilities=not args.no_probabilities,
    )
    metadata = {
        "created_at": datetime.now().astimezone().isoformat(),
        "model_name": "OACNNs-v1m1-Z",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "data_root": str(data_root.resolve()),
        "fixed_test_split": str(test_path.resolve()),
        "fixed_test_split_sha256": test_hash,
        "samples": metrics["samples"],
        "points": metrics["points"],
        "voxel_size": float(cfg["voxel_size"]),
        "input": {
            "geometry": "per-cloud normalized XYZ -> sparse grid_coord",
            "feature": "mean normalized z per occupied voxel",
            "in_channels": 1,
        },
        "raw_point_restoration": "voxel probability broadcast through inverse map",
        "full_original_points": True,
        "class_weights": CLASS_WEIGHTS.tolist(),
        "label_smoothing": 0.0,
    }
    save_evaluation_outputs(out_dir, metrics, metadata)
    print(json.dumps({**metadata, **{
        key: metrics[key]
        for key in (
            "oa",
            "macc",
            "miou",
            "iou_background",
            "iou_defect",
            "precision_defect",
            "recall_defect",
            "f1_defect",
            "ap_defect",
        )
    }}, indent=2))
    print(f"[CPS3D] Saved: {out_dir}")


if __name__ == "__main__":
    main()
