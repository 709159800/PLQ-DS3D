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
for path in (ROOT, ROOT / "libs"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from rsrd_kpconvx.constants import (
    EXPECTED_HASHES,
    PROTOCOL_NAME,
    VOXEL_CLASS_WEIGHTS,
)
from rsrd_kpconvx.data import file_sha256
from rsrd_kpconvx.evaluation import evaluate_split, save_evaluation_outputs
from rsrd_kpconvx.model import RSRDKPConvX


def parse_args():
    parser = argparse.ArgumentParser("KPConvX-L fixed RSRD Test-90 evaluation")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "rsrd_kpconvx_l_z.yaml"),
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
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    model = RSRDKPConvX(
        input_channels=int(cfg["in_channels"]),
        num_classes=int(cfg["num_classes"]),
        subsample_size=float(cfg["voxel_size"]),
        neighbor_limits=tuple(cfg["model"]["neighbor_limits"]),
        layer_blocks=tuple(cfg["model"]["layer_blocks"]),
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
        / "rsrd_official90_v1"
        / "KPConvX-L-Z"
        / (
            f"{checkpoint_path.parent.parent.name}-"
            f"{checkpoint_path.stem}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
        )
    )
    metrics = evaluate_split(
        model=model,
        data_root=data_root,
        split_file="test.txt",
        voxel_size=float(cfg["voxel_size"]),
        device=device,
        description="RSRD fixed Test-90 (full original points)",
        limit=args.limit,
        out_dir=out_dir,
        save_ply=not args.no_ply,
        save_probabilities=not args.no_probabilities,
    )
    variant = checkpoint.get("variant", "baseline")
    metadata = {
        "created_at": datetime.now().astimezone().isoformat(),
        "protocol": PROTOCOL_NAME,
        "model_name": "KPConvX-L-Z",
        "official_variant": "KPConvX-L",
        "variant": variant,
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
            "geometry": "mean aligned XYZ per occupied 0.01 m voxel",
            "feature": "mean aligned local height z per occupied voxel",
            "in_channels": 1,
            "rgb_used_as_model_input": False,
        },
        "raw_point_restoration": (
            "voxel probability broadcast through inverse map"
        ),
        "full_original_points": True,
        "voting": False,
        "class_weights": (
            VOXEL_CLASS_WEIGHTS.tolist() if variant == "weighted" else None
        ),
        "label_smoothing": (
            cfg["loss"]["weighted_label_smoothing"]
            if variant == "weighted"
            else cfg["loss"]["baseline_label_smoothing"]
        ),
        "device": torch.cuda.get_device_name(args.gpu),
    }
    save_evaluation_outputs(out_dir, metrics, metadata)
    reported = {
        **metadata,
        **{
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
                "ap_background",
                "ap_defect",
                "map",
            )
        },
    }
    print(json.dumps(reported, indent=2))
    print(f"[RSRD] Saved: {out_dir}")


if __name__ == "__main__":
    main()
