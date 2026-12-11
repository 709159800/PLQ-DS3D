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

from cps3d_kpconvx.constants import CLASS_WEIGHTS, EXPECTED_HASHES
from cps3d_kpconvx.data import build_voxel_cache, file_sha256
from cps3d_kpconvx.evaluation import evaluate_split, save_evaluation_outputs
from cps3d_kpconvx.memory import cleanup_cuda_cache
from cps3d_kpconvx.model import CPS3DKPConvX


def parse_args():
    parser = argparse.ArgumentParser(
        "KPConvX-L CPS3D-Seg fixed Test-195 evaluation"
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "cps3dseg_kpconvx_l_z.yaml"),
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
        raise RuntimeError(f"Fixed Test split SHA256 mismatch: {test_hash}")
    build_voxel_cache(
        data_root=data_root,
        voxel_size=float(cfg["voxel_size"]),
    )

    checkpoint_path = Path(args.checkpoint).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    model = CPS3DKPConvX(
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
        raise RuntimeError("CUDA is required for official KPConvX-L")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    model.to(device).eval()
    cleanup_cuda_cache(device, "before fixed Test-195", force=True)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = (
        Path(args.out_dir).resolve()
        if args.out_dir
        else ROOT
        / "test_results"
        / "fixed_195"
        / (
            f"{checkpoint_path.parent.parent.name}-"
            f"{checkpoint_path.stem}-{timestamp}"
        )
    )
    metrics = evaluate_split(
        model=model,
        data_root=data_root,
        split_file="test.txt",
        voxel_size=float(cfg["voxel_size"]),
        device=device,
        description="KPConvX CPS3D-Seg fixed Test (full original points)",
        limit=args.limit,
        out_dir=out_dir,
        save_ply=not args.no_ply,
        save_probabilities=not args.no_probabilities,
        cache_cleanup=lambda label, force=False: cleanup_cuda_cache(
            device, label, force=force
        ),
    )
    cleanup_cuda_cache(device, "after fixed Test-195", force=True)
    metadata = {
        "created_at": datetime.now().astimezone().isoformat(),
        "model_name": "KPConvX-L-Z",
        "official_variant": "KPConvX-L",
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
            "geometry": "mean normalized XYZ per occupied voxel",
            "feature": "mean normalized z per occupied voxel",
            "in_channels": 1,
        },
        "raw_point_restoration": (
            "voxel probability broadcast through inverse map"
        ),
        "full_original_points": True,
        "class_weights": CLASS_WEIGHTS.tolist(),
        "label_smoothing": 0.0,
    }
    save_evaluation_outputs(out_dir, metrics, metadata)
    report_keys = (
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
    print(
        json.dumps(
            {**metadata, **{key: metrics[key] for key in report_keys}},
            indent=2,
        )
    )
    print(f"[CPS3D] Saved: {out_dir}")


if __name__ == "__main__":
    main()
