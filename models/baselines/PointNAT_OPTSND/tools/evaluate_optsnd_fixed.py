from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pointnat_optsnd.constants import CLASS_NAMES, VOXEL_MAX, VOXEL_SIZE  # noqa: E402
from pointnat_optsnd.data import file_sha256, resolve_paths  # noqa: E402
from pointnat_optsnd.evaluation import evaluate_paths, save_evaluation_outputs  # noqa: E402
from pointnat_optsnd.model import PointNATSemanticSeg, parameter_count  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default=r"__PUBLIC_DATA_ROOT__/OPT-SND")
    parser.add_argument("--split-root", default=str(ROOT / "data_splits"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-ply", action="store_true")
    parser.add_argument("--no-probabilities", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    checkpoint_path = Path(args.checkpoint).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for PointNAT fixed testing")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = PointNATSemanticSeg().to(device)
    model.load_state_dict(checkpoint["model"])
    paths = resolve_paths(
        args.data_root, args.split_root, "test_unique.txt", limit=args.limit
    )

    if args.out_dir:
        output_dir = Path(args.out_dir).resolve()
    else:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output_dir = (
            ROOT
            / "test_results"
            / "fixed_163"
            / f"{checkpoint_path.parent.parent.name}-{checkpoint_path.stem}-{timestamp}"
        )

    print(f"[OPTSND] Fixed complete Test-{len(paths)}")
    print(f"[OPTSND] Checkpoint: {checkpoint_path}")
    print(f"[OPTSND] Model parameters: {parameter_count(model):,}")
    metrics = evaluate_paths(
        model,
        paths,
        device,
        f"OPTSND fixed Test-{len(paths)} complete clouds",
        voxel_size=VOXEL_SIZE,
        point_count=VOXEL_MAX,
        overlap=0.5,
        output_dir=output_dir,
        save_ply=not args.no_ply,
        save_probabilities=not args.no_probabilities,
    )
    metadata = {
        "model": "Official PointNAT semantic architecture adapted to OPT-SND",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "fixed_split": str(Path(args.split_root) / "test_unique.txt"),
        "fixed_split_sha256": file_sha256(Path(args.split_root) / "test_unique.txt"),
        "test_clouds": len(paths),
        "complete_original_points": True,
        "voxel_size": VOXEL_SIZE,
        "point_count_per_tile": VOXEL_MAX,
        "tile_overlap": 0.5,
        "input": "aligned XYZ coordinates + [nx,ny,nz,local_z]",
        "class_weight_during_training": checkpoint.get("class_weight"),
    }
    save_evaluation_outputs(output_dir, metrics, metadata)
    print(
        f"[OPTSND] Test OA {metrics['oa']:.2f} mAcc {metrics['macc']:.2f} "
        f"mIoU {metrics['miou']:.2f} defect_mIoU {metrics['defect_miou']:.2f} "
        f"PitStain_mIoU {metrics['pit_stain_miou']:.2f}"
    )
    print(
        f"[OPTSND] Test mAP {metrics['map']:.2f} "
        f"defect_mAP {metrics['defect_map']:.2f} "
        f"PitStain_mAP {metrics['pit_stain_map']:.2f}"
    )
    print(f"[OPTSND] IoU per class: {np.round(metrics['iou_per_class'], 2)}")
    print(f"[OPTSND] AP per class: {np.round(metrics['ap_per_class'], 2)}")
    print(f"[OPTSND] Precision per class: {np.round(metrics['precision_per_class'], 2)}")
    print(f"[OPTSND] Recall per class: {np.round(metrics['recall_per_class'], 2)}")
    print(f"[OPTSND] F1 per class: {np.round(metrics['f1_per_class'], 2)}")
    print(f"[OPTSND] Results: {output_dir}")


if __name__ == "__main__":
    main()
