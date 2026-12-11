from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dgcnn_rsrd.constants import (  # noqa: E402
    BLOCK_SIZE_M,
    K_NEIGHBORS,
    POINTS_PER_BLOCK,
)
from dgcnn_rsrd.data import file_sha256, resolve_paths  # noqa: E402
from dgcnn_rsrd.evaluation import (  # noqa: E402
    evaluate_paths,
    save_evaluation_outputs,
)
from dgcnn_rsrd.model import DGCNNSemanticSeg, parameter_count  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--data-root",
        default=str(ROOT / "data" / "rsrd_official90_v1" / "cache"),
    )
    parser.add_argument("--split-root", default=str(ROOT / "data_splits"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--eval-batch-size", type=int, default=8)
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
        raise RuntimeError("CUDA is required for DGCNN fixed testing")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = DGCNNSemanticSeg().to(device)
    model.load_state_dict(checkpoint["model"])
    paths = resolve_paths(
        args.data_root, args.split_root, "test.txt", limit=args.limit
    )

    if args.out_dir:
        output_dir = Path(args.out_dir).resolve()
    else:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output_dir = (
            ROOT
            / "test_results"
            / "fixed_90"
            / f"{checkpoint_path.parent.parent.name}-{checkpoint_path.stem}-{timestamp}"
        )

    print(f"[RSRD] Fixed complete Test-{len(paths)}")
    print(f"[RSRD] Checkpoint: {checkpoint_path}")
    print(f"[RSRD] Model parameters: {parameter_count(model):,}")
    print(
        f"[RSRD] Input: {BLOCK_SIZE_M:g} m spatial blocks, "
        f"{POINTS_PER_BLOCK} points, dynamic kNN k={K_NEIGHBORS}"
    )
    metrics = evaluate_paths(
        model,
        paths,
        device,
        f"RSRD fixed Test-{len(paths)} complete raw clouds",
        eval_batch_size=args.eval_batch_size,
        output_dir=output_dir,
        save_ply=not args.no_ply,
        save_probabilities=not args.no_probabilities,
    )
    split_path = Path(args.split_root) / "test.txt"
    metadata = {
        "model": "Author-equivalent DGCNN semantic segmentation adapted to RSRD",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "fixed_split": str(split_path),
        "fixed_split_sha256": file_sha256(split_path),
        "test_clouds": len(paths),
        "complete_original_points": True,
        "voxelization": False,
        "block_size_m": BLOCK_SIZE_M,
        "points_per_block": POINTS_PER_BLOCK,
        "k": K_NEIGHBORS,
        "input": "local XYZ + cloud-normalized XYZ (6 channels)",
        "class_weight_during_training": checkpoint.get("class_weight"),
        "fixed_test_source_overlap_disclosure": {
            "train_source_frames": 43,
            "val_source_frames": 13,
            "duplicate_cloud_samples": 0,
        },
    }
    save_evaluation_outputs(output_dir, metrics, metadata)
    print(
        f"[RSRD] Test OA {metrics['oa']:.2f} mAcc {metrics['macc']:.2f} "
        f"mIoU {metrics['miou']:.2f} "
        f"background_IoU {metrics['background_iou']:.2f} "
        f"defect_IoU {metrics['defect_iou']:.2f}"
    )
    print(
        f"[RSRD] Test mAP {metrics['map']:.2f} "
        f"background_AP {metrics['background_ap']:.2f} "
        f"defect_AP {metrics['defect_ap']:.2f}"
    )
    print(f"[RSRD] IoU per class: {np.round(metrics['iou_per_class'], 2)}")
    print(f"[RSRD] AP per class: {np.round(metrics['ap_per_class'], 2)}")
    print(
        f"[RSRD] Precision per class: "
        f"{np.round(metrics['precision_per_class'], 2)}"
    )
    print(
        f"[RSRD] Recall per class: {np.round(metrics['recall_per_class'], 2)}"
    )
    print(f"[RSRD] F1 per class: {np.round(metrics['f1_per_class'], 2)}")
    print(f"[RSRD] Results: {output_dir}")


if __name__ == "__main__":
    main()
