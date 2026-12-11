from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dgcnn_frd3d.constants import CLASS_NAMES, RAW_DATA_ROOT  # noqa: E402
from dgcnn_frd3d.data import resolve_paths  # noqa: E402
from dgcnn_frd3d.evaluation import evaluate_paths, save_evaluation_outputs  # noqa: E402
from dgcnn_frd3d.model import DGCNNSemanticSeg, parameter_count  # noqa: E402
from dgcnn_frd3d.reporting import format_duration  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--raw-data-root", default=RAW_DATA_ROOT)
    parser.add_argument("--split-root", default=str(ROOT / "data_splits"))
    parser.add_argument("--test-cache-root", default=str(ROOT / "cache" / "test_voxel001_v1"))
    parser.add_argument("--output-root", default=str(ROOT / "test_results" / "fixed_152"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--test-limit", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    checkpoint_path = Path(args.checkpoint).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for DGCNN test")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = DGCNNSemanticSeg(input_channels=7).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    relative, paths = resolve_paths(
        args.raw_data_root, args.split_root, "test.txt", limit=args.test_limit
    )
    run_name = checkpoint_path.parent.parent.name
    output_dir = Path(args.output_root) / (
        f"{run_name}-{checkpoint_path.stem}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    )
    metrics = evaluate_paths(
        model,
        paths,
        relative,
        args.test_cache_root,
        device,
        "FRD3D fixed Test-152 complete raw clouds",
        eval_batch_size=args.eval_batch_size,
        output_dir=output_dir,
    )
    metadata = {
        "model": "DGCNN-FRD3D",
        "parameters": parameter_count(model),
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "fixed_test_files": len(paths),
        "classes": list(CLASS_NAMES),
        "protocol": "0.01 mm voxel inference -> deterministic complete 2 mm blocks -> inverse map to all raw points",
    }
    save_evaluation_outputs(output_dir, metrics, metadata)
    print(
        f"[FRD3D] Test OA {metrics['oa']:.2f} mAcc {metrics['macc']:.2f} "
        f"mIoU {metrics['miou']:.2f} defect_mIoU {metrics['defect_miou']:.2f} "
        f"mAP {metrics['map']:.2f} defect_mAP {metrics['defect_map']:.2f}"
    )
    print(f"[FRD3D] IoU per class: {np.round(metrics['iou_per_class'], 2)}")
    print(f"[FRD3D] AP per class: {np.round(metrics['ap_per_class'], 2)}")
    print(f"[FRD3D] Precision per class: {np.round(metrics['precision_per_class'], 2)}")
    print(f"[FRD3D] Recall per class: {np.round(metrics['recall_per_class'], 2)}")
    print(f"[FRD3D] F1 per class: {np.round(metrics['f1_per_class'], 2)}")
    print(f"[FRD3D] GT ratio per class: {np.round(metrics['gt_ratio_per_class'], 4)}")
    print(f"[FRD3D] Pred ratio per class: {np.round(metrics['pred_ratio_per_class'], 4)}")
    print(f"[FRD3D] Evaluation time: {format_duration(metrics['evaluation_seconds'])}")
    print(f"[FRD3D] Results: {output_dir}")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
