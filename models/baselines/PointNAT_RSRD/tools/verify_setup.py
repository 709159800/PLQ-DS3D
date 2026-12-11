from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pointnat_rsrd.constants import CLASS_NAMES, TRAIN_LOOP, VOXEL_MAX, VOXEL_SIZE  # noqa: E402
from pointnat_rsrd.data import RSRDPointNATTrainDataset, resolve_paths  # noqa: E402
from pointnat_rsrd.model import PointNATSemanticSeg, parameter_count  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        default=str(ROOT / "data" / "rsrd_official90_v1" / "cache"),
    )
    parser.add_argument("--split-root", default=str(ROOT / "data_splits"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--forward", action="store_true")
    args = parser.parse_args()

    train = resolve_paths(args.data_root, args.split_root, "train.txt")
    val = resolve_paths(args.data_root, args.split_root, "val.txt")
    test = resolve_paths(args.data_root, args.split_root, "test.txt")
    dataset = RSRDPointNATTrainDataset(
        args.data_root,
        args.split_root,
        loop=TRAIN_LOOP,
        limit=1,
    )
    sample = dataset[0]
    if sample["pos"].shape != (VOXEL_MAX, 3):
        raise RuntimeError(f"Unexpected position shape: {sample['pos'].shape}")
    if sample["x"].shape != (1, VOXEL_MAX):
        raise RuntimeError(f"Unexpected feature shape: {sample['x'].shape}")
    if sample["y"].shape != (VOXEL_MAX,):
        raise RuntimeError(f"Unexpected target shape: {sample['y'].shape}")
    model = PointNATSemanticSeg()

    forward_shape = None
    if args.forward:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.cuda.set_device(args.gpu)
        device = torch.device(f"cuda:{args.gpu}")
        model = model.to(device).eval()
        with torch.inference_mode():
            logits = model(
                sample["pos"].unsqueeze(0).to(device),
                sample["x"].unsqueeze(0).to(device),
            )
        forward_shape = list(logits.shape)
        if forward_shape != [1, len(CLASS_NAMES), VOXEL_MAX]:
            raise RuntimeError(f"Unexpected model output: {forward_shape}")

    report = {
        "status": "ok",
        "platform": platform.platform(),
        "python": sys.version,
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(args.gpu) if torch.cuda.is_available() else None,
        "model_parameters": parameter_count(model),
        "classes": list(CLASS_NAMES),
        "split_counts": {"train": len(train), "val": len(val), "test": len(test)},
        "voxel_size": VOXEL_SIZE,
        "voxel_max": VOXEL_MAX,
        "loop": TRAIN_LOOP,
        "sample_shapes": {
            "pos": list(sample["pos"].shape),
            "x": list(sample["x"].shape),
            "y": list(sample["y"].shape),
        },
        "forward_shape": forward_shape,
    }
    output = ROOT / "verification_artifacts" / "setup_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"[OK] Verification report: {output}")


if __name__ == "__main__":
    main()
