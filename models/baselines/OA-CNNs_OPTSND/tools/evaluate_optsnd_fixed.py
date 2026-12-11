from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

os.environ.setdefault("CUMM_CUDA_ARCH_LIST", "12.0")
os.environ.setdefault("CUMM_DISABLE_JIT", "1")
os.environ.setdefault("SPCONV_DISABLE_JIT", "1")

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from optsnd_oacnns.constants import CLASSES, EXPECTED_SPLIT_HASHES
from optsnd_oacnns.data import file_sha256
from optsnd_oacnns.evaluation import (
    evaluate_paths,
    rows_from_manifest,
    save_evaluation_outputs,
)
from optsnd_oacnns.model import OACNNs


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--config", default=str(ROOT / "configs" / "optsnd_oacnns_v1m1.yaml")
    )
    parser.add_argument(
        "--manifest",
        default=str(
            ROOT / "data_splits" / "optsnd_fixed_v1" / "test_manifest.csv"
        ),
    )
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--sample-id", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--official-tta", action="store_true")
    parser.add_argument("--no-ply", action="store_true")
    parser.add_argument("--no-probabilities", action="store_true")
    parser.add_argument("--skip-file-hash-check", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    config_path = Path(args.config).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    data_root = Path(cfg["data_root"])
    split_root = Path(cfg["split_root"])
    test_split = split_root / "test_fixed_163.txt"
    expected = EXPECTED_SPLIT_HASHES["test_fixed_163.txt"]
    actual = file_sha256(test_split)
    if actual != expected:
        raise RuntimeError(f"Fixed test split SHA256 mismatch: {actual}")

    checkpoint_path = Path(args.checkpoint).resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    checkpoint_protocol = checkpoint.get("config", {}).get("training_protocol")
    if checkpoint_protocol != cfg["training_protocol"]:
        raise RuntimeError(
            "Checkpoint training protocol does not match the current official "
            f"OPT-SND protocol: {checkpoint_protocol!r} != "
            f"{cfg['training_protocol']!r}"
        )
    model = OACNNs(
        in_channels=int(cfg["in_channels"]),
        num_classes=int(cfg["num_classes"]),
        **cfg["model"],
    )
    state = checkpoint.get("model", checkpoint)
    model.load_state_dict(
        {key.removeprefix("module."): value for key, value in state.items()},
        strict=True,
    )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    model.to(device).eval()

    manifest_path = Path(args.manifest).resolve()
    rows = rows_from_manifest(
        manifest_path, sample_id=args.sample_id, limit=args.limit
    )
    out_dir = (
        Path(args.out_dir).resolve()
        if args.out_dir
        else ROOT
        / "test_results"
        / "fixed_163"
        / ("official_tta" if args.official_tta else "single_vote")
        / f"{checkpoint_path.parent.parent.name}-{checkpoint_path.stem}"
    )
    metrics = evaluate_paths(
        model=model,
        data_root=data_root,
        rows=rows,
        voxel_size=float(cfg["voxel_size"]),
        device=device,
        description="OPT-SND fixed test (full point clouds)",
        out_dir=out_dir,
        max_votes=0,
        verify_hashes=not args.skip_file_hash_check,
        save_ply=not args.no_ply,
        save_probabilities=not args.no_probabilities,
        amp_dtype=str(cfg["test"].get("amp_dtype", "float32")),
        official_tta=args.official_tta,
    )
    metadata = {
        "created_at": datetime.now().astimezone().isoformat(),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "use_class_weight": bool(checkpoint.get("use_class_weight", False)),
        "model_name": "OACNNs-v1m1-XYZNormal-Official500",
        "manifest": str(manifest_path),
        "manifest_sha256": file_sha256(manifest_path),
        "fixed_test_split": str(test_split),
        "fixed_test_split_sha256": actual,
        "samples": len(rows),
        "voxel_size": float(cfg["voxel_size"]),
        "full_resolution": True,
        "max_votes": 0,
        "official_tta": bool(args.official_tta),
        "evaluation_precision": str(cfg["test"].get("amp_dtype", "float32")),
        "input": {
            "grid_coord": "XYZ voxel coordinates",
            "feat": "centered x, y, z, nx, ny, nz",
            "in_channels": 6,
        },
        "classes": list(CLASSES),
    }
    save_evaluation_outputs(out_dir, metrics, metadata)
    shutil.copy2(manifest_path, out_dir / "evaluation_manifest.csv")
    summary = {
        **metadata,
        "overall_metrics": json.loads(
            (out_dir / "overall_metrics.json").read_text(encoding="utf-8")
        ),
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    print(f"[OPTSND] Checkpoint epoch: {metadata['checkpoint_epoch']}")
    print(
        f"[OPTSND] OA/mACC/mIoU/defect-mIoU/PitStain-mIoU: "
        f"{metrics['oa']:.2f} {metrics['macc']:.2f} {metrics['miou']:.2f} "
        f"{metrics['defect_miou']:.2f} {metrics['pit_stain_miou']:.2f}"
    )
    print("[OPTSND] IoU per class:", np.array2string(metrics["ious"], precision=2))
    print(
        f"[OPTSND] mAP/defect-mAP/PitStain-mAP: "
        f"{metrics['map']:.2f} {metrics['defect_map']:.2f} "
        f"{metrics['pit_stain_map']:.2f}"
    )
    print("[OPTSND] AP per class:", np.array2string(metrics["aps"], precision=2))
    print(f"[OPTSND] Saved: {out_dir}")


if __name__ == "__main__":
    main()
