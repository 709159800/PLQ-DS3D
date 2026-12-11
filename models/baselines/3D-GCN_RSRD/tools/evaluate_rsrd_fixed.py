from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rsrd_3dgcn.data import file_sha256
from rsrd_3dgcn.evaluation import evaluate_rows, rows_from_split, save_evaluation_outputs
from rsrd_3dgcn.model import GCN3DSemSeg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "rsrd_3dgcn.yaml"))
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--sample-id", default="")
    parser.add_argument("--output", default="")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    checkpoint_path = Path(args.checkpoint).resolve()
    test_split = Path(cfg["split_root"]) / cfg["test"]["split_file"]
    actual_hash = file_sha256(test_split)
    if actual_hash != cfg["test"]["expected_split_sha256"]:
        raise RuntimeError("Fixed Test split SHA256 mismatch")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = GCN3DSemSeg(num_classes=2, **cfg["model"])
    model.load_state_dict(
        {key.removeprefix("module."): value for key, value in checkpoint["model"].items()},
        strict=True,
    )
    device = torch.device(f"cuda:{args.gpu}")
    model.to(device).eval()
    rows = rows_from_split(Path(cfg["split_root"]), cfg["test"]["split_file"], args.limit)
    if args.sample_id:
        rows = [row for row in rows if row["sample_id"] == args.sample_id]
        if not rows:
            raise RuntimeError(f"Sample not in fixed Test: {args.sample_id}")
    model_name = "3D-GCN-XYZ-Weighted" if checkpoint.get("use_class_weight", False) else "3D-GCN-XYZ"
    output = (
        Path(args.output).resolve()
        if args.output else
        ROOT / "test_results" / "rsrd_official90_v1" / model_name /
        f"{checkpoint_path.parent.parent.name}-{checkpoint_path.stem}"
    )
    metrics = evaluate_rows(
        model, Path(cfg["data_root"]), Path(cfg["source_pcd_root"]), rows,
        device, "RSRD fixed Test complete point clouds", output, True
    )
    metadata = {
        "created_at": datetime.now().astimezone().isoformat(),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "use_class_weight": bool(checkpoint.get("use_class_weight", False)),
        "fixed_test_split": str(test_split),
        "fixed_test_split_sha256": actual_hash,
        "samples": len(rows),
        "full_original_point_coverage": True,
        "single_forward_full_cloud": True,
        "rgb_used_as_model_input": False,
        "normals_used_as_model_input": False,
        "official_test_source_overlap_with_train": 43,
        "official_test_source_overlap_with_val": 13,
    }
    save_evaluation_outputs(output, metrics, metadata)
    with (output / "evaluation_manifest.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample_id", "relative_path"])
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({**metadata, "metrics": {k: v for k, v in metrics.items() if isinstance(v, (int, float))}}, indent=2))
    print(f"[RSRD] Results: {output}")


if __name__ == "__main__":
    main()
