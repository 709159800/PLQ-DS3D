from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from frd3d_3dgcn.constants import CLASSES
from frd3d_3dgcn.data import read_split, verify_protocol
from frd3d_3dgcn.evaluation import evaluate_paths, split_paths
from frd3d_3dgcn.model import GCN3DSemSeg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default=str(ROOT / "configs" / "frd3d_3dgcn.yaml"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--no-ply", action="store_true")
    parser.add_argument("--no-probabilities", action="store_true")
    parser.add_argument("--no-previews", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    split_root = Path(cfg["split_root"]); verify_protocol(split_root)
    paths, ids = split_paths(Path(cfg["data_root"]), split_root, cfg["test"]["split_file"], read_split)
    if len(paths) != 152:
        raise RuntimeError(f"Fixed Test must contain 152 clouds, got {len(paths)}")
    torch.cuda.set_device(args.gpu); device = torch.device(f"cuda:{args.gpu}")
    model = GCN3DSemSeg(num_classes=cfg["num_classes"], **cfg["model"]).to(device)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict({key.removeprefix("module."): value for key, value in payload["model"].items()}, strict=True)
    run_name = Path(args.checkpoint).parent.parent.name
    output = (
        Path(args.out_dir).resolve()
        if args.out_dir
        else ROOT / "test_results" / "fixed_152" / f"{run_name}-{Path(args.checkpoint).stem}-{datetime.now():%Y%m%d-%H%M%S}"
    )
    output.mkdir(parents=True, exist_ok=True)
    result = evaluate_paths(
        model, paths, ids, cfg["voxel_size"], cfg["point_count"], cfg["core_points"], args.batch_size, device,
        output_dir=output,
        save_ply=not args.no_ply,
        save_probabilities=not args.no_probabilities,
        save_previews=not args.no_previews,
    )
    summary = {key: float(result[key]) for key in ("oa", "macc", "miou", "defect_miou", "macro_f1", "map", "defect_map")}
    summary.update(protocol="FRD3D_fixed152_v1", checkpoint=str(Path(args.checkpoint).resolve()), classes=list(CLASSES), iou=result["iou"].tolist(), precision=result["precision"].tolist(), recall=result["recall"].tolist(), f1=result["f1"].tolist(), ap=result["aps"].tolist())
    (output / "test_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        fields = ["oa", "macc", "miou", "defect_miou", "macro_f1", "map", "defect_map"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerow({field: summary[field] for field in fields})
    np.savetxt(output / "confusion_matrix.csv", result["hist"], fmt="%d", delimiter=",", header=",".join(CLASSES), comments="")
    with (output / "per_class_metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream); writer.writerow(["class", "iou", "precision", "recall", "f1", "ap"])
        for index, name in enumerate(CLASSES): writer.writerow([name, result["iou"][index], result["precision"][index], result["recall"][index], result["f1"][index], result["aps"][index]])
    with (output / "per_sample_metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result["sample_rows"][0])); writer.writeheader(); writer.writerows(result["sample_rows"])
    norm = result["hist"].astype(float) / np.maximum(result["hist"].sum(1, keepdims=True), 1)
    np.savetxt(output / "confusion_matrix_normalized.csv", norm * 100.0, fmt="%.6f", delimiter=",")
    positions = np.arange(len(CLASSES))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].bar(positions, result["iou"], color="#4c78a8")
    axes[0].set_title(f"IoU per class (mIoU={summary['miou']:.2f}%)")
    axes[1].bar(positions, result["aps"], color="#f58518")
    axes[1].set_title(f"AP per class (mAP={summary['map']:.2f}%)")
    for axis in axes:
        axis.set_xticks(positions, CLASSES, rotation=25, ha="right")
        axis.set_ylim(0, 100)
        axis.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(output / "iou_ap_per_class.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 6)); image = ax.imshow(result["hist"], cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30); ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Ground truth"); ax.set_title("3D-GCN FRD3D Fixed Test-152")
    fig.colorbar(image, ax=ax); fig.tight_layout(); fig.savefig(output / "confusion_matrix.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 6)); image = ax.imshow(norm * 100.0, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30); ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Ground truth"); ax.set_title("3D-GCN FRD3D normalized confusion matrix (%)")
    for row in range(len(CLASSES)):
        for column in range(len(CLASSES)):
            ax.text(column, row, f"{norm[row, column] * 100:.1f}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax); fig.tight_layout(); fig.savefig(output / "confusion_matrix_normalized.png", dpi=180); plt.close(fig)
    print(f"[FRD3D] Test OA {summary['oa']:.2f} mAcc {summary['macc']:.2f} mIoU {summary['miou']:.2f} defect_mIoU {summary['defect_miou']:.2f} mAP {summary['map']:.2f} defect_mAP {summary['defect_map']:.2f}")
    print(f"[FRD3D] Results: {output}")


if __name__ == "__main__":
    main()
