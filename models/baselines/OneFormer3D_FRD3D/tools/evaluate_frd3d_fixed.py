from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from oneformer3d_frd3d import CLASS_NAMES, OneFormer3DSemantic  # noqa: E402
from oneformer3d_frd3d.evaluation import _predict_voxel_cloud  # noqa: E402
from oneformer3d_frd3d.metrics import MetricAccumulator, serializable  # noqa: E402


CLASS_COLORS = np.asarray(
    [
        [160, 160, 160],
        [230, 25, 75],
        [255, 165, 0],
        [0, 130, 255],
        [40, 200, 80],
    ],
    dtype=np.uint8,
)


def read_manifest(path: Path) -> list[Path]:
    return [
        Path(line.strip().replace("\\", "/"))
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip()
    ]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_prediction_ply(path: Path, raw: np.ndarray, prediction: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("intensity", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
            ("label", "u1"),
        ]
    )
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(raw)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float intensity\nproperty uchar red\nproperty uchar green\n"
        "property uchar blue\nproperty uchar label\nend_header\n"
    ).encode("ascii")
    with path.open("wb") as stream:
        stream.write(header)
        for start in range(0, len(raw), 1_000_000):
            stop = min(start + 1_000_000, len(raw))
            out = np.empty(stop - start, dtype=dtype)
            out["x"] = raw[start:stop, 0]
            out["y"] = raw[start:stop, 1]
            out["z"] = raw[start:stop, 2]
            out["intensity"] = raw[start:stop, 3]
            colors = CLASS_COLORS[prediction[start:stop]]
            out["red"] = colors[:, 0]
            out["green"] = colors[:, 1]
            out["blue"] = colors[:, 2]
            out["label"] = prediction[start:stop]
            out.tofile(stream)


def write_comparison_png(path: Path, raw: np.ndarray, prediction: np.ndarray) -> None:
    """Write luminance | GT | prediction | error panels at the native 5 um grid."""

    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = 3000, 2400
    rows = np.rint(np.asarray(raw[:, 1]) / 0.005).astype(np.int32)
    cols = np.rint(np.asarray(raw[:, 0]) / 0.005).astype(np.int32)
    valid = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    rows = rows[valid]
    cols = cols[valid]
    raw_luminance = np.zeros((height, width), dtype=np.float32)
    raw_luminance[rows, cols] = np.asarray(raw[valid, 3], dtype=np.float32)
    positive = raw_luminance[raw_luminance > 0]
    top = max(float(np.percentile(positive, 99)) if positive.size else 1.0, 1.0)
    gray = np.clip(raw_luminance / top * 255.0, 0, 255).astype(np.uint8)
    intensity_rgb = np.repeat(gray[:, :, None], 3, axis=2)
    gt_rgb = np.zeros((height, width, 3), dtype=np.uint8)
    pred_rgb = np.zeros((height, width, 3), dtype=np.uint8)
    target = np.asarray(np.rint(raw[valid, 4]), dtype=np.uint8)
    current_prediction = prediction[valid]
    gt_rgb[rows, cols] = CLASS_COLORS[target]
    pred_rgb[rows, cols] = CLASS_COLORS[current_prediction]
    error_rgb = intensity_rgb.copy()
    wrong = target != current_prediction
    error_rgb[rows[wrong], cols[wrong]] = np.asarray([255, 0, 255], dtype=np.uint8)
    Image.fromarray(np.concatenate([intensity_rgb, gt_rgb, pred_rgb, error_rgb], axis=1)).save(path)


def write_metrics(
    output: Path,
    metrics: dict,
    rows: list[dict],
    metadata: dict,
) -> None:
    output.mkdir(parents=True, exist_ok=True)
    summary_keys = [
        "oa",
        "macc",
        "miou",
        "defect_miou",
        "map",
        "defect_map",
        "macro_f1",
        "defect_precision",
        "defect_recall",
        "defect_f1",
    ]
    summary = {
        "protocol": "FRD3D_fixed152_v1",
        **metadata,
        **{key: metrics[key] for key in summary_keys},
    }
    (output / "test_summary.json").write_text(
        json.dumps(serializable(summary), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    with (output / "test_summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)

    per_class = []
    for class_id, class_name in enumerate(CLASS_NAMES):
        per_class.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "iou": metrics["iou_per_class"][class_id],
                "precision": metrics["precision_per_class"][class_id],
                "recall": metrics["recall_per_class"][class_id],
                "f1": metrics["f1_per_class"][class_id],
                "ap": metrics["ap_per_class"][class_id],
                "gt_ratio": metrics["gt_ratio_per_class"][class_id],
                "pred_ratio": metrics["pred_ratio_per_class"][class_id],
            }
        )
    with (output / "per_class_metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(per_class[0]))
        writer.writeheader()
        writer.writerows(per_class)
    with (output / "per_sample_metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savetxt(
        output / "confusion_matrix.csv",
        np.asarray(metrics["confusion_matrix"], dtype=np.int64),
        fmt="%d",
        delimiter=",",
    )
    (output / "evaluation_manifest.json").write_text(
        json.dumps(serializable(metadata), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def print_metrics(prefix: str, metrics: dict) -> None:
    print(
        f"{prefix} OA {metrics['oa']:.2f} mAcc {metrics['macc']:.2f} "
        f"mIoU {metrics['miou']:.2f} defect_mIoU {metrics['defect_miou']:.2f} "
        f"mAP {metrics['map']:.2f} defect_mAP {metrics['defect_map']:.2f} "
        f"macro_F1 {metrics['macro_f1']:.2f}"
    )
    print(
        f"{prefix} union defect P/R/F1: {metrics['defect_precision']:.2f}/"
        f"{metrics['defect_recall']:.2f}/{metrics['defect_f1']:.2f}"
    )
    with np.printoptions(precision=2, suppress=True):
        print(f"{prefix} IoU per class: {np.asarray(metrics['iou_per_class'])}")
        print(f"{prefix} Precision per class: {np.asarray(metrics['precision_per_class'])}")
        print(f"{prefix} Recall per class: {np.asarray(metrics['recall_per_class'])}")
        print(f"{prefix} F1 per class: {np.asarray(metrics['f1_per_class'])}")
        print(f"{prefix} AP per class: {np.asarray(metrics['ap_per_class'])}")
        print(f"{prefix} GT ratio per class: {np.asarray(metrics['gt_ratio_per_class'])}")
        print(f"{prefix} Pred ratio per class: {np.asarray(metrics['pred_ratio_per_class'])}")


def main() -> None:
    parser = argparse.ArgumentParser(description="OneFormer3D fixed FRD3D Test-152")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--coverage", type=int, default=1, choices=[1])
    parser.add_argument("--eval-batch", type=int, default=8)
    parser.add_argument("--no-visuals", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Development only")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = payload["config"]
    manifest = PROJECT_ROOT / config["test_manifest"]
    relative_paths = read_manifest(manifest)
    if len(relative_paths) != 152:
        raise RuntimeError(f"Fixed Test must contain 152 clouds, got {len(relative_paths)}")
    if args.limit > 0:
        relative_paths = relative_paths[: args.limit]

    raw_root = Path(config["pointcloud_root"])
    cache_base = Path(r"__BASELINES_ROOT__/AGConv_FRD3D/data_cache/voxel001_v1")
    cache_root = cache_base / "test"
    inverse_root = cache_base / "test_inverse"
    marker = cache_root / "cache_complete.json"
    if not marker.is_file():
        raise FileNotFoundError(
            f"Fixed Test cache is absent: {marker}. Run run_fixed_test.ps1 so it is built first."
        )

    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    model = OneFormer3DSemantic(
        num_classes=int(config["num_classes"]),
        voxel_size=float(config["voxel_size_mm"]),
        input_channels=4,
        num_channels=int(config["num_channels"]),
        min_spatial_shape=int(config["min_spatial_shape"]),
    ).to(device)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()

    run_name = checkpoint_path.parent.parent.name
    output = (
        PROJECT_ROOT
        / "test_results"
        / "fixed_152"
        / f"{run_name}__{checkpoint_path.stem}__{datetime.now():%Y%m%d-%H%M%S}"
    )
    output.mkdir(parents=True, exist_ok=False)
    accumulator = MetricAccumulator(CLASS_NAMES)
    per_sample_rows: list[dict] = []
    print(f"[FRD3D] Fixed Test-152 checkpoint: {checkpoint_path}")
    print(
        f"[FRD3D] Complete raw clouds: {len(relative_paths)} | voxel=0.01 mm | "
        f"coverage={args.coverage} | eval_batch={args.eval_batch}"
    )

    progress = tqdm(relative_paths, desc="OneFormer3D FRD3D fixed Test-152", unit="cloud", dynamic_ncols=True)
    for relative in progress:
        cached_path = cache_root / relative
        inverse_path = inverse_root / relative
        raw_path = raw_root / relative
        if not cached_path.is_file() or not inverse_path.is_file() or not raw_path.is_file():
            raise FileNotFoundError(f"Missing Test data/cache for {relative}")
        cached = np.load(cached_path, allow_pickle=False, mmap_mode="r")
        inverse = np.load(inverse_path, allow_pickle=False, mmap_mode="r")
        raw = np.load(raw_path, allow_pickle=False, mmap_mode="r")
        voxel_probability, _ = _predict_voxel_cloud(
            model,
            cached,
            device,
            chunk_points=int(config["points_per_loop"]),
            physical_batch=int(args.eval_batch),
        )
        sample_accumulator = MetricAccumulator(CLASS_NAMES)
        prediction = None if args.no_visuals else np.empty(len(raw), dtype=np.uint8)
        for start in range(0, len(raw), 1_000_000):
            stop = min(start + 1_000_000, len(raw))
            target = np.asarray(np.rint(raw[start:stop, 4]), dtype=np.int64)
            probability = voxel_probability[np.asarray(inverse[start:stop], dtype=np.int64)]
            accumulator.update(target, probability)
            sample_accumulator.update(target, probability)
            if prediction is not None:
                prediction[start:stop] = probability.argmax(1).astype(np.uint8)
        sample_metrics = sample_accumulator.compute()
        per_sample_rows.append(
            {
                "sample_id": raw_path.stem,
                "relative_path": relative.as_posix(),
                "raw_points": int(len(raw)),
                "voxels": int(len(cached)),
                "oa": sample_metrics["oa"],
                "macc": sample_metrics["macc"],
                "miou": sample_metrics["miou"],
                "defect_miou": sample_metrics["defect_miou"],
                "map": sample_metrics["map"],
                "defect_map": sample_metrics["defect_map"],
            }
        )
        if prediction is not None:
            write_prediction_ply(output / "pred_ply" / f"{raw_path.stem}__pred.ply", raw, prediction)
            write_comparison_png(output / "compare_png" / f"{raw_path.stem}__compare.png", raw, prediction)
        del cached, inverse, raw, voxel_probability, prediction, sample_accumulator
        gc.collect()
        torch.cuda.empty_cache()

    metrics = accumulator.compute()
    metadata = {
        "dataset": "FRD3D",
        "fixed_split": "FRD3D_fixed_v1/test.txt",
        "samples": len(relative_paths),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "checkpoint_epoch": int(payload.get("epoch", -1)),
        "voxel_size_mm": float(config["voxel_size_mm"]),
        "chunk_points": int(config["points_per_loop"]),
        "eval_batch": int(args.eval_batch),
        "coverage": int(args.coverage),
        "visuals_saved": not args.no_visuals,
        "class_names": list(CLASS_NAMES),
    }
    write_metrics(output, metrics, per_sample_rows, metadata)
    print_metrics("[FRD3D] Test", metrics)
    print(f"[FRD3D] Results: {output}")


if __name__ == "__main__":
    main()
