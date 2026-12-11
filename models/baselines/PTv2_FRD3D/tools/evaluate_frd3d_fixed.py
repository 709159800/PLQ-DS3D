from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ptv2_frd3d.constants import CLASS_NAMES, COLORS, NUM_CLASSES  # noqa: E402
from ptv2_frd3d.data import collate_clouds, prepare_eval_fragment, read_manifest  # noqa: E402
from ptv2_frd3d.metrics import MetricAccumulator  # noqa: E402
from ptv2_frd3d.model import build_ptv2m2, parameter_count  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_result_ply(
    path: Path,
    xyz: np.ndarray,
    rgb: np.ndarray,
    target: np.ndarray,
    prediction: np.ndarray,
    confidence: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype(
        [
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("red", "u1"), ("green", "u1"), ("blue", "u1"),
            ("gt_label", "u1"), ("pred_label", "u1"),
            ("correct", "u1"), ("confidence", "<f4"),
        ]
    )
    vertex = np.empty(len(xyz), dtype=dtype)
    vertex["x"], vertex["y"], vertex["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    vertex["red"], vertex["green"], vertex["blue"] = np.asarray(rgb, dtype=np.uint8).T
    vertex["gt_label"] = np.asarray(target, dtype=np.uint8)
    vertex["pred_label"] = np.asarray(prediction, dtype=np.uint8)
    vertex["correct"] = (target == prediction).astype(np.uint8)
    vertex["confidence"] = np.asarray(confidence, dtype=np.float32)
    header = "\n".join(
        [
            "ply", "format binary_little_endian 1.0", f"element vertex {len(xyz)}",
            "property float x", "property float y", "property float z",
            "property uchar red", "property uchar green", "property uchar blue",
            "property uchar gt_label", "property uchar pred_label",
            "property uchar correct", "property float confidence", "end_header", "",
        ]
    )
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        vertex.tofile(stream)


def save_projection_png(path: Path, xyz: np.ndarray, target: np.ndarray, prediction: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    selected = np.linspace(0, len(xyz) - 1, 50_000, dtype=np.int64) if len(xyz) > 50_000 else np.arange(len(xyz))
    coord, truth, pred = xyz[selected], target[selected], prediction[selected]
    error_rgb = np.where(
        (truth != pred)[:, None], np.asarray([230, 40, 40], dtype=np.uint8),
        np.asarray([55, 180, 75], dtype=np.uint8),
    )
    panels = (("Ground truth", COLORS[truth]), ("Prediction", COLORS[pred]), ("Correct / Error", error_rgb))
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for axis, (title, rgb) in zip(axes, panels):
        axis.scatter(coord[:, 0], coord[:, 1], c=rgb.astype(np.float32) / 255.0, s=0.35, linewidths=0, rasterized=True)
        axis.set_title(title)
        axis.set_aspect("equal", adjustable="box")
        axis.set_axis_off()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def predict_voxel_cloud(model, cached: np.ndarray, device: torch.device, chunk_points: int, physical_batch: int, use_amp: bool) -> np.ndarray:
    probabilities = np.empty((len(cached), NUM_CLASSES), dtype=np.float32)
    starts = list(range(0, len(cached), int(chunk_points)))
    for group_start in range(0, len(starts), int(physical_batch)):
        samples, ranges = [], []
        for start in starts[group_start:group_start + int(physical_batch)]:
            stop = min(start + int(chunk_points), len(cached))
            samples.append(prepare_eval_fragment(cached[start:stop]))
            ranges.append((start, stop))
        batch = collate_clouds(samples)
        data = {
            "coord": batch["coord"].to(device, non_blocking=True),
            "feat": batch["feat"].to(device, non_blocking=True),
            "offset": batch["offset"].to(device, non_blocking=True),
        }
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(data)
        batch_probability = torch.softmax(logits.float(), dim=1).cpu().numpy()
        cursor = 0
        for start, stop in ranges:
            length = stop - start
            probabilities[start:stop] = batch_probability[cursor:cursor + length]
            cursor += length
        del data, logits, batch_probability, batch
    return probabilities


def serializable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {key: serializable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [serializable(item) for item in value]
    return value


def save_outputs(output_dir: Path, metrics: dict, metadata: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(metadata)
    payload["metrics"] = serializable({key: value for key, value in metrics.items() if key != "per_cloud"})
    (output_dir / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_fields = ("oa", "macc", "miou", "defect_miou", "map", "defect_map", "union_defect_precision", "union_defect_recall", "union_defect_f1", "elapsed_seconds")
    with (output_dir / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerow({field: metrics.get(field) for field in summary_fields})
    with (output_dir / "per_class_metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["class_id", "class_name", "iou", "ap", "precision", "recall", "f1", "gt_ratio", "pred_ratio"])
        for index, name in enumerate(CLASS_NAMES):
            writer.writerow([index, name, metrics["iou_per_class"][index], metrics["ap_per_class"][index], metrics["precision_per_class"][index], metrics["recall_per_class"][index], metrics["f1_per_class"][index], metrics["gt_ratio_per_class"][index], metrics["pred_ratio_per_class"][index]])
    with (output_dir / "per_cloud_metrics.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        rows = metrics.get("per_cloud", [])
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)
    np.savetxt(output_dir / "confusion_matrix.csv", np.asarray(metrics["confusion_matrix"], dtype=np.int64), fmt="%d", delimiter=",")
    matrix = np.asarray(metrics["confusion_matrix"], dtype=np.float64)
    normalized = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1.0) * 100.0
    np.savetxt(output_dir / "confusion_matrix_normalized.csv", normalized, fmt="%.6f", delimiter=",")
    positions = np.arange(NUM_CLASSES)
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    axes[0].bar(positions, metrics["iou_per_class"], color="#4c78a8")
    axes[0].set_title(f"IoU per class (mIoU={metrics['miou']:.2f}%)")
    axes[1].bar(positions, metrics["ap_per_class"], color="#f58518")
    axes[1].set_title(f"AP per class (mAP={metrics['map']:.2f}%)")
    for axis in axes:
        axis.set_xticks(positions, CLASS_NAMES, rotation=25, ha="right")
        axis.set_ylim(0, 100)
        axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "iou_ap_per_class.png", dpi=180)
    plt.close(figure)
    for is_normalized, values in ((False, matrix), (True, normalized)):
        figure, axis = plt.subplots(figsize=(8, 6.5))
        image = axis.imshow(values, cmap="Blues", vmin=0 if is_normalized else None, vmax=100 if is_normalized else None)
        axis.set_xticks(positions, CLASS_NAMES, rotation=30, ha="right")
        axis.set_yticks(positions, CLASS_NAMES)
        axis.set_xlabel("Prediction")
        axis.set_ylabel("Ground truth")
        axis.set_title("Row-normalized confusion matrix (%)" if is_normalized else "Confusion matrix")
        if is_normalized:
            for row in range(NUM_CLASSES):
                for column in range(NUM_CLASSES):
                    axis.text(column, row, f"{values[row, column]:.1f}", ha="center", va="center", fontsize=8)
        figure.colorbar(image, ax=axis)
        figure.tight_layout()
        figure.savefig(output_dir / ("confusion_matrix_normalized.png" if is_normalized else "confusion_matrix.png"), dpi=180)
        plt.close(figure)


def parse_args():
    parser = argparse.ArgumentParser(description="Fixed FRD3D Test-152 for PTv2")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", default=str(ROOT / "configs" / "frd3d_ptv2m2.json"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--fragment-point-max", type=int, default=100_000)
    parser.add_argument("--physical-batch", type=int, default=3)
    parser.add_argument("--no-ply", action="store_true")
    parser.add_argument("--no-probabilities", action="store_true")
    parser.add_argument("--no-previews", action="store_true")
    parser.add_argument("--disable-amp", action="store_true")
    return parser.parse_args()


@torch.inference_mode()
def main() -> int:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for PTv2 fixed testing")
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = build_ptv2m2(num_classes=NUM_CLASSES, in_channels=4).to(device)
    model.load_state_dict(checkpoint["model"])
    relative_files = read_manifest(ROOT / cfg["test_manifest"])
    if args.limit > 0:
        relative_files = relative_files[:args.limit]
    cache_root = Path(cfg["val_cache_root"]).resolve().parent / "test"
    inverse_root = Path(cfg["val_inverse_root"]).resolve().parent / "test_inverse"
    raw_root = Path(cfg["pointcloud_root"]).resolve()
    if args.out_dir:
        output_dir = Path(args.out_dir).resolve()
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output_dir = ROOT / "test_results" / "fixed_152" / f"{checkpoint_path.parent.parent.name}-{checkpoint_path.stem}-{stamp}"
    accumulator = MetricAccumulator(CLASS_NAMES)
    per_cloud = []
    started = time.perf_counter()
    print(f"[FRD3D] Fixed complete Test-{len(relative_files)}")
    print(f"[FRD3D] Checkpoint: {checkpoint_path}")
    print(f"[FRD3D] Model parameters: {parameter_count(model):,}")
    for relative in tqdm(relative_files, desc="FRD3D fixed Test-152", dynamic_ncols=True, unit="cloud"):
        raw_path, cached_path, inverse_path = raw_root / relative, cache_root / relative, inverse_root / relative
        if not raw_path.is_file() or not cached_path.is_file() or not inverse_path.is_file():
            raise FileNotFoundError(f"Missing test input: {raw_path} / {cached_path} / {inverse_path}")
        raw = np.load(raw_path, mmap_mode="r", allow_pickle=False)
        cached = np.load(cached_path, mmap_mode="r", allow_pickle=False)
        inverse = np.load(inverse_path, mmap_mode="r", allow_pickle=False)
        voxel_probability = predict_voxel_cloud(model, cached, device, args.fragment_point_max, args.physical_batch, not args.disable_amp)
        raw_probability = voxel_probability[np.asarray(inverse, dtype=np.int64)]
        truth = np.rint(np.asarray(raw[:, 4])).astype(np.int64, copy=False)
        accumulator.update(truth, raw_probability)
        cloud_acc = MetricAccumulator(CLASS_NAMES)
        cloud_acc.update(truth, raw_probability)
        cloud_metrics = cloud_acc.compute()
        prediction = raw_probability.argmax(axis=1).astype(np.uint8)
        per_cloud.append({"sample_id": relative.stem, "raw_points": len(truth), "voxel_points": len(cached), "oa": cloud_metrics["oa"], "macc": cloud_metrics["macc"], "miou": cloud_metrics["miou"], "defect_miou": cloud_metrics["defect_miou"], "map": cloud_metrics["map"], "defect_map": cloud_metrics["defect_map"], "union_defect_f1": cloud_metrics["union_defect_f1"]})
        confidence = raw_probability.max(axis=1)
        if not args.no_probabilities:
            probability_dir = output_dir / "probabilities"
            probability_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(probability_dir / f"{relative.stem}.npz", probabilities=raw_probability, prediction=prediction, ground_truth=truth)
        if not args.no_ply:
            error_rgb = np.where((prediction != truth)[:, None], np.asarray([230, 40, 40], dtype=np.uint8), np.asarray([55, 180, 75], dtype=np.uint8))
            for folder, rgb in (("gt_label_color", COLORS[truth]), ("pred_label_color", COLORS[prediction]), ("error_color", error_rgb)):
                write_result_ply(output_dir / folder / f"{relative.stem}.ply", np.asarray(raw[:, :3], dtype=np.float32), rgb, truth, prediction, confidence)
        if not args.no_previews:
            save_projection_png(output_dir / "preview_png" / f"{relative.stem}.png", np.asarray(raw[:, :3], dtype=np.float32), truth, prediction)
        del raw_probability, voxel_probability, raw, cached, inverse
        torch.cuda.empty_cache()
    metrics = accumulator.compute()
    metrics["elapsed_seconds"] = float(time.perf_counter() - started)
    metrics["per_cloud"] = per_cloud
    metadata = {"model": "Official PT-v2m2 adapted to FRD3D", "checkpoint": str(checkpoint_path), "checkpoint_sha256": sha256(checkpoint_path), "checkpoint_epoch": int(checkpoint.get("epoch", -1)), "fixed_test_protocol": "FRD3D_fixed_v1", "fixed_test_split": str(ROOT / cfg["test_manifest"]), "test_clouds": len(relative_files), "complete_original_points": True, "voxel_size_mm": float(cfg["voxel_size_mm"]), "inverse_mapped_to_raw_points": True, "input": "centered XYZ + normalized luminance", "class_weight_during_training": checkpoint.get("class_weight")}
    save_outputs(output_dir, metrics, metadata)
    print(f"[FRD3D] Test OA {metrics['oa']:.2f} mAcc {metrics['macc']:.2f} mIoU {metrics['miou']:.2f} defect_mIoU {metrics['defect_miou']:.2f} mAP {metrics['map']:.2f} defect_mAP {metrics['defect_map']:.2f} union_defect_F1 {metrics['union_defect_f1']:.2f}")
    print(f"[FRD3D] IoU per class: {np.round(metrics['iou_per_class'], 2)}")
    print(f"[FRD3D] AP per class: {np.round(metrics['ap_per_class'], 2)}")
    print(f"[FRD3D] Results: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
