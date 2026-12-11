from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import spconv.pytorch as spconv
from tqdm import tqdm

from .constants import CLASS_NAMES, COLORS, NUM_CLASSES, VOXEL_SIZE
from .data import prepare_eval_cloud
from .metrics import complete_metrics, confusion, confusion_metrics, serializable


def write_result_ply(
    path: Path,
    xyz: np.ndarray,
    normal: np.ndarray,
    rgb: np.ndarray,
    target: np.ndarray,
    prediction: np.ndarray,
    confidence: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("nx", "<f4"),
            ("ny", "<f4"),
            ("nz", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
            ("gt_label", "u1"),
            ("pred_label", "u1"),
            ("correct", "u1"),
            ("confidence", "<f4"),
        ]
    )
    vertex = np.empty(len(xyz), dtype=dtype)
    for column, name in enumerate(("x", "y", "z")):
        vertex[name] = xyz[:, column]
    for column, name in enumerate(("nx", "ny", "nz")):
        vertex[name] = normal[:, column]
    vertex["red"], vertex["green"], vertex["blue"] = np.asarray(
        rgb, dtype=np.uint8
    ).T
    vertex["gt_label"] = target
    vertex["pred_label"] = prediction
    vertex["correct"] = (target == prediction).astype(np.uint8)
    vertex["confidence"] = confidence.astype(np.float32, copy=False)
    header = "\n".join(
        [
            "ply",
            "format binary_little_endian 1.0",
            f"element vertex {len(xyz)}",
            "property float x",
            "property float y",
            "property float z",
            "property float nx",
            "property float ny",
            "property float nz",
            "property uchar red",
            "property uchar green",
            "property uchar blue",
            "property uchar gt_label",
            "property uchar pred_label",
            "property uchar correct",
            "property float confidence",
            "end_header",
            "",
        ]
    )
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        vertex.tofile(stream)


def save_projection_png(
    path: Path,
    xyz: np.ndarray,
    target: np.ndarray,
    prediction: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(xyz) > 50_000:
        selected = np.linspace(0, len(xyz) - 1, 50_000, dtype=np.int64)
    else:
        selected = np.arange(len(xyz))
    coord = xyz[selected]
    truth = target[selected]
    pred = prediction[selected]
    error_rgb = np.where(
        (truth != pred)[:, None],
        np.asarray([230, 40, 40], dtype=np.uint8),
        np.asarray([55, 180, 75], dtype=np.uint8),
    )
    panels = (
        ("Ground truth", COLORS[truth]),
        ("Prediction", COLORS[pred]),
        ("Correct / Error", error_rgb),
    )
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for axis, (title, rgb) in zip(axes, panels):
        axis.scatter(
            coord[:, 0],
            coord[:, 1],
            c=rgb.astype(np.float32) / 255.0,
            s=0.35,
            linewidths=0,
            rasterized=True,
        )
        axis.set_title(title)
        axis.set_aspect("equal", adjustable="box")
        axis.set_axis_off()
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


@torch.inference_mode()
def predict_complete_cloud(
    model,
    sample_path: Path,
    device: torch.device,
    voxel_size: float = VOXEL_SIZE,
    use_amp: bool = True,
    tta: bool = False,
) -> dict:
    model.eval()
    # The validated Windows SpConv build has no inference-profile entry for
    # Blackwell, while its training-profile convolution is numerically
    # identical for these bias-free SubMConv layers. Keep BatchNorm/DropPath in
    # eval mode and select only the compatible convolution kernel profile.
    for module in model.modules():
        if spconv.modules.is_spconv_module(module):
            module.train(True)
    transforms = (
        [(scale, flip) for scale in (0.90, 0.95, 1.00, 1.05, 1.10) for flip in (False, True)]
        if tta
        else [(1.0, False)]
    )
    probability_sum = None
    sample = None
    voxel_points = 0
    for scale, flip in transforms:
        view = prepare_eval_cloud(
            sample_path, voxel_size=voxel_size, scale=scale, flip=flip
        )
        data = {
            "coord": view["coord"].to(device, non_blocking=True),
            "grid_coord": view["grid_coord"].to(device, non_blocking=True),
            "feat": view["feat"].to(device, non_blocking=True),
            "offset": torch.as_tensor(
                [view["coord"].shape[0]], dtype=torch.int32, device=device
            ),
        }
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=bool(use_amp)
        ):
            logits = model(data)
        logits = logits.float()
        if not torch.isfinite(logits).all():
            raise FloatingPointError(
                f"Non-finite logits while evaluating {sample_path}"
            )
        voxel_probability = torch.softmax(logits, dim=1).cpu().numpy()
        raw_probability = voxel_probability[view["inverse"]]
        probability_sum = (
            raw_probability
            if probability_sum is None
            else probability_sum + raw_probability
        )
        voxel_points += int(len(view["coord"]))
        sample = view
        del data, logits, voxel_probability, raw_probability
    probabilities = probability_sum / float(len(transforms))
    prediction = probabilities.argmax(axis=1).astype(np.uint8)
    return {
        "xyz": sample["raw_xyz"],
        "normal": sample["raw_normal"],
        "target": sample["raw_label"],
        "prediction": prediction,
        "probabilities": probabilities.astype(np.float32, copy=False),
        "voxel_points": int(voxel_points / len(transforms)),
        "views": len(transforms),
    }


def evaluate_paths(
    model,
    paths: list[Path],
    device: torch.device,
    description: str,
    voxel_size: float = VOXEL_SIZE,
    output_dir: Path | None = None,
    save_ply: bool = False,
    save_probabilities: bool = False,
    save_previews: bool = False,
    use_amp: bool = True,
    tta: bool = False,
) -> dict:
    started = time.perf_counter()
    matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    probability_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    sample_rows: list[dict] = []

    for sample_path in tqdm(paths, desc=description, dynamic_ncols=True):
        result = predict_complete_cloud(
            model,
            sample_path,
            device,
            voxel_size=voxel_size,
            use_amp=use_amp,
            tta=tta,
        )
        target = result["target"]
        prediction = result["prediction"]
        probabilities = result["probabilities"]
        sample_matrix = confusion(prediction, target)
        sample_metric = confusion_metrics(sample_matrix)
        matrix += sample_matrix
        probability_parts.append(probabilities)
        target_parts.append(target)
        sample_rows.append(
            {
                "sample_id": sample_path.stem,
                "raw_points": len(target),
                "voxel_points": result["voxel_points"],
                "views": result["views"],
                "oa": sample_metric["oa"],
                "macc": sample_metric["macc"],
                "miou": sample_metric["miou"],
                "defect_miou": sample_metric["defect_miou"],
                "pit_stain_miou": sample_metric["pit_stain_miou"],
            }
        )
        if output_dir is not None:
            confidence = probabilities.max(axis=1)
            if save_probabilities:
                probability_dir = output_dir / "probabilities"
                probability_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    probability_dir / f"{sample_path.stem}.npz",
                    probabilities=probabilities,
                    prediction=prediction,
                    ground_truth=target,
                )
            if save_ply:
                error_rgb = np.where(
                    (prediction != target)[:, None],
                    np.asarray([230, 40, 40], dtype=np.uint8),
                    np.asarray([55, 180, 75], dtype=np.uint8),
                )
                outputs = (
                    ("gt_label_color", COLORS[target]),
                    ("pred_label_color", COLORS[prediction]),
                    ("error_color", error_rgb),
                )
                for folder, rgb in outputs:
                    write_result_ply(
                        output_dir / folder / f"{sample_path.stem}.ply",
                        result["xyz"],
                        result["normal"],
                        rgb,
                        target,
                        prediction,
                        confidence,
                    )
            if save_previews:
                save_projection_png(
                    output_dir / "preview_png" / f"{sample_path.stem}.png",
                    result["xyz"],
                    target,
                    prediction,
                )

    probabilities = np.concatenate(probability_parts, axis=0)
    targets = np.concatenate(target_parts, axis=0)
    metrics = complete_metrics(probabilities.argmax(axis=1), targets, probabilities)
    metrics["sample_rows"] = sample_rows
    metrics["evaluation_seconds"] = float(time.perf_counter() - started)
    return metrics


def save_evaluation_outputs(output_dir: Path, metrics: dict, metadata: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(metadata)
    payload["metrics"] = serializable(
        {key: value for key, value in metrics.items() if key != "sample_rows"}
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary_fields = (
        "oa",
        "macc",
        "miou",
        "defect_miou",
        "pit_stain_miou",
        "map",
        "defect_map",
        "pit_stain_map",
        "evaluation_seconds",
    )
    with (output_dir / "metrics.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerow({field: metrics[field] for field in summary_fields})

    with (output_dir / "per_class_metrics.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "class_id",
                "class_name",
                "iou",
                "accuracy",
                "ap",
                "precision",
                "recall",
                "f1",
                "gt_ratio",
                "pred_ratio",
            ]
        )
        for index, name in enumerate(CLASS_NAMES):
            writer.writerow(
                [
                    index,
                    name,
                    metrics["iou_per_class"][index],
                    metrics["accuracy_per_class"][index],
                    metrics["ap_per_class"][index],
                    metrics["precision_per_class"][index],
                    metrics["recall_per_class"][index],
                    metrics["f1_per_class"][index],
                    metrics["gt_ratio_per_class"][index],
                    metrics["pred_ratio_per_class"][index],
                ]
            )

    with (output_dir / "per_sample_metrics.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        fieldnames = list(metrics["sample_rows"][0]) if metrics["sample_rows"] else []
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        if fieldnames:
            writer.writeheader()
            writer.writerows(metrics["sample_rows"])

    np.savetxt(
        output_dir / "confusion_matrix.csv",
        metrics["confusion"],
        fmt="%d",
        delimiter=",",
    )
    np.savetxt(
        output_dir / "confusion_matrix_normalized.csv",
        metrics["confusion_normalized"],
        fmt="%.6f",
        delimiter=",",
    )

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

    for normalized in (False, True):
        values = (
            metrics["confusion_normalized"] if normalized else metrics["confusion"]
        )
        figure, axis = plt.subplots(figsize=(8, 6.5))
        image = axis.imshow(
            values,
            cmap="Blues",
            vmin=0 if normalized else None,
            vmax=100 if normalized else None,
        )
        axis.set_xticks(positions, CLASS_NAMES, rotation=30, ha="right")
        axis.set_yticks(positions, CLASS_NAMES)
        axis.set_xlabel("Prediction")
        axis.set_ylabel("Ground truth")
        axis.set_title(
            "Row-normalized confusion matrix (%)"
            if normalized
            else "Confusion matrix"
        )
        if normalized:
            for row in range(NUM_CLASSES):
                for column in range(NUM_CLASSES):
                    axis.text(
                        column,
                        row,
                        f"{values[row, column]:.1f}",
                        ha="center",
                        va="center",
                        fontsize=8,
                    )
        figure.colorbar(image, ax=axis)
        figure.tight_layout()
        name = (
            "confusion_matrix_normalized.png"
            if normalized
            else "confusion_matrix.png"
        )
        figure.savefig(output_dir / name, dpi=180)
        plt.close(figure)
