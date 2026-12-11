import csv
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from ply import write_ply
from s3dis_base import S3DISCustomBatch
from .dataset import CLASS_NAMES
from .metrics import metrics_from_arrays, serializable


def _set_eval_augmentation(config):
    values = {
        "augment_scale_anisotropic": config.augment_scale_anisotropic,
        "augment_scale_min": config.augment_scale_min,
        "augment_scale_max": config.augment_scale_max,
        "augment_symmetries": list(config.augment_symmetries),
        "augment_rotation": config.augment_rotation,
        "augment_noise": config.augment_noise,
    }
    config.augment_scale_anisotropic = False
    config.augment_scale_min = 1.0
    config.augment_scale_max = 1.0
    config.augment_symmetries = [False, False, False]
    config.augment_rotation = "none"
    config.augment_noise = 0.0
    return values


def _restore_augmentation(config, values):
    for key, value in values.items():
        setattr(config, key, value)


def evaluate_complete_clouds(model, dataset, config, device, coverage=1, max_batches=20000, progress_desc="Full clouds"):
    saved_aug = _set_eval_augmentation(config)
    previous_deterministic = getattr(dataset, "deterministic_centers", False)
    dataset.deterministic_centers = True
    model.eval()
    probabilities = [np.zeros((tree.data.shape[0], len(CLASS_NAMES)), dtype=np.float32) for tree in dataset.input_trees]
    counts = [np.zeros(tree.data.shape[0], dtype=np.uint16) for tree in dataset.input_trees]
    for potential in dataset.potentials:
        potential.zero_()
        potential += torch.linspace(0.0, 1e-6, potential.numel(), dtype=potential.dtype)
    for cloud_index, potential in enumerate(dataset.potentials):
        index = int(torch.argmin(potential))
        dataset.argmin_potentials[cloud_index] = index
        dataset.min_potentials[cloud_index] = potential[index]

    started = time.perf_counter()
    bar = tqdm(total=sum(len(c) for c in counts) * coverage, desc=progress_desc, unit="pt")
    previous_done = 0
    batches = 0
    with torch.inference_mode():
        while batches < max_batches:
            input_list = dataset.potential_item(batches)
            batch = S3DISCustomBatch([input_list])
            batch.to(device)
            logits = model(batch, config)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            lengths = batch.lengths[0].cpu().numpy()
            input_inds = batch.input_inds.cpu().numpy()
            cloud_inds = batch.cloud_inds.cpu().numpy()
            offset = 0
            for batch_index, length in enumerate(lengths):
                indices = input_inds[offset:offset + length]
                cloud_index = int(cloud_inds[batch_index])
                np.add.at(probabilities[cloud_index], indices, probs[offset:offset + length])
                np.add.at(counts[cloud_index], indices, 1)
                offset += length
            batches += 1
            done = sum(int(np.minimum(c, coverage).sum()) for c in counts)
            bar.update(max(done - previous_done, 0))
            previous_done = done
            if all(np.all(c >= coverage) for c in counts):
                break
    bar.close()
    dataset.deterministic_centers = previous_deterministic
    _restore_augmentation(config, saved_aug)
    if not all(np.all(c >= coverage) for c in counts):
        missing = sum(int((c < coverage).sum()) for c in counts)
        raise RuntimeError(f"Complete-cloud coverage failed: {missing} subsampled points remain uncovered")

    raw_truth = []
    raw_probs = []
    for cloud_index, projection in enumerate(dataset.test_proj):
        averaged = probabilities[cloud_index] / np.maximum(counts[cloud_index][:, None], 1)
        raw_probs.append(averaged[projection])
        raw_truth.append(dataset.validation_labels[cloud_index])
    truth = np.concatenate(raw_truth)
    probs = np.concatenate(raw_probs)
    metrics = metrics_from_arrays(truth, probs, CLASS_NAMES)
    metrics["coverage"] = int(coverage)
    metrics["coverage_batches"] = int(batches)
    metrics["evaluation_seconds"] = float(time.perf_counter() - started)
    return metrics, raw_probs


def save_outputs(output_dir, metrics, dataset, raw_probabilities, metadata):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(metadata)
    payload["metrics"] = serializable(metrics)
    (output_dir / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with (output_dir / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "oa", "macc", "miou", "bumppothole_iou", "map",
            "bumppothole_ap", "bumppothole_precision",
            "bumppothole_recall", "bumppothole_f1",
        ])
        writer.writerow([
            metrics["oa"], metrics["macc"], metrics["miou"], metrics["defect_iou"],
            metrics["map"], metrics["defect_ap"], metrics["defect_precision"],
            metrics["defect_recall"], metrics["defect_f1"],
        ])

    with (output_dir / "per_class_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class_id", "class_name", "iou_percent", "accuracy_percent", "ap_percent"])
        for index, name in enumerate(CLASS_NAMES):
            writer.writerow([
                index, name, metrics["iou_per_class"][index],
                metrics["acc_per_class"][index], metrics["ap_per_class"][index],
            ])
    np.savetxt(output_dir / "confusion_matrix.csv", metrics["confusion"], fmt="%d", delimiter=",")
    np.savetxt(
        output_dir / "confusion_matrix_normalized.csv",
        metrics["confusion_normalized"],
        fmt="%.6f",
        delimiter=",",
    )

    probability_dir = output_dir / "probabilities"
    probability_dir.mkdir(exist_ok=True)
    with (output_dir / "per_sample_metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "sample_id", "points", "oa", "miou", "background_iou", "defect_iou",
            "map", "defect_ap", "defect_precision", "defect_recall", "defect_f1",
        ])
        for cloud_name, truth, probs in zip(
            dataset.cloud_names, dataset.validation_labels, raw_probabilities
        ):
            sample_metrics = metrics_from_arrays(truth, probs, CLASS_NAMES)
            prediction = probs.argmax(axis=1).astype(np.uint8)
            np.savez_compressed(
                probability_dir / f"{cloud_name}.npz",
                probabilities=probs.astype(np.float32),
                prediction=prediction,
                ground_truth=truth.astype(np.uint8),
            )
            writer.writerow([
                cloud_name, len(truth), sample_metrics["oa"], sample_metrics["miou"],
                sample_metrics["iou_per_class"][0], sample_metrics["defect_iou"],
                sample_metrics["map"], sample_metrics["defect_ap"],
                sample_metrics["defect_precision"], sample_metrics["defect_recall"],
                sample_metrics["defect_f1"],
            ])

    with (output_dir / "evaluation_manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["index", "sample_id", "raw_points", "probability_file", "ply_file"])
        for index, (cloud_name, truth) in enumerate(zip(dataset.cloud_names, dataset.validation_labels)):
            writer.writerow([
                index, cloud_name, len(truth),
                f"probabilities/{cloud_name}.npz", f"ply/{cloud_name}.ply",
            ])

    colors = np.asarray([[170, 170, 170], [230, 70, 70]], dtype=np.uint8)
    ply_dir = output_dir / "ply"
    ply_dir.mkdir(exist_ok=True)
    for cloud_index, (xyz, truth, probs) in enumerate(
        zip(dataset.raw_points, dataset.validation_labels, raw_probabilities)
    ):
        pred = probs.argmax(axis=1).astype(np.int32)
        rgb = colors[pred]
        fields = [xyz, rgb, truth.astype(np.int32), pred, probs.astype(np.float32)]
        names = [
            "x", "y", "z", "red", "green", "blue", "ground_truth", "prediction",
            *[f"prob_{name.lower()}" for name in CLASS_NAMES],
        ]
        write_ply(str(ply_dir / f"{dataset.cloud_names[cloud_index]}.ply"), fields, names)

    positions = np.arange(len(CLASS_NAMES))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].bar(positions, metrics["iou_per_class"])
    axes[0].set_title(f"IoU per class (mIoU={metrics['miou']:.2f}%)")
    axes[1].bar(positions, metrics["ap_per_class"], color="#e1812c")
    axes[1].set_title(f"AP per class (mAP={metrics['map']:.2f}%)")
    for axis in axes:
        axis.set_xticks(positions, CLASS_NAMES, rotation=25, ha="right")
        axis.set_ylim(0, 100)
        axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "iou_ap_per_class.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(metrics["confusion"], cmap="Blues")
    axis.set_xticks(positions, CLASS_NAMES, rotation=30, ha="right")
    axis.set_yticks(positions, CLASS_NAMES)
    axis.set_xlabel("Prediction")
    axis.set_ylabel("Ground truth")
    axis.set_title("Confusion matrix")
    fig.colorbar(image, ax=axis)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=180)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 6))
    image = axis.imshow(metrics["confusion_normalized"], cmap="Blues", vmin=0, vmax=100)
    axis.set_xticks(positions, CLASS_NAMES, rotation=30, ha="right")
    axis.set_yticks(positions, CLASS_NAMES)
    axis.set_xlabel("Prediction")
    axis.set_ylabel("Ground truth")
    axis.set_title("Row-normalized confusion matrix (%)")
    for row in range(len(CLASS_NAMES)):
        for column in range(len(CLASS_NAMES)):
            value = metrics["confusion_normalized"][row, column]
            axis.text(column, row, f"{value:.1f}", ha="center", va="center")
    fig.colorbar(image, ax=axis)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix_normalized.png", dpi=180)
    plt.close(fig)
