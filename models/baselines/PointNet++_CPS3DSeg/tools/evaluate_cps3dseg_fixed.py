from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openpoints.dataset import get_features_by_keys
from openpoints.models import build_model_from_cfg
from openpoints.transforms import build_transforms_from_cfg
from openpoints.utils import EasyConfig, set_random_seed


CLASSES = ["background", "defect"]
COLORS = np.asarray([[180, 180, 180], [255, 0, 0]], dtype=np.uint8)
EXPECTED_TEST_SHA256 = (
    "6bf589ae2a5ca4d1d439a7f54d9f26580719001b8c05ae9e13d4fd3d2ef8759b"
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_trusted_local_checkpoint(model, checkpoint_path: Path):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    state = checkpoint
    for key in ("model", "state_dict", "base_model", "net", "network"):
        if isinstance(checkpoint, dict) and key in checkpoint:
            state = checkpoint[key]
            break
    state = {
        key.removeprefix("module."): value
        for key, value in state.items()
    }
    model.load_state_dict(state, strict=True)
    return int(checkpoint.get("epoch", -1)), checkpoint.get("metrics", {})


def normalize_xyz(xyz: np.ndarray):
    normalized = xyz.astype(np.float32, copy=True)
    normalized -= normalized.min(axis=0, keepdims=True)
    span = normalized.max(axis=0, keepdims=True)
    span[span < 1.0e-6] = 1.0
    normalized /= span
    return normalized


def load_sample(path: Path):
    points = np.load(path, allow_pickle=False).astype(np.float32, copy=False)
    if points.ndim != 2 or points.shape[1] != 4:
        raise ValueError(f"Expected (N, 4) x/y/z/label in {path}, got {points.shape}")
    if not np.isfinite(points).all():
        raise ValueError(f"Non-finite values in {path}")
    xyz = points[:, :3].astype(np.float32, copy=False)
    target = points[:, 3].astype(np.int64, copy=False)
    if target.min(initial=0) < 0 or target.max(initial=0) > 1:
        raise ValueError(f"Labels outside 0/1 in {path}")
    return xyz, target


def predict_full_cloud(model, cfg, transform, path: Path):
    xyz, target = load_sample(path)
    data = {"pos": normalize_xyz(xyz)}
    data = transform(data)
    data["heights"] = data["pos"][:, 2:3].contiguous()
    data = {
        key: value.unsqueeze(0).cuda(non_blocking=True)
        for key, value in data.items()
    }
    data["x"] = get_features_by_keys(data, cfg.feature_keys)
    with torch.no_grad():
        logits = model(data)[0].transpose(0, 1).contiguous()
        probabilities = torch.softmax(logits, dim=1).cpu().numpy()
    prediction = probabilities.argmax(axis=1).astype(np.uint8, copy=False)
    return xyz, target, prediction, probabilities.astype(np.float32, copy=False)


def confusion(prediction, target):
    encoded = 2 * target.astype(np.int64) + prediction.astype(np.int64)
    return np.bincount(encoded, minlength=4).reshape(2, 2)


def metrics_from_confusion(hist):
    tp = np.diag(hist).astype(np.float64)
    actual = hist.sum(axis=1).astype(np.float64)
    predicted = hist.sum(axis=0).astype(np.float64)
    union = actual + predicted - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)
    accuracy = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0)
    precision_defect = float(
        tp[1] / predicted[1] if predicted[1] > 0 else 0.0
    )
    recall_defect = float(tp[1] / actual[1] if actual[1] > 0 else 0.0)
    f1_defect = (
        2.0 * precision_defect * recall_defect
        / (precision_defect + recall_defect)
        if precision_defect + recall_defect > 0
        else 0.0
    )
    return {
        "oa": float(tp.sum() / max(hist.sum(), 1)),
        "macc": float(np.mean(accuracy)),
        "miou": float(np.mean(iou)),
        "iou_background": float(iou[0]),
        "iou_defect": float(iou[1]),
        "acc_background": float(accuracy[0]),
        "acc_defect": float(accuracy[1]),
        "precision_defect": precision_defect,
        "recall_defect": recall_defect,
        "f1_defect": f1_defect,
    }


def write_binary_ply(
    path: Path,
    xyz: np.ndarray,
    rgb: np.ndarray,
    scalar_label: np.ndarray,
    defect_probability: np.ndarray,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
            ("scalar_label", "<f4"),
            ("defect_probability", "<f4"),
        ]
    )
    vertices = np.empty(len(xyz), dtype=dtype)
    vertices["x"], vertices["y"], vertices["z"] = xyz.T
    rgb = np.asarray(rgb, dtype=np.uint8)
    vertices["red"], vertices["green"], vertices["blue"] = rgb.T
    vertices["scalar_label"] = scalar_label.astype(np.float32, copy=False)
    vertices["defect_probability"] = defect_probability.astype(
        np.float32, copy=False
    )
    header = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {len(vertices)}",
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
        "property float scalar_label",
        "property float defect_probability",
        "end_header",
    ]
    with path.open("wb") as stream:
        stream.write(("\n".join(header) + "\n").encode("ascii"))
        vertices.tofile(stream)


def main():
    parser = argparse.ArgumentParser("CPS3D-Seg fixed Test-195 evaluation")
    parser.add_argument("--cfg", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument(
        "--manifest",
        default=str(
            ROOT / "data" / "cps3dseg_z_v2" / "splits" / "test.txt"
        ),
    )
    parser.add_argument("--out_dir", default="")
    parser.add_argument("--model_name", default="PointNet++-SSG")
    parser.add_argument("--sample_id", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no_ply", action="store_true")
    parser.add_argument("--skip_hash_check", action="store_true")
    args = parser.parse_args()

    set_random_seed(20260714, deterministic=True)
    cfg = EasyConfig()
    cfg.load(args.cfg, recursive=True)
    cfg.rank = 0
    cfg.distributed = False
    cfg.sync_bn = False

    manifest_path = Path(args.manifest)
    manifest_hash = file_sha256(manifest_path)
    if not args.skip_hash_check and manifest_hash != EXPECTED_TEST_SHA256:
        raise RuntimeError(
            f"Fixed Test manifest SHA256 mismatch: {manifest_hash}"
        )
    sample_ids = [
        line.strip()
        for line in manifest_path.read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if line.strip()
    ]
    if args.sample_id:
        sample_ids = [item for item in sample_ids if item == args.sample_id]
        if not sample_ids:
            raise ValueError(f"Unknown fixed Test sample: {args.sample_id}")
    if args.limit > 0:
        sample_ids = sample_ids[: args.limit]

    checkpoint_path = Path(args.ckpt)
    model = build_model_from_cfg(cfg.model).cuda().eval()
    checkpoint_epoch, checkpoint_metrics = load_trusted_local_checkpoint(
        model, checkpoint_path
    )
    transform = build_transforms_from_cfg("val", cfg.datatransforms)

    if args.out_dir:
        output_root = Path(args.out_dir)
    else:
        output_root = (
            ROOT
            / "test_results"
            / "cps3dseg_z_v2_fixed195_v1"
            / args.model_name
            / checkpoint_path.stem
        )
    output_root.mkdir(parents=True, exist_ok=True)
    raw_root = Path(cfg.dataset.common.data_root) / "raw"

    total_hist = np.zeros((2, 2), dtype=np.int64)
    probability_parts = []
    target_parts = []
    result_rows = []
    for sample_id in tqdm(sample_ids, desc="CPS3D-Seg fixed Test"):
        sample_path = raw_root / f"{sample_id}.npy"
        if not sample_path.is_file():
            raise FileNotFoundError(sample_path)
        xyz, target, prediction, probabilities = predict_full_cloud(
            model, cfg, transform, sample_path
        )
        hist = confusion(prediction, target)
        total_hist += hist
        sample_metrics = metrics_from_confusion(hist)
        probability_parts.append(probabilities)
        target_parts.append(target.astype(np.uint8, copy=False))
        result_rows.append(
            {
                "sample_id": sample_id,
                "points": len(target),
                **{
                    key: f"{100.0 * value:.6f}"
                    for key, value in sample_metrics.items()
                },
            }
        )

        if not args.no_ply:
            probability = probabilities[:, 1]
            neutral_rgb = np.full((len(xyz), 3), 180, dtype=np.uint8)
            probability_rgb = np.stack(
                [
                    np.clip(255.0 * probability, 0, 255),
                    np.zeros_like(probability),
                    np.clip(255.0 * (1.0 - probability), 0, 255),
                ],
                axis=1,
            ).astype(np.uint8)
            write_binary_ply(
                output_root / "raw_with_gt_scalar" / f"{sample_id}.ply",
                xyz,
                neutral_rgb,
                target,
                probability,
            )
            write_binary_ply(
                output_root / "raw_with_pred_scalar" / f"{sample_id}.ply",
                xyz,
                neutral_rgb,
                prediction,
                probability,
            )
            write_binary_ply(
                output_root / "gt_label_color" / f"{sample_id}.ply",
                xyz,
                COLORS[target],
                target,
                probability,
            )
            write_binary_ply(
                output_root / "pred_label_color" / f"{sample_id}.ply",
                xyz,
                COLORS[prediction],
                prediction,
                probability,
            )
            write_binary_ply(
                output_root / "defect_probability" / f"{sample_id}.ply",
                xyz,
                probability_rgb,
                prediction,
                probability,
            )

    total_metrics = metrics_from_confusion(total_hist)
    all_probabilities = np.concatenate(probability_parts, axis=0)
    all_targets = np.concatenate(target_parts, axis=0)
    aps = np.asarray(
        [
            average_precision_score(
                (all_targets == class_index).astype(np.uint8),
                all_probabilities[:, class_index],
            )
            for class_index in range(2)
        ],
        dtype=np.float64,
    )
    overall = {
        **{key: 100.0 * value for key, value in total_metrics.items()},
        "ap_background": float(100.0 * aps[0]),
        "ap_defect": float(100.0 * aps[1]),
        "map": float(100.0 * aps.mean()),
        "points": int(total_hist.sum()),
        "samples": len(sample_ids),
        "classes": CLASSES,
    }
    result_rows.append(
        {
            "sample_id": "__TOTAL__",
            "points": int(total_hist.sum()),
            **{
                key: f"{100.0 * value:.6f}"
                for key, value in total_metrics.items()
            },
        }
    )
    csv_path = output_root / "per_sample_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(result_rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(result_rows)

    with (output_root / "confusion_matrix.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["gt/pred", *CLASSES])
        for class_name, row in zip(CLASSES, total_hist):
            writer.writerow([class_name, *row.tolist()])

    (output_root / "overall_metrics.json").write_text(
        json.dumps(overall, indent=2) + "\n",
        encoding="utf-8",
    )
    (output_root / "summary.json").write_text(
        json.dumps(overall, indent=2) + "\n",
        encoding="utf-8",
    )
    with (output_root / "evaluation_manifest.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample_id"])
        writer.writerows([[sample_id] for sample_id in sample_ids])
    metadata = {
        "protocol": "cps3dseg_z_v2_fixed195_v1",
        "model_name": args.model_name,
        "checkpoint": str(checkpoint_path.resolve()),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "checkpoint_epoch": checkpoint_epoch,
        "checkpoint_metrics": checkpoint_metrics,
        "config": str(Path(args.cfg).resolve()),
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": manifest_hash,
        "expected_manifest_sha256": EXPECTED_TEST_SHA256,
        "samples": len(sample_ids),
        "sample_id_rule": "original fixed sample_id",
        "input": "normalized XYZ geometry + normalized z feature",
        "full_cloud": True,
        "voxel_size": None,
    }
    (output_root / "evaluation_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=lambda value: value.tolist())
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps(overall, indent=2))
    print(f"Saved: {output_root}")


if __name__ == "__main__":
    main()
