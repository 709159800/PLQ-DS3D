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
from openpoints.dataset.data_util import voxelize
from openpoints.models import build_model_from_cfg
from openpoints.transforms import build_transforms_from_cfg
from openpoints.utils import EasyConfig, set_random_seed


CLASSES = ["Normal", "Burst", "Pit", "Stain", "Warpage", "Pinhole"]
COLORS = np.asarray(
    [
        [160, 160, 160],
        [230, 25, 75],
        [60, 180, 75],
        [0, 130, 200],
        [245, 130, 48],
        [145, 30, 180],
    ],
    dtype=np.uint8,
)
RAW_TO_PAPER6 = np.asarray([0, 1, 2, 3, 4, 0, 1, 5], dtype=np.int64)
DEFECT_INDICES = np.asarray([1, 2, 3, 4, 5], dtype=np.int64)
EXPECTED_FIXED_LIST_SHA256 = (
    "300f139894a1256a18f08f76bb2ff731be11684c190c5063b19316bfdae15923"
)


def load_trusted_local_checkpoint(model, checkpoint_path: str):
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    state_dict = checkpoint
    for key in ("model", "net", "network", "state_dict", "base_model"):
        if key in checkpoint:
            state_dict = checkpoint[key]
            break
    state_dict = {
        key.removeprefix("module."): value
        for key, value in state_dict.items()
    }
    model.load_state_dict(state_dict, strict=True)
    return int(checkpoint.get("epoch", -1)), checkpoint.get("metrics", {})


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_fixed_manifest(requested_path: Path):
    split_root = requested_path.parent
    fixed_list_path = split_root / "test_fixed_163.txt"
    canonical_manifest_path = split_root / "test_manifest.csv"
    if not fixed_list_path.is_file() or not canonical_manifest_path.is_file():
        raise FileNotFoundError(
            f"Fixed Test-163 files are incomplete under {split_root}"
        )
    fixed_list_hash = file_sha256(fixed_list_path)
    if fixed_list_hash != EXPECTED_FIXED_LIST_SHA256:
        raise RuntimeError(
            f"Fixed Test-163 list SHA256 mismatch: {fixed_list_hash}"
        )
    fixed_paths = [
        line.strip().replace("\\", "/")
        for line in fixed_list_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    with canonical_manifest_path.open(
        newline="", encoding="utf-8"
    ) as stream:
        manifest = list(csv.DictReader(stream))
    manifest_paths = [
        row["relative_npz"].replace("\\", "/") for row in manifest
    ]
    if len(manifest) != 163 or manifest_paths != fixed_paths:
        raise RuntimeError(
            "test_manifest.csv does not match fixed Test-163 list/order"
        )
    required_fields = {"sample_id", "relative_npz", "sha256"}
    if not manifest or not required_fields.issubset(manifest[0]):
        raise RuntimeError(
            f"Canonical test manifest is missing fields: {required_fields}"
        )
    return manifest, canonical_manifest_path, fixed_list_path


def write_binary_ply(
    path: Path,
    xyz: np.ndarray,
    normals: np.ndarray,
    rgb: np.ndarray,
    scalar_label: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        ("x", "<f4"),
        ("y", "<f4"),
        ("z", "<f4"),
        ("nx", "<f4"),
        ("ny", "<f4"),
        ("nz", "<f4"),
        ("red", "u1"),
        ("green", "u1"),
        ("blue", "u1"),
        ("scalar_label", "<f4"),
    ]
    header = [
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
        "property float scalar_label",
        "end_header",
    ]
    vertices = np.empty(len(xyz), dtype=np.dtype(fields))
    for index, name in enumerate(("x", "y", "z")):
        vertices[name] = xyz[:, index].astype(np.float32, copy=False)
    for index, name in enumerate(("nx", "ny", "nz")):
        vertices[name] = normals[:, index].astype(np.float32, copy=False)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8, copy=False)
    vertices["red"], vertices["green"], vertices["blue"] = rgb.T
    vertices["scalar_label"] = scalar_label.astype(np.float32, copy=False)
    with path.open("wb") as stream:
        stream.write(("\n".join(header) + "\n").encode("ascii"))
        vertices.tofile(stream)


def confusion(pred: np.ndarray, target: np.ndarray, num_classes: int) -> np.ndarray:
    encoded = num_classes * target.astype(np.int64) + pred.astype(np.int64)
    return np.bincount(encoded, minlength=num_classes ** 2).reshape(num_classes, num_classes)


def confusion_metrics(hist: np.ndarray):
    tp = np.diag(hist).astype(np.float64)
    actual = hist.sum(axis=1).astype(np.float64)
    predicted = hist.sum(axis=0).astype(np.float64)
    union = actual + predicted - tp
    ious = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0) * 100.0
    accs = np.divide(tp, actual, out=np.zeros_like(tp), where=actual > 0) * 100.0
    return {
        "oa": float(tp.sum() / max(hist.sum(), 1) * 100.0),
        "macc": float(np.mean(accs)),
        "miou": float(np.mean(ious)),
        "defect_miou": float(np.mean(ious[DEFECT_INDICES])),
        "ious": ious,
        "accs": accs,
    }


def pointwise_ap(probabilities: np.ndarray, target: np.ndarray):
    aps = np.asarray(
        [
            average_precision_score((target == class_index).astype(np.uint8), probabilities[:, class_index]) * 100.0
            for class_index in range(len(CLASSES))
        ]
    )
    return {
        "map": float(np.mean(aps)),
        "defect_map": float(np.mean(aps[DEFECT_INDICES])),
        "aps": aps,
    }


def load_points(path: Path):
    with np.load(path, allow_pickle=False) as archive:
        points = archive["points"].astype(np.float32, copy=False)
    if points.ndim != 2 or points.shape[1] != 7:
        raise ValueError(f"Expected (N, 7) points in {path}, got {points.shape}")
    xyz = points[:, :3]
    normals = points[:, 3:6]
    raw_label = points[:, 6].astype(np.int64, copy=False)
    label = RAW_TO_PAPER6[raw_label]
    return xyz, normals, label


def predict_full_resolution(
    model,
    cfg,
    transform,
    sample_path: Path,
    voxel_size: float,
    max_votes: int,
):
    xyz, normals, target = load_points(sample_path)
    coord = xyz.copy()
    coord -= coord.min(axis=0, keepdims=True)
    idx_sort, _, count = voxelize(coord.copy(), voxel_size, mode=1)
    starts = np.cumsum(np.insert(count, 0, 0))[:-1]
    votes = int(count.max()) if max_votes <= 0 else min(int(count.max()), max_votes)

    logit_sum = torch.zeros((len(coord), cfg.num_classes), dtype=torch.float32, device="cuda")
    logit_count = torch.zeros((len(coord), 1), dtype=torch.float32, device="cuda")
    with torch.no_grad():
        for vote_index in range(votes):
            indices = idx_sort[starts + vote_index % count]
            data = {
                "pos": coord[indices].astype(np.float32, copy=False),
                "x": normals[indices].astype(np.float32, copy=False),
            }
            data = transform(data)
            data["pos"] = data["pos"].unsqueeze(0)
            data["x"] = data["x"].unsqueeze(0)
            for key in data:
                data[key] = data[key].cuda(non_blocking=True)
            data["x"] = get_features_by_keys(data, cfg.feature_keys)
            logits = model(data)[0].transpose(0, 1).contiguous()
            index_tensor = torch.from_numpy(indices.astype(np.int64, copy=False)).cuda(non_blocking=True)
            logit_sum.index_add_(0, index_tensor, logits)
            logit_count.index_add_(
                0,
                index_tensor,
                torch.ones((len(indices), 1), dtype=torch.float32, device="cuda"),
            )

    mean_logits = logit_sum / logit_count.clamp_min(1.0)
    probabilities = torch.softmax(mean_logits, dim=1).cpu().numpy().astype(np.float32, copy=False)
    prediction = probabilities.argmax(axis=1).astype(np.uint8, copy=False)
    return xyz, normals, target, prediction, probabilities, votes, int(len(count))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cfg", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument(
        "--manifest",
        default=str(ROOT / "data_splits" / "optsnd_fixed_v1" / "test_manifest.csv"),
    )
    parser.add_argument("--out_dir", default="")
    parser.add_argument("--voxel_size", type=float, default=0.04)
    parser.add_argument("--max_votes", type=int, default=0)
    parser.add_argument("--sample_id", default="")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no_ply", action="store_true")
    parser.add_argument("--skip_hash_check", action="store_true")
    args = parser.parse_args()

    set_random_seed(0, deterministic=False)
    cfg = EasyConfig()
    cfg.load(args.cfg, recursive=True)
    cfg.rank = 0
    cfg.distributed = False
    cfg.sync_bn = False

    model = build_model_from_cfg(cfg.model).cuda().eval()
    checkpoint_epoch, _ = load_trusted_local_checkpoint(model, args.ckpt)
    transform = build_transforms_from_cfg("val", cfg.datatransforms)

    manifest, manifest_path, fixed_list_path = load_fixed_manifest(
        Path(args.manifest)
    )
    if args.sample_id:
        manifest = [row for row in manifest if row["sample_id"] == args.sample_id]
        if not manifest:
            raise ValueError(f"sample_id not found in fixed manifest: {args.sample_id}")
    if args.limit > 0:
        manifest = manifest[: args.limit]

    dataset_root = Path(cfg.dataset.common.data_root)
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else ROOT / "test_results" / "fixed_163" / Path(args.ckpt).stem
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    total_hist = np.zeros((cfg.num_classes, cfg.num_classes), dtype=np.int64)
    probability_parts, target_parts, rows = [], [], []
    for row in tqdm(manifest, desc="OPTSND fixed test"):
        sample_id = row["sample_id"]
        sample_path = dataset_root / row["relative_npz"]
        if not args.skip_hash_check and file_sha256(sample_path) != row["sha256"]:
            raise RuntimeError(f"SHA256 mismatch: {sample_path}")
        xyz, normals, target, pred, probabilities, votes, voxels = predict_full_resolution(
            model,
            cfg,
            transform,
            sample_path,
            args.voxel_size,
            args.max_votes,
        )
        hist = confusion(pred, target, cfg.num_classes)
        total_hist += hist
        metrics = confusion_metrics(hist)
        probability_parts.append(probabilities)
        target_parts.append(target.astype(np.uint8, copy=False))
        rows.append(
            {
                "sample_id": sample_id,
                "points": len(target),
                "voxels": voxels,
                "votes": votes,
                "oa": f"{metrics['oa']:.4f}",
                "macc": f"{metrics['macc']:.4f}",
                "miou": f"{metrics['miou']:.4f}",
                "defect_miou": f"{metrics['defect_miou']:.4f}",
                "ious": " ".join(f"{value:.4f}" for value in metrics["ious"]),
                "map": "",
                "defect_map": "",
                "aps": "",
            }
        )
        if not args.no_ply:
            normal_rgb = np.clip((normals + 1.0) * 127.5, 0, 255)
            write_binary_ply(
                out_dir / "raw_with_gt_scalar" / f"{sample_id}.ply",
                xyz,
                normals,
                normal_rgb,
                target,
            )
            write_binary_ply(
                out_dir / "raw_with_pred_scalar" / f"{sample_id}.ply",
                xyz,
                normals,
                normal_rgb,
                pred,
            )
            write_binary_ply(
                out_dir / "gt_label_color" / f"{sample_id}.ply",
                xyz,
                normals,
                COLORS[target],
                target,
            )
            write_binary_ply(
                out_dir / "pred_label_color" / f"{sample_id}.ply",
                xyz,
                normals,
                COLORS[pred],
                pred,
            )

    total_metrics = confusion_metrics(total_hist)
    ranking = pointwise_ap(np.concatenate(probability_parts), np.concatenate(target_parts))
    rows.append(
        {
            "sample_id": "__TOTAL__",
            "points": int(total_hist.sum()),
            "voxels": "",
            "votes": "",
            "oa": f"{total_metrics['oa']:.4f}",
            "macc": f"{total_metrics['macc']:.4f}",
            "miou": f"{total_metrics['miou']:.4f}",
            "defect_miou": f"{total_metrics['defect_miou']:.4f}",
            "ious": " ".join(f"{value:.4f}" for value in total_metrics["ious"]),
            "map": f"{ranking['map']:.4f}",
            "defect_map": f"{ranking['defect_map']:.4f}",
            "aps": " ".join(f"{value:.4f}" for value in ranking["aps"]),
        }
    )
    metrics_path = out_dir / "per_sample_metrics.csv"
    with metrics_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    metadata = {
        "checkpoint": str(Path(args.ckpt).resolve()),
        "checkpoint_epoch": checkpoint_epoch,
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": file_sha256(manifest_path),
        "fixed_test_list": str(fixed_list_path.resolve()),
        "fixed_test_list_sha256": file_sha256(fixed_list_path),
        "samples": len(manifest),
        "voxel_size": args.voxel_size,
        "max_votes": args.max_votes,
        "classes": CLASSES,
        "sample_id_rule": "original NPZ filename stem",
    }
    (out_dir / "evaluation_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    overall = {
        "oa": total_metrics["oa"],
        "macc": total_metrics["macc"],
        "miou": total_metrics["miou"],
        "defect_miou": total_metrics["defect_miou"],
        "ious": total_metrics["ious"].tolist(),
        "accs": total_metrics["accs"].tolist(),
        "map": ranking["map"],
        "defect_map": ranking["defect_map"],
        "aps": ranking["aps"].tolist(),
        "classes": CLASSES,
    }
    (out_dir / "overall_metrics.json").write_text(
        json.dumps(overall, indent=2) + "\n",
        encoding="utf-8",
    )
    np.savetxt(
        out_dir / "confusion_matrix.csv",
        total_hist,
        delimiter=",",
        fmt="%d",
        header=",".join(CLASSES),
        comments="",
    )

    print(f"Checkpoint epoch: {checkpoint_epoch}")
    print(
        f"OA/mACC/mIoU/defect-mIoU: {total_metrics['oa']:.2f} "
        f"{total_metrics['macc']:.2f} {total_metrics['miou']:.2f} "
        f"{total_metrics['defect_miou']:.2f}"
    )
    print("IoU per class:", np.array2string(total_metrics["ious"], precision=2))
    print(f"mAP/defect-mAP: {ranking['map']:.2f} {ranking['defect_map']:.2f}")
    print("AP per class:", np.array2string(ranking["aps"], precision=2))
    print(f"Saved: {metrics_path}")


if __name__ == "__main__":
    main()
