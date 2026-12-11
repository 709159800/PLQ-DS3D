from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from openpoints.models import build_model_from_cfg
from openpoints.utils import EasyConfig


CLASS_COLORS = np.asarray([[160, 160, 160], [230, 25, 75]], dtype=np.uint8)
PROTOCOL_NAME = "rsrd_official90_v1"
EXPECTED_SPLIT_HASHES = {
    "val": "951a6da73483049df743911665719861cd09a158e783841bff00431e95f41110",
    "test": "c153840ca8fe45a77535d8611cc67f5570133d3274787953661d3e918d251a23",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def to_json_value(value):
    if isinstance(value, dict):
        return {key: to_json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    return value


def load_checkpoint(model: torch.nn.Module, path: Path) -> tuple[int, dict]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    state = {key.replace("module.", ""): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
    return int(checkpoint.get("epoch", -1)), checkpoint.get("metrics", {})


def align_xyz(xyz: np.ndarray) -> np.ndarray:
    aligned = xyz.astype(np.float32, copy=True)
    aligned -= aligned.mean(axis=0, keepdims=True)
    aligned[:, 2] -= aligned[:, 2].min()
    return aligned


def confusion_metrics(confusion: np.ndarray) -> dict:
    tp = np.diag(confusion).astype(np.float64)
    actual = confusion.sum(axis=1).astype(np.float64)
    predicted = confusion.sum(axis=0).astype(np.float64)
    union = actual + predicted - tp
    iou = 100.0 * tp / np.maximum(union, 1.0)
    acc = 100.0 * tp / np.maximum(actual, 1.0)
    precision_defect = 100.0 * tp[1] / max(predicted[1], 1.0)
    recall_defect = acc[1]
    f1_defect = 2.0 * precision_defect * recall_defect / max(precision_defect + recall_defect, 1e-12)
    return {
        "oa": 100.0 * tp.sum() / max(confusion.sum(), 1),
        "macc": float(acc.mean()),
        "miou": float(iou.mean()),
        "iou_per_class": iou.tolist(),
        "acc_per_class": acc.tolist(),
        "precision_defect": float(precision_defect),
        "recall_defect": float(recall_defect),
        "f1_defect": float(f1_defect),
    }


def update_confusion(confusion: np.ndarray, target: np.ndarray, prediction: np.ndarray) -> None:
    mapping = target.astype(np.int64) * 2 + prediction.astype(np.int64)
    confusion += np.bincount(mapping, minlength=4).reshape(2, 2)


def read_pcd_rgb(path: Path, expected_points: int) -> np.ndarray:
    header = {}
    with path.open("rb") as handle:
        while True:
            text = handle.readline().decode("ascii").strip()
            parts = text.split()
            if parts and parts[0] in {"FIELDS", "SIZE", "TYPE", "COUNT", "POINTS", "DATA"}:
                header[parts[0]] = parts[1:]
            if parts and parts[0] == "DATA":
                offset = handle.tell()
                break
    fields = header["FIELDS"]
    sizes = [int(value) for value in header["SIZE"]]
    types = header["TYPE"]
    dtype_map = {
        ("F", 4): "<f4",
        ("U", 1): "u1",
        ("U", 2): "<u2",
        ("I", 2): "<i2",
    }
    dtype = np.dtype([(name, dtype_map[(kind, size)]) for name, size, kind in zip(fields, sizes, types)])
    points = np.memmap(path, dtype=dtype, mode="r", offset=offset, shape=(int(header["POINTS"][0]),))
    if len(points) != expected_points:
        raise ValueError(f"PCD/cache point mismatch: {path}")
    if not {"r", "g", "b"}.issubset(points.dtype.names):
        return np.full((expected_points, 3), 160, dtype=np.uint8)
    return np.column_stack((points["r"], points["g"], points["b"])).astype(np.uint8)


def write_binary_ply(
    path: Path,
    xyz: np.ndarray,
    rgb: np.ndarray,
    gt: np.ndarray,
    prediction: np.ndarray,
    probability: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(xyz)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "property float gt_label\nproperty float pred_label\n"
        "property float defect_probability\n"
        "end_header\n"
    ).encode("ascii")
    vertex_dtype = np.dtype(
        [
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
            ("red", "u1"), ("green", "u1"), ("blue", "u1"),
            ("gt_label", "<f4"), ("pred_label", "<f4"), ("defect_probability", "<f4"),
        ]
    )
    vertices = np.empty(len(xyz), dtype=vertex_dtype)
    vertices["x"], vertices["y"], vertices["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    vertices["red"], vertices["green"], vertices["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    vertices["gt_label"] = gt
    vertices["pred_label"] = prediction
    vertices["defect_probability"] = probability
    with path.open("wb") as handle:
        handle.write(header)
        vertices.tofile(handle)


def main() -> None:
    parser = argparse.ArgumentParser("Evaluate PointNet++ on the fixed RSRD split")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--save-ply", action="store_true")
    parser.add_argument("--model-name", default="PointNet++-SSG-Z")
    parser.add_argument(
        "--sample-id",
        default=None,
        help="Evaluate one fixed-split sample for a smoke test.",
    )
    args = parser.parse_args()

    cfg = EasyConfig()
    cfg.load(str(PROJECT_ROOT / "cfgs" / "rsrd" / "pointnet2-ssg-z.yaml"), recursive=True)
    model = build_model_from_cfg(cfg.model).cuda().eval()
    epoch, checkpoint_metrics = load_checkpoint(model, args.checkpoint)

    output_dir = args.output_dir or (
        PROJECT_ROOT / "test_results" / f"{args.split}_{args.checkpoint.stem}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    data_root = PROJECT_ROOT / "data" / "rsrd_official90_v1"
    split_root = data_root / "splits"
    cache_root = data_root / "cache"
    raw_root = data_root / "raw_pcd"
    split_file = split_root / f"{args.split}.txt"
    actual_split_hash = sha256_file(split_file)
    if actual_split_hash != EXPECTED_SPLIT_HASHES[args.split]:
        raise RuntimeError(
            f"Fixed {args.split} split SHA-256 mismatch: {actual_split_hash}"
        )
    relative_paths = [
        line.strip() for line in split_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.sample_id:
        relative_paths = [
            path for path in relative_paths if Path(path).stem == args.sample_id
        ]
        if not relative_paths:
            raise ValueError(
                f"sample_id is not present in fixed {args.split}: {args.sample_id}"
            )
    manifest_by_sample = {}
    manifest_file = data_root / "metadata" / "manifest.csv"
    with manifest_file.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            manifest_by_sample[row["sample_id"]] = row

    selected_manifest = [
        manifest_by_sample[Path(relative_path).stem]
        for relative_path in relative_paths
    ]
    with (output_dir / "evaluation_manifest.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=selected_manifest[0].keys())
        writer.writeheader()
        writer.writerows(selected_manifest)

    confusion = np.zeros((2, 2), dtype=np.int64)
    all_probabilities, all_targets, per_sample = [], [], []
    start = time.perf_counter()
    with torch.no_grad():
        for index, relative_path in enumerate(relative_paths, start=1):
            cache_path = cache_root / relative_path
            points = np.load(cache_path, allow_pickle=False)
            xyz = points[:, :3].astype(np.float32, copy=False)
            target = points[:, 3].astype(np.int64, copy=False)
            aligned = align_xyz(xyz)
            pos = torch.from_numpy(aligned).unsqueeze(0).cuda()
            feature = pos[:, :, 2:3].transpose(1, 2).contiguous()
            logits = model({"pos": pos, "x": feature})
            probabilities = torch.softmax(logits, dim=1)[0].transpose(0, 1).cpu().numpy()
            prediction = probabilities.argmax(axis=1).astype(np.int64)
            defect_probability = probabilities[:, 1]

            sample_confusion = np.zeros((2, 2), dtype=np.int64)
            update_confusion(sample_confusion, target, prediction)
            update_confusion(confusion, target, prediction)
            sample_metrics = confusion_metrics(sample_confusion)
            sample_metrics.update({"sample_id": cache_path.stem, "points": len(target)})
            per_sample.append(sample_metrics)
            all_probabilities.append(probabilities)
            all_targets.append(target)

            if args.save_ply:
                pcd_path = PROJECT_ROOT / manifest_by_sample[cache_path.stem]["source_pcd"]
                rgb = read_pcd_rgb(pcd_path, len(target))
                write_binary_ply(
                    output_dir / "rgb_with_scalars" / f"{cache_path.stem}.ply",
                    xyz,
                    rgb,
                    target,
                    prediction,
                    defect_probability,
                )
                write_binary_ply(
                    output_dir / "gt_label_color" / f"{cache_path.stem}.ply",
                    xyz,
                    CLASS_COLORS[target],
                    target,
                    prediction,
                    defect_probability,
                )
                write_binary_ply(
                    output_dir / "pred_label_color" / f"{cache_path.stem}.ply",
                    xyz,
                    CLASS_COLORS[prediction],
                    target,
                    prediction,
                    defect_probability,
                )

            elapsed = time.perf_counter() - start
            eta = elapsed / index * (len(relative_paths) - index)
            print(
                f"[{args.split} {index}/{len(relative_paths)}] {cache_path.stem} "
                f"points={len(target)} elapsed={elapsed:.1f}s ETA={eta:.1f}s",
                flush=True,
            )

    probabilities = np.concatenate(all_probabilities)
    targets = np.concatenate(all_targets)
    aps = [
        100.0 * average_precision_score((targets == class_index).astype(np.uint8), probabilities[:, class_index])
        for class_index in range(2)
    ]
    summary = confusion_metrics(confusion)
    summary.update(
        {
            "split": args.split,
            "protocol": PROTOCOL_NAME,
            "model_name": args.model_name,
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": sha256_file(args.checkpoint),
            "split_file": str(split_file),
            "split_file_sha256": actual_split_hash,
            "checkpoint_epoch": epoch,
            "samples": len(relative_paths),
            "points": int(len(targets)),
            "confusion_matrix": confusion.tolist(),
            "ap_per_class": aps,
            "map": float(np.mean(aps)),
            "ap_defect": float(aps[1]),
            "checkpoint_metrics": checkpoint_metrics,
        }
    )
    summary = to_json_value(summary)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (output_dir / "per_sample.csv").open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "sample_id", "points", "oa", "macc", "miou",
            "precision_defect", "recall_defect", "f1_defect",
            "iou_per_class", "acc_per_class",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in per_sample:
            writer.writerow({key: row[key] for key in fieldnames})
    with (output_dir / "confusion_matrix.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["gt/pred", "Background", "BumpPothole"])
        writer.writerow(["Background", *confusion[0].tolist()])
        writer.writerow(["BumpPothole", *confusion[1].tolist()])
    evaluation_metadata = {
        "protocol": PROTOCOL_NAME,
        "split": args.split,
        "model_name": args.model_name,
        "config": str(PROJECT_ROOT / "cfgs" / "rsrd" / "pointnet2-ssg-z.yaml"),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": summary["checkpoint_sha256"],
        "split_file": str(split_file),
        "split_file_sha256": actual_split_hash,
        "manifest": str(manifest_file),
        "manifest_sha256": sha256_file(manifest_file),
        "full_cloud": True,
        "voting": False,
        "explicit_feature": "aligned local height z",
        "rgb_used_as_model_input": False,
        "device": torch.cuda.get_device_name(0),
    }
    (output_dir / "evaluation_metadata.json").write_text(
        json.dumps(evaluation_metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    print(f"[done] results={output_dir}")


if __name__ == "__main__":
    main()
