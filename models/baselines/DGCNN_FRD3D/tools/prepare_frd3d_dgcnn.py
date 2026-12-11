from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dgcnn_frd3d.constants import (  # noqa: E402
    BLOCK_SIZE,
    EXPECTED_SPLIT_HASHES,
    K_NEIGHBORS,
    POINTS_PER_BLOCK,
    RAW_DATA_ROOT,
    TRAIN_VOXEL_CACHE,
)
from dgcnn_frd3d.data import (  # noqa: E402
    FRD3DDGCNNTrainDataset,
    build_train_block_index,
    file_sha256,
    read_split,
    resolve_paths,
)
from dgcnn_frd3d.model import DGCNNSemanticSeg  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-data-root", default=RAW_DATA_ROOT)
    parser.add_argument("--train-voxel-root", default=TRAIN_VOXEL_CACHE)
    parser.add_argument("--split-root", default=str(ROOT / "data_splits"))
    parser.add_argument(
        "--train-index-root", default=str(ROOT / "cache" / "train_voxel001_block2mm_v1")
    )
    parser.add_argument("--force-index", action="store_true")
    parser.add_argument("--gpu", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    split_root = Path(args.split_root)
    raw_root = Path(args.raw_data_root)
    voxel_root = Path(args.train_voxel_root)
    index_root = Path(args.train_index_root)
    report_path = ROOT / "verification_artifacts" / "preflight_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    counts = {}
    hashes = {}
    for split_file, expected_hash in EXPECTED_SPLIT_HASHES.items():
        split_path = split_root / split_file
        hashes[split_file] = file_sha256(split_path)
        if hashes[split_file] != expected_hash:
            raise RuntimeError(f"Fixed split hash mismatch: {split_path}")
        relative, paths = resolve_paths(raw_root, split_root, split_file)
        counts[split_file.removesuffix(".txt")] = len(paths)
        print(f"[OK] {split_file}: {len(paths)} files | SHA256={hashes[split_file]}")

    train_relative = read_split(split_root, "train.txt")
    marker = index_root / "index_complete.json"
    if args.force_index or not marker.is_file():
        print("[FRD3D] Building one-time deterministic 2 mm block index over the shared 0.01 mm train cache...")
        index_payload = build_train_block_index(
            train_relative, voxel_root, index_root, BLOCK_SIZE, args.force_index
        )
    else:
        index_payload = json.loads(marker.read_text(encoding="utf-8"))
        if [row["relative"] for row in index_payload.get("rows", [])] != train_relative:
            raise RuntimeError("Existing train block index does not match fixed Train-707")
        print(f"[OK] Existing train block index: {marker}")

    dataset = FRD3DDGCNNTrainDataset(
        split_root, voxel_root, index_root, point_count=POINTS_PER_BLOCK, limit=1
    )
    sample = dataset[0]
    if tuple(sample["feature"].shape) != (7, POINTS_PER_BLOCK):
        raise RuntimeError(f"Unexpected feature shape: {sample['feature'].shape}")
    if tuple(sample["label"].shape) != (POINTS_PER_BLOCK,):
        raise RuntimeError(f"Unexpected label shape: {sample['label'].shape}")
    if not torch.isfinite(sample["feature"]).all():
        raise RuntimeError("Non-finite value in sampled feature")

    # A short CPU forward verifies channel order and the complete model graph without
    # repeating a full 6144-point performance benchmark during every preflight.
    smoke_points = min(512, POINTS_PER_BLOCK)
    model = DGCNNSemanticSeg(input_channels=7).eval()
    with torch.inference_mode():
        logits = model(sample["feature"][:, :smoke_points].unsqueeze(0))
    if tuple(logits.shape) != (1, 5, smoke_points):
        raise RuntimeError(f"Unexpected logits shape: {logits.shape}")

    report = {
        "status": "ok",
        "raw_data_root": str(raw_root),
        "shared_train_voxel_cache": str(voxel_root),
        "train_block_index": str(index_root),
        "split_counts": counts,
        "split_hashes": hashes,
        "block_size_mm": BLOCK_SIZE,
        "point_count": POINTS_PER_BLOCK,
        "k": K_NEIGHBORS,
        "occupied_train_blocks": index_payload["occupied_blocks"],
        "points_per_block": index_payload["points_per_block"],
        "sample": sample["sample"],
        "sample_feature_shape": list(sample["feature"].shape),
        "model_smoke_points": smoke_points,
        "sample_logits_shape": list(logits.shape),
        "cuda_available": torch.cuda.is_available(),
        "requested_gpu": args.gpu,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"[OK] Preflight report: {report_path}")


if __name__ == "__main__":
    main()
