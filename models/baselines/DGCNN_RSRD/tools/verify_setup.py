from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dgcnn_rsrd.constants import (  # noqa: E402
    BLOCK_SIZE_M,
    EXPECTED_SPLIT_HASHES,
    K_NEIGHBORS,
    MIN_TRAIN_BLOCK_POINTS,
    POINTS_PER_BLOCK,
    TRAIN_LOOP,
)
from dgcnn_rsrd.data import (  # noqa: E402
    RSRDDGCNNTrainDataset,
    file_sha256,
    resolve_paths,
)
from dgcnn_rsrd.model import DGCNNSemanticSeg, parameter_count  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        default=str(ROOT / "data" / "rsrd_official90_v1" / "cache"),
    )
    parser.add_argument("--split-root", default=str(ROOT / "data_splits"))
    parser.add_argument(
        "--block-cache",
        default=str(ROOT / "cache" / "train_blocks_3m_min100.json"),
    )
    parser.add_argument("--gpu", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    official_model = ROOT / "official_source" / "tensorflow" / "sem_seg" / "model.py"
    if not official_model.is_file():
        raise FileNotFoundError(f"Official semantic source missing: {official_model}")

    split_counts = {}
    for name, expected_count in (
        ("train.txt", 496),
        ("val.txt", 124),
        ("test.txt", 90),
    ):
        path = Path(args.split_root) / name
        actual_hash = file_sha256(path)
        if actual_hash != EXPECTED_SPLIT_HASHES[name]:
            raise RuntimeError(f"Split hash mismatch: {path}")
        count = len(
            [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        )
        if count != expected_count:
            raise RuntimeError(f"Split count mismatch for {name}: {count}")
        split_counts[name] = count

    dataset = RSRDDGCNNTrainDataset(
        args.data_root,
        args.split_root,
        args.block_cache,
    )
    if dataset.occupied_blocks != 992:
        raise RuntimeError(
            f"Expected 992 occupied train blocks, got {dataset.occupied_blocks:,}"
        )
    if len(dataset) != 992 * TRAIN_LOOP:
        raise RuntimeError(
            f"Expected {992 * TRAIN_LOOP:,} virtual train blocks, got {len(dataset):,}"
        )
    sample = dataset[0]
    if sample["feature"].shape != (6, POINTS_PER_BLOCK):
        raise RuntimeError(f"Unexpected feature shape: {sample['feature'].shape}")
    if sample["label"].shape != (POINTS_PER_BLOCK,):
        raise RuntimeError(f"Unexpected label shape: {sample['label'].shape}")
    if not torch.isfinite(sample["feature"]).all():
        raise FloatingPointError("Non-finite training feature")

    val_paths = resolve_paths(args.data_root, args.split_root, "val.txt", limit=1)
    test_paths = resolve_paths(args.data_root, args.split_root, "test.txt", limit=1)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    model = DGCNNSemanticSeg().to(device)
    model.train()
    feature = sample["feature"][:, :256].unsqueeze(0).to(device)
    label = sample["label"][:256].unsqueeze(0).to(device)
    logits = model(feature)
    loss = torch.nn.functional.cross_entropy(logits, label)
    loss.backward()
    if logits.shape != (1, 2, 256) or not torch.isfinite(loss):
        raise RuntimeError(
            f"Model smoke test failed: logits={logits.shape}, loss={loss.item()}"
        )

    report = {
        "status": "ok",
        "official_source": str(official_model),
        "split_counts": split_counts,
        "occupied_train_blocks": dataset.occupied_blocks,
        "virtual_train_blocks": len(dataset),
        "loop": TRAIN_LOOP,
        "block_size_m": BLOCK_SIZE_M,
        "minimum_train_block_points": MIN_TRAIN_BLOCK_POINTS,
        "points_per_block": POINTS_PER_BLOCK,
        "k": K_NEIGHBORS,
        "sample_feature_shape": list(sample["feature"].shape),
        "model_parameters": parameter_count(model),
        "smoke_logits_shape": list(logits.shape),
        "smoke_loss": float(loss.item()),
        "first_val": str(val_paths[0]),
        "first_test": str(test_paths[0]),
        "cuda": torch.cuda.get_device_name(args.gpu),
    }
    output = ROOT / "verification_artifacts" / "setup_report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
