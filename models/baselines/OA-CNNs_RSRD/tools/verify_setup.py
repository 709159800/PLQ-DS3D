from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("CUMM_CUDA_ARCH_LIST", "12.0")
os.environ.setdefault("CUMM_DISABLE_JIT", "1")
os.environ.setdefault("SPCONV_DISABLE_JIT", "1")

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rsrd_oacnns.constants import EXPECTED_HASHES
from rsrd_oacnns.data import (
    align_xyz,
    file_sha256,
    load_cloud,
    read_split,
    voxelize_cloud,
)
from rsrd_oacnns.model import OACNNs


def main():
    cfg = yaml.safe_load(
        (ROOT / "configs" / "rsrd_oacnns_v1m1_z.yaml").read_text(
            encoding="utf-8"
        )
    )
    data_root = Path(cfg["data_root"])
    splits: dict[str, list[str]] = {}
    expected_counts = {"train": 496, "val": 124, "test": 90}
    for split, expected_count in expected_counts.items():
        path = data_root / "splits" / f"{split}.txt"
        actual_hash = file_sha256(path)
        if actual_hash != EXPECTED_HASHES[f"{split}.txt"]:
            raise RuntimeError(f"{split} hash mismatch: {actual_hash}")
        relative_paths = read_split(data_root, f"{split}.txt")
        if len(relative_paths) != expected_count:
            raise RuntimeError(
                f"{split} count {len(relative_paths)} != {expected_count}"
            )
        splits[split] = relative_paths
        print(f"[OK] {split}.txt: {expected_count}, SHA256 {actual_hash}")

    sample_sets = {
        split: {Path(path).stem for path in relative_paths}
        for split, relative_paths in splits.items()
    }
    overlap = (
        len(sample_sets["train"] & sample_sets["val"])
        + len(sample_sets["train"] & sample_sets["test"])
        + len(sample_sets["val"] & sample_sets["test"])
    )
    if overlap:
        raise RuntimeError(f"Split sample overlap: {overlap}")
    print("[OK] Split sample-ID overlap: 0")

    all_paths = sum(splits.values(), [])
    cache_files = list((data_root / "cache").rglob("*.npy"))
    pcd_files = list((data_root / "raw_pcd").rglob("*.pcd"))
    if len(cache_files) != 710 or len(pcd_files) != 710:
        raise RuntimeError(
            f"Cache/PCD counts: {len(cache_files)}/{len(pcd_files)}"
        )
    print("[OK] Cache/PCD files: 710/710")

    largest_path = max(
        all_paths,
        key=lambda relative: (
            data_root / "cache" / relative
        ).stat().st_size,
    )
    xyz, label = load_cloud(data_root, largest_path)
    coord = align_xyz(xyz)
    grid, feature, voxel_label, inverse = voxelize_cloud(
        coord, label, float(cfg["voxel_size"])
    )
    if len(inverse) != len(xyz) or inverse.min() < 0 or inverse.max() >= len(grid):
        raise RuntimeError("Invalid raw-point inverse map")
    restored = voxel_label[inverse]
    if len(restored) != len(xyz):
        raise RuntimeError("Raw-point restoration failed")
    print(
        f"[OK] Max cloud {Path(largest_path).stem}: raw={len(xyz)}, "
        f"voxels={len(grid)}, restored={len(restored)}"
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats()
    model = OACNNs(
        in_channels=int(cfg["in_channels"]),
        num_classes=int(cfg["num_classes"]),
        **cfg["model"],
    ).to(device).train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["optimizer"]["lr"]),
        weight_decay=float(cfg["optimizer"]["weight_decay"]),
    )
    batch = {
        "grid_coord": torch.from_numpy(grid).to(device),
        "feat": torch.from_numpy(feature).to(device),
        "segment": torch.from_numpy(voxel_label).to(device),
        "offset": torch.tensor([len(grid)], dtype=torch.long, device=device),
    }
    logits = model(batch)
    class_weight = torch.tensor(
        cfg["loss"]["weighted_class_weights"],
        dtype=torch.float32,
        device=device,
    )
    loss = F.cross_entropy(
        logits,
        batch["segment"],
        weight=class_weight,
        label_smoothing=0.0,
    )
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        model.parameters(), float(cfg["optimizer"]["grad_clip"])
    )
    optimizer.step()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / (1024**3)
    if logits.shape != (len(grid), 2):
        raise RuntimeError(f"Unexpected output shape: {tuple(logits.shape)}")
    print(
        f"[OK] Max-cloud FP32 optimizer step: output={tuple(logits.shape)}, "
        f"weighted_loss={loss.item():.6f}, peak_allocated={peak:.2f} GiB"
    )
    print(f"[OK] GPU: {torch.cuda.get_device_name(device)}")
    print("[OK] OA-CNNs_RSRD setup verified")


if __name__ == "__main__":
    main()
