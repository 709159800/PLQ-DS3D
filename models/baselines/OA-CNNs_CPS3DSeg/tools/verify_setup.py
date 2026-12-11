from __future__ import annotations

import csv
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

from cps3d_oacnns.constants import EXPECTED_HASHES
from cps3d_oacnns.data import (
    augment_xyz,
    file_sha256,
    load_raw_cloud,
    normalize_xyz,
    read_split,
    voxelize_cloud,
)
from cps3d_oacnns.model import OACNNs


def main():
    cfg = yaml.safe_load(
        (ROOT / "configs" / "cps3dseg_oacnns_v1m1_z.yaml").read_text(
            encoding="utf-8"
        )
    )
    data_root = Path(cfg["data_root"])
    expected_counts = {"train.txt": 910, "val.txt": 195, "test.txt": 195}
    split_sets = {}
    for name, count in expected_counts.items():
        path = data_root / "splits" / name
        actual_hash = file_sha256(path)
        if actual_hash != EXPECTED_HASHES[name]:
            raise RuntimeError(f"Hash mismatch: {path}")
        sample_ids = read_split(data_root, name)
        if len(sample_ids) != count:
            raise RuntimeError(f"Count mismatch: {path}")
        split_sets[name] = set(sample_ids)
        print(f"[OK] {name}: {count}, SHA256 {actual_hash}")
    if (
        split_sets["train.txt"] & split_sets["val.txt"]
        or split_sets["train.txt"] & split_sets["test.txt"]
        or split_sets["val.txt"] & split_sets["test.txt"]
    ):
        raise RuntimeError("Split sample-ID overlap detected")
    print("[OK] Split sample-ID overlap: 0")

    manifest_path = data_root / "metadata" / "manifest.csv"
    if file_sha256(manifest_path) != EXPECTED_HASHES["manifest.csv"]:
        raise RuntimeError("Manifest hash mismatch")
    with manifest_path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1300:
        raise RuntimeError(f"Manifest count mismatch: {len(rows)}")
    raw_files = list((data_root / "raw").glob("*.npy"))
    if len(raw_files) != 1300:
        raise RuntimeError(f"Raw file count mismatch: {len(raw_files)}")
    print("[OK] Manifest/raw files: 1300/1300")

    max_row = max(rows, key=lambda row: int(row["points"]))
    sample_id = max_row["sample_id"]
    xyz, label = load_raw_cloud(data_root, sample_id)
    coord = normalize_xyz(xyz)
    augmented_coord = augment_xyz(
        coord, np.random.default_rng(int(cfg["seed"]))
    )
    grid, feature, voxel_label, inverse = voxelize_cloud(
        augmented_coord, label, float(cfg["voxel_size"])
    )
    if len(inverse) != len(xyz) or inverse.min() < 0 or inverse.max() >= len(grid):
        raise RuntimeError("Raw-point inverse restoration mapping failed")
    if not np.array_equal(voxel_label[inverse] >= 0, np.ones(len(xyz), dtype=bool)):
        raise RuntimeError("Raw-point coverage failed")
    print(
        f"[OK] Max cloud {sample_id}: raw={len(xyz)}, augmented_voxels={len(grid)}, "
        f"restored={len(inverse)}"
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.device("cuda:0")
    torch.cuda.init()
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
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(batch)
        loss = F.cross_entropy(
            logits,
            batch["segment"],
            weight=torch.tensor(
                cfg["loss"]["weighted_class_weights"],
                dtype=torch.float32,
                device=device,
            ),
            label_smoothing=float(cfg["loss"]["weighted_label_smoothing"]),
        )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        model.parameters(), float(cfg["optimizer"]["grad_clip"])
    )
    optimizer.step()
    torch.cuda.synchronize()
    if logits.shape != (len(grid), 2) or not torch.isfinite(logits).all():
        raise RuntimeError(f"Unexpected model output: {logits.shape}")
    peak_gib = torch.cuda.max_memory_allocated() / 1024**3
    print(
        f"[OK] Max-cloud BF16 optimizer step: output={tuple(logits.shape)}, "
        f"loss={loss.item():.6f}, peak_allocated={peak_gib:.2f} GiB"
    )
    print(f"[OK] GPU: {torch.cuda.get_device_name(0)}")
    print("[OK] OA-CNNs_CPS3DSeg setup verified")


if __name__ == "__main__":
    main()
