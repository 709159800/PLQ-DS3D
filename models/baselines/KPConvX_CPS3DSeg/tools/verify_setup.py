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
for path in (ROOT, ROOT / "libs"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from cps3d_kpconvx.constants import CLASS_WEIGHTS, EXPECTED_HASHES
from cps3d_kpconvx.data import (
    augment_xyz,
    file_sha256,
    load_raw_cloud,
    normalize_xyz,
    read_split,
    spatial_crop,
    voxelize_cloud,
)
from cps3d_kpconvx.memory import cleanup_cuda_cache
from cps3d_kpconvx.model import CPS3DKPConvX


def main():
    cfg = yaml.safe_load(
        (ROOT / "configs" / "cps3dseg_kpconvx_l_z.yaml").read_text(
            encoding="utf-8"
        )
    )
    data_root = Path(cfg["data_root"])
    expected_counts = {"train.txt": 910, "val.txt": 195, "test.txt": 195}
    split_sets = {}
    for name, expected_count in expected_counts.items():
        path = data_root / "splits" / name
        actual_hash = file_sha256(path)
        if actual_hash != EXPECTED_HASHES[name]:
            raise RuntimeError(f"SHA256 mismatch: {path}")
        ids = read_split(data_root, name)
        if len(ids) != expected_count:
            raise RuntimeError(f"Count mismatch: {path}")
        split_sets[name] = set(ids)
        print(f"[OK] {name}: {len(ids)}, SHA256 {actual_hash}")
    if (
        split_sets["train.txt"] & split_sets["val.txt"]
        or split_sets["train.txt"] & split_sets["test.txt"]
        or split_sets["val.txt"] & split_sets["test.txt"]
    ):
        raise RuntimeError("Split sample-ID overlap detected")
    print("[OK] Split sample-ID overlap: 0")

    manifest_path = data_root / "metadata" / "manifest.csv"
    if file_sha256(manifest_path) != EXPECTED_HASHES["manifest.csv"]:
        raise RuntimeError("Manifest SHA256 mismatch")
    with manifest_path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    raw_files = list((data_root / "raw").glob("*.npy"))
    if len(rows) != 1300 or len(raw_files) != 1300:
        raise RuntimeError(
            f"Expected 1300 manifest/raw files, got {len(rows)}/{len(raw_files)}"
        )
    print("[OK] Manifest/raw files: 1300/1300")

    max_row = max(rows, key=lambda row: int(row["points"]))
    sample_id = max_row["sample_id"]
    xyz, label = load_raw_cloud(data_root, sample_id)
    coord = normalize_xyz(xyz)
    voxel_coord, feature, voxel_label, inverse = voxelize_cloud(
        coord, label, float(cfg["voxel_size"])
    )
    if (
        len(inverse) != len(xyz)
        or inverse.min() < 0
        or inverse.max() >= len(voxel_coord)
    ):
        raise RuntimeError("Raw-point inverse restoration mapping failed")
    print(
        f"[OK] Max cloud {sample_id}: raw={len(xyz)}, "
        f"voxels={len(voxel_coord)}, restored={len(inverse)}"
    )
    rng = np.random.default_rng(int(cfg["seed"]) + 910)
    voxel_coord = augment_xyz(voxel_coord, rng)
    max_points = int(cfg["training_cloud"]["max_voxel_points"])
    if max_points > 0:
        voxel_coord, voxel_label = spatial_crop(
            voxel_coord,
            voxel_label,
            max_points,
            rng,
            float(cfg["training_cloud"]["defect_center_probability"]),
        )
    feature = voxel_coord[:, 2:3].copy()
    print(f"[OK] Complete train voxel cloud: {len(voxel_coord):,} voxels")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    model = CPS3DKPConvX(
        input_channels=int(cfg["in_channels"]),
        num_classes=int(cfg["num_classes"]),
        subsample_size=float(cfg["voxel_size"]),
        neighbor_limits=tuple(cfg["model"]["neighbor_limits"]),
        layer_blocks=tuple(cfg["model"]["layer_blocks"]),
    ).to(device).train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["optimizer"]["lr"]),
        weight_decay=float(cfg["optimizer"]["weight_decay"]),
    )
    batch = {
        "coord": torch.from_numpy(voxel_coord).to(device),
        "feat": torch.from_numpy(feature).to(device),
        "segment": torch.from_numpy(voxel_label).to(device),
        "offset": torch.tensor(
            [len(voxel_coord)], dtype=torch.long, device=device
        ),
    }
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(batch)
        loss = F.cross_entropy(
            logits,
            batch["segment"],
            weight=torch.tensor(CLASS_WEIGHTS, device=device),
        )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        model.parameters(), float(cfg["optimizer"]["grad_clip"])
    )
    optimizer.step()
    if logits.shape != (len(voxel_coord), 2):
        raise RuntimeError(f"Unexpected output shape: {tuple(logits.shape)}")
    if not torch.isfinite(logits).all() or not torch.isfinite(loss):
        raise RuntimeError("Non-finite max-cloud forward/backward result")
    peak_gib = torch.cuda.max_memory_allocated(device) / 1024**3
    parameters = sum(parameter.numel() for parameter in model.parameters())
    print(
        f"[OK] Official KPConvX-L BF16 train step: parameters={parameters:,}, "
        f"output={tuple(logits.shape)}, loss={loss.item():.6f}"
    )
    print(f"[OK] Max-cloud peak allocated CUDA memory: {peak_gib:.2f} GiB")
    optimizer.zero_grad(set_to_none=True)
    del batch, logits, loss
    cleanup_cuda_cache(device, "verification full cloud", force=True)
    print(f"[OK] GPU: {torch.cuda.get_device_name(device)}")
    print("[OK] KPConvX_CPS3DSeg setup verified")


if __name__ == "__main__":
    main()
