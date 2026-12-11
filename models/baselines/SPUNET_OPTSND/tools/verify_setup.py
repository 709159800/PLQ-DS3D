from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("CUMM_CUDA_ARCH_LIST", "12.0")
os.environ.setdefault("CUMM_DISABLE_JIT", "1")
os.environ.setdefault("SPCONV_DISABLE_JIT", "1")

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from optsnd_spunet.constants import EXPECTED_SPLIT_HASHES
from optsnd_spunet.data import (
    file_sha256,
    full_resolution_fragments,
    load_points,
    read_split,
)
from optsnd_spunet.model import SpUNetBase


def main():
    config = yaml.safe_load(
        (ROOT / "configs" / "optsnd_spunet_v1m1.yaml").read_text(encoding="utf-8")
    )
    data_root = Path(config["data_root"])
    split_root = Path(config["split_root"])
    expected_counts = {"train.txt": 593, "val.txt": 149, "test_fixed_163.txt": 163}
    for name, expected_count in expected_counts.items():
        path = split_root / name
        actual_hash = file_sha256(path)
        if actual_hash != EXPECTED_SPLIT_HASHES[name]:
            raise RuntimeError(f"Split hash mismatch: {path}")
        relatives = read_split(split_root, name)
        if len(relatives) != expected_count:
            raise RuntimeError(f"Split count mismatch: {path}")
        missing = [relative for relative in relatives if not (data_root / relative).is_file()]
        if missing:
            raise FileNotFoundError(f"Missing data: {missing[:3]}")
        print(f"[OK] {name}: {len(relatives)} files, SHA256 {actual_hash}")

    sample = data_root / read_split(split_root, "val.txt")[0]
    xyz, normals, target = load_points(sample)
    grid, fragments, voxel_count = full_resolution_fragments(
        xyz, float(config["voxel_size"])
    )
    coverage = np.zeros(len(xyz), dtype=np.int32)
    for indices in fragments:
        coverage[indices] += 1
    if coverage.min() < 1:
        raise RuntimeError("Full-resolution fragment coverage failed")
    print(
        f"[OK] Full-resolution coverage: points={len(xyz)}, voxels={voxel_count}, "
        f"fragments={len(fragments)}, min_votes={coverage.min()}"
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.device("cuda:0")
    model = SpUNetBase(in_channels=3, num_classes=6).to(device).eval()
    indices = fragments[0]
    if len(indices) > 12000:
        indices = indices[:12000]
    fragment_grid = grid[indices].copy()
    fragment_grid -= fragment_grid.min(axis=0, keepdims=True)
    with torch.inference_mode():
        logits = model(
            {
                "grid_coord": torch.from_numpy(fragment_grid).to(device),
                "feat": torch.from_numpy(normals[indices]).to(device),
                "offset": torch.tensor([len(indices)], dtype=torch.long, device=device),
            }
        )
    if logits.shape != (len(indices), 6) or not torch.isfinite(logits).all():
        raise RuntimeError(f"Unexpected model output: {logits.shape}")
    print(
        f"[OK] SpUNet GPU forward: {tuple(logits.shape)}, "
        f"GPU={torch.cuda.get_device_name(0)}"
    )
    print("[OK] SPUNET_OPTSND setup verified")


if __name__ == "__main__":
    main()
