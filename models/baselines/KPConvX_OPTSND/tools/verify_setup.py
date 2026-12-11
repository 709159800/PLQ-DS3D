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
LIBS = ROOT / "libs"
if str(LIBS) not in sys.path:
    sys.path.insert(0, str(LIBS))

from optsnd_kpconvx.constants import EXPECTED_SPLIT_HASHES
from optsnd_kpconvx.data import (
    file_sha256,
    full_resolution_fragments,
    load_points,
    read_split,
)
from optsnd_kpconvx.model import OPTSNDKPConvX


def main():
    config = yaml.safe_load(
        (ROOT / "configs" / "optsnd_kpconvx_l.yaml").read_text(encoding="utf-8")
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
    shifted, fragments, voxel_count = full_resolution_fragments(
        xyz,
        float(config["voxel_size"]),
        point_max=int(config["evaluation"]["point_max"]),
        core_points=int(config["evaluation"]["core_points"]),
    )
    coverage = np.zeros(len(xyz), dtype=np.int32)
    for _, score_indices, _ in fragments:
        coverage[score_indices] += 1
    if coverage.min() < 1:
        raise RuntimeError("Full-resolution fragment coverage failed")
    print(
        f"[OK] Full-resolution coverage: points={len(xyz)}, voxels={voxel_count}, "
        f"fragments={len(fragments)}, min_votes={coverage.min()}"
    )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.device("cuda:0")
    model = OPTSNDKPConvX(
        input_channels=3,
        num_classes=6,
        subsample_size=float(config["voxel_size"]),
        neighbor_limits=tuple(config["model"]["neighbor_limits"]),
        layer_blocks=tuple(config["model"]["layer_blocks"]),
    ).to(device).eval()
    indices = fragments[0][0][:2048]
    with torch.inference_mode():
        logits = model(
            {
                "coord": torch.from_numpy(shifted[indices]).to(device),
                "feat": torch.from_numpy(normals[indices]).to(device),
                "offset": torch.tensor([len(indices)], dtype=torch.long, device=device),
            }
        )
    if logits.shape != (len(indices), 6) or not torch.isfinite(logits).all():
        raise RuntimeError(f"Unexpected model output: {logits.shape}")
    print(
        f"[OK] KPConvX GPU forward: {tuple(logits.shape)}, "
        f"GPU={torch.cuda.get_device_name(0)}"
    )
    print("[OK] KPConvX_OPTSND setup verified")


if __name__ == "__main__":
    main()
