from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from optsnd_3dgcn.constants import EXPECTED_SPLIT_HASHES
from optsnd_3dgcn.data import (
    dense_eval_blocks, file_sha256, load_points, read_split,
)
from optsnd_3dgcn.model import GCN3DSemSeg


def main():
    cfg = yaml.safe_load(
        (ROOT / "configs" / "optsnd_3dgcn.yaml").read_text(encoding="utf-8")
    )
    split_root, data_root = Path(cfg["split_root"]), Path(cfg["data_root"])
    counts = {"train.txt": 593, "val.txt": 149, "test_fixed_163.txt": 163}
    for name, count in counts.items():
        path = split_root / name
        rows = read_split(split_root, name)
        assert len(rows) == count and file_sha256(path) == EXPECTED_SPLIT_HASHES[name]
        print(f"[OK] {name}: {count}, SHA256 verified")
    relative = read_split(split_root, "val.txt")[0]
    xyz, _, _ = load_points(data_root / relative)
    blocks, voxels, votes = dense_eval_blocks(
        xyz, float(cfg["voxel_size"]), int(cfg["point_count"]), int(cfg["core_points"])
    )
    covered = np.concatenate([item[1] for item in blocks])
    if len(np.unique(covered)) != len(xyz):
        raise RuntimeError("Complete raw-point coverage failed")
    print(f"[OK] Complete cloud: raw={len(xyz)}, voxels={voxels}, "
          f"blocks={len(blocks)}, votes={votes}")
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats()
    model = GCN3DSemSeg(num_classes=6, **cfg["model"]).to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["optimizer"]["lr"])
    x = torch.from_numpy(np.stack([blocks[0][0]] * int(cfg["batch_size"]))).to(device)
    y = torch.randint(0, 6, x.shape[:2], device=device)
    optimizer.zero_grad(set_to_none=True)
    logits = model(x)
    loss = F.cross_entropy(logits.reshape(-1, 6), y.reshape(-1))
    loss.backward(); optimizer.step(); torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / 1024**3
    print(f"[OK] FP32 optimizer step: output={tuple(logits.shape)}, "
          f"peak={peak:.2f} GiB, parameters={sum(p.numel() for p in model.parameters()):,}")
    print(f"[OK] GPU: {torch.cuda.get_device_name(0)}")


if __name__ == "__main__":
    main()
