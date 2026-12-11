from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cps3d_3dgcn.constants import EXPECTED_SPLIT_COUNTS
from cps3d_3dgcn.data import dense_eval_blocks, load_cloud, normalize_xyz, read_split
from cps3d_3dgcn.model import GCN3DSemSeg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--skip-gpu", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "configs" / "cps3dseg_3dgcn.yaml").read_text(encoding="utf-8"))
    data_root, split_root = Path(cfg["data_root"]), Path(cfg["split_root"])
    for name, count in EXPECTED_SPLIT_COUNTS.items():
        values = read_split(split_root, name)
        missing = [sample for sample in values if not (data_root / "raw" / f"{sample}.npy").is_file()]
        if missing:
            raise FileNotFoundError(missing[:3])
        print(f"[OK] {name}: {count}, hash and files verified")
    sample = read_split(split_root, "val.txt")[0]
    xyz, _ = load_cloud(data_root, sample)
    blocks, voxels, votes = dense_eval_blocks(
        normalize_xyz(xyz), cfg["voxel_size"], cfg["point_count"], cfg["core_points"]
    )
    covered = np.concatenate([block[1] for block in blocks])
    if len(np.unique(covered)) != len(xyz):
        raise RuntimeError("Complete original-point coverage failed")
    print(
        f"[OK] Dense coverage: raw={len(xyz)}, covered_votes={len(covered)}, "
        f"voxels={voxels}, votes={votes}, blocks={len(blocks)}"
    )
    if args.skip_gpu:
        print("[SKIP] GPU smoke test")
        return
    device = torch.device(f"cuda:{args.gpu}")
    model = GCN3DSemSeg(num_classes=2, **cfg["model"]).to(device).train()
    torch.cuda.reset_peak_memory_stats(device)
    inputs = torch.from_numpy(np.stack([blocks[0][0]] * cfg["batch_size"])).to(device)
    target = torch.randint(0, 2, inputs.shape[:2], device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["optimizer"]["lr"])
    logits = model(inputs)
    loss = F.cross_entropy(logits.reshape(-1, 2), target.reshape(-1))
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()
    print(f"[OK] GPU FP32 step: {tuple(logits.shape)}, peak={torch.cuda.max_memory_allocated(device)/1024**3:.2f} GiB")


if __name__ == "__main__":
    main()
