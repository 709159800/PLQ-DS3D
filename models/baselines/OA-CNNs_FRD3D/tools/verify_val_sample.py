from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUMM_CUDA_ARCH_LIST", "12.0")
os.environ.setdefault("CUMM_DISABLE_JIT", "1")
os.environ.setdefault("SPCONV_DISABLE_JIT", "1")

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from frd3d_oacnns.model import OACNNs
from frd3d_eval_core import predict_full_cloud


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--relative", required=True)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "configs" / "frd3d_oacnns_v1m1.yaml").read_text(encoding="utf-8"))
    stats = json.loads((Path(cfg["metadata_root"]) / "luminance_stats.json").read_text(encoding="utf-8"))
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    model = OACNNs(in_channels=1, num_classes=5).to(device).eval()
    path = Path(cfg["data_root"]) / args.relative
    points, probabilities, _, representative, blocks = predict_full_cloud(
        model, path, float(cfg["voxel_size"]), int(cfg["eval_voxel_max"]),
        float(stats["p1"]), float(stats["p99"]), device, cache_cleanup="auto"
    )
    print(
        f"[OK] {args.relative} | raw={len(points):,} | voxels={len(representative):,} | "
        f"blocks={blocks} | probabilities={probabilities.shape}"
    )


if __name__ == "__main__":
    main()
