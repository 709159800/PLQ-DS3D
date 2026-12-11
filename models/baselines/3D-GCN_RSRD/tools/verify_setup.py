from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rsrd_3dgcn.constants import EXPECTED_SPLIT_COUNTS
from rsrd_3dgcn.data import align_xyz, load_cloud, read_split
from rsrd_3dgcn.evaluation import read_pcd_rgb
from rsrd_3dgcn.model import GCN3DSemSeg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--skip-gpu", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load((ROOT / "configs" / "rsrd_3dgcn.yaml").read_text(encoding="utf-8"))
    data_root, split_root = Path(cfg["data_root"]), Path(cfg["split_root"])
    all_paths = []
    for name, count in EXPECTED_SPLIT_COUNTS.items():
        paths = read_split(split_root, name)
        missing = [path for path in paths if not (data_root / "cache" / path).is_file()]
        if missing:
            raise FileNotFoundError(missing[:3])
        source_root = Path(cfg["source_pcd_root"])
        missing_pcd = [
            path
            for path in paths
            if not (
                source_root
                / ("test" if path.startswith("test/") else "train")
                / f"{Path(path).stem}.pcd"
            ).is_file()
        ]
        if missing_pcd:
            raise FileNotFoundError(f"Missing source PCD: {missing_pcd[:3]}")
        all_paths.extend(paths)
        print(f"[OK] {name}: {count}, hash, cache and source PCD verified")
    if len({Path(path).stem for path in all_paths}) != 710:
        raise RuntimeError("Expected 710 unique samples")
    test_path = read_split(split_root, "test.txt")[0]
    xyz, _ = load_cloud(data_root, test_path)
    pcd = Path(cfg["source_pcd_root"]) / "test" / f"{Path(test_path).stem}.pcd"
    rgb = read_pcd_rgb(pcd, len(xyz))
    print(f"[OK] Source PCD RGB/order: {pcd.name}, points={len(rgb)}")
    largest = max(
        all_paths,
        key=lambda path: (data_root / "cache" / path).stat().st_size,
    )
    xyz, target = load_cloud(data_root, largest)
    print(f"[OK] Largest cache candidate: {largest}, points={len(xyz)}")
    if args.skip_gpu:
        print("[SKIP] Largest-cloud GPU smoke test")
        return
    device = torch.device(f"cuda:{args.gpu}")
    model = GCN3DSemSeg(num_classes=2, **cfg["model"]).to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["optimizer"]["lr"])
    torch.cuda.reset_peak_memory_stats(device)
    inputs = torch.from_numpy(align_xyz(xyz)).unsqueeze(0).to(device)
    labels = torch.from_numpy(target).unsqueeze(0).to(device)
    logits = model(inputs)
    loss = F.cross_entropy(logits.reshape(-1, 2), labels.reshape(-1))
    loss.backward()
    optimizer.step()
    torch.cuda.synchronize()
    print(f"[OK] Largest full-cloud FP32 step: {tuple(logits.shape)}, peak={torch.cuda.max_memory_allocated(device)/1024**3:.2f} GiB")


if __name__ == "__main__":
    main()
