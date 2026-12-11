from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ptv3_rsrd.constants import CLASS_WEIGHTS, SPLIT_SHA256, VOXEL_SIZE  # noqa: E402
from ptv3_rsrd.data import (  # noqa: E402
    collate_clouds,
    file_sha256,
    prepare_train_cloud,
    resolve_paths,
)
from ptv3_rsrd.losses import CELovaszLoss  # noqa: E402
from ptv3_rsrd.model import build_ptv3, parameter_count  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root",
        default=str(ROOT / "data" / "rsrd_official90_v1" / "cache"),
    )
    parser.add_argument("--split-root", default=str(ROOT / "data_splits"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--points", type=int, default=4096)
    parser.add_argument("--real-cloud", action="store_true")
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument(
        "--point-max",
        type=int,
        default=100_000,
        help="Maximum real-cloud training points; use 0 for the complete voxel cloud.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    print("[VERIFY] PTv3_RSRD preflight")
    for manifest, expected in SPLIT_SHA256.items():
        path = Path(args.split_root) / manifest
        actual = file_sha256(path)
        if actual.lower() != expected.lower():
            raise RuntimeError(f"Split hash mismatch: {manifest}: {actual}")
        print(f"[OK] {manifest}: {actual}")
    train = resolve_paths(args.data_root, args.split_root, "train.txt")
    val = resolve_paths(args.data_root, args.split_root, "val.txt")
    test = resolve_paths(args.data_root, args.split_root, "test.txt")
    print(f"[OK] split counts train={len(train)} val={len(val)} test={len(test)}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    print(
        f"[OK] CUDA {torch.version.cuda}; GPU={torch.cuda.get_device_name(device)}; "
        f"PyTorch={torch.__version__}"
    )

    model = build_ptv3(num_classes=2, in_channels=3).to(device).train()
    criterion = CELovaszLoss(weight=torch.as_tensor(CLASS_WEIGHTS, device=device))
    if args.real_cloud:
        prepare_started = time.perf_counter()
        sizes = []
        for path in train:
            sizes.append((len(np.load(path, mmap_mode="r")), path))
        selected_paths = [
            item[1]
            for item in sorted(sizes, key=lambda item: item[0], reverse=True)[
                : args.batch_size
            ]
        ]
        point_max = np.iinfo(np.int32).max if args.point_max <= 0 else args.point_max
        samples = [
            prepare_train_cloud(
                path,
                np.random.default_rng(42 + index),
                point_max=point_max,
            )
            for index, path in enumerate(selected_paths)
        ]
        batch = collate_clouds(samples)
        coord = batch["coord"]
        feat = batch["feat"]
        grid_coord = batch["grid_coord"]
        target = batch["label"]
        offset = batch["offset"]
        print(
            f"[VERIFY] real batch={len(samples)}, "
            f"largest raw points={max(sizes)[0]:,}, "
            f"voxel/train points total={len(coord):,}, "
            f"per-cloud={[len(sample['coord']) for sample in samples]}, "
            f"prepare={time.perf_counter() - prepare_started:.2f}s"
        )
    else:
        count = max(int(args.points), 256)
        coord = torch.rand((count, 3), dtype=torch.float32)
        coord[:, :2] *= 9.5
        coord[:, 2] *= 1.4
        coord = coord - coord.mean(0)
        feat = coord.clone()
        grid_coord = torch.floor(coord / VOXEL_SIZE).to(dtype=torch.int32)
        grid_coord -= grid_coord.amin(dim=0, keepdim=True)
        target = torch.randint(0, 2, (count,), dtype=torch.long)
        offset = torch.as_tensor([len(coord)], dtype=torch.int32)
        print(f"[VERIFY] synthetic points={count:,}")

    data = {
        "coord": coord.to(device),
        "grid_coord": grid_coord.to(device),
        "feat": feat.to(device),
        "offset": offset.to(device),
    }
    target = target.to(device)
    torch.cuda.reset_peak_memory_stats(device)
    forward_started = time.perf_counter()
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        logits = model(data)
        loss = criterion(logits, target)
    torch.cuda.synchronize(device)
    forward_seconds = time.perf_counter() - forward_started
    if logits.shape != (len(coord), 2):
        raise RuntimeError(f"Unexpected output shape: {tuple(logits.shape)}")
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Non-finite preflight loss: {loss.item()}")
    backward_started = time.perf_counter()
    loss.backward()
    torch.cuda.synchronize(device)
    backward_seconds = time.perf_counter() - backward_started
    print(
        f"[OK] PT-v3m1-RPE128 forward/backward shape={tuple(logits.shape)} "
        f"loss={loss.item():.4f} parameters={parameter_count(model):,} "
        f"peak={torch.cuda.max_memory_allocated(device)/2**30:.2f} GiB "
        f"forward={forward_seconds:.2f}s backward={backward_seconds:.2f}s"
    )
    print("[VERIFY] PASS")


if __name__ == "__main__":
    main()
