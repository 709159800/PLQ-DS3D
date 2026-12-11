from __future__ import annotations

import argparse
import time
from pathlib import Path

from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser(description="Sequentially warm the FRD3D train cache")
    parser.add_argument(
        "--cache-root",
        default=r"__BASELINES_ROOT__/PointNeXt_FRD3D/cache/train_voxel001_v1",
    )
    parser.add_argument("--chunk-mib", type=int, default=16)
    args = parser.parse_args()
    root = Path(args.cache_root)
    marker = root / "cache_complete.json"
    if not marker.is_file():
        raise FileNotFoundError(f"Incomplete train cache: {marker}")
    paths = sorted(root.rglob("*.npy"))
    if len(paths) != 707:
        raise RuntimeError(f"Expected 707 cached arrays, found {len(paths)}")
    total = sum(path.stat().st_size for path in paths)
    chunk_size = max(args.chunk_mib, 1) * 1024 * 1024
    started = time.perf_counter()
    with tqdm(total=total, unit="B", unit_scale=True, desc="FRD3D train cache warmup", dynamic_ncols=True) as progress:
        for path in paths:
            with path.open("rb", buffering=0) as stream:
                while True:
                    block = stream.read(chunk_size)
                    if not block:
                        break
                    progress.update(len(block))
    elapsed = time.perf_counter() - started
    gib = total / (1024 ** 3)
    print(
        f"[FRD3D] Cache warmup complete: {len(paths)} files, {gib:.2f} GiB, "
        f"{elapsed:.1f}s, {gib * 1024 / max(elapsed, 1e-9):.1f} MiB/s"
    )


if __name__ == "__main__":
    main()
