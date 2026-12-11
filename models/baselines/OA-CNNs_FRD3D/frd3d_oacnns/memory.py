from __future__ import annotations

import gc
import time

import torch


def cleanup_cuda_cache(
    device: torch.device,
    label: str,
    mode: str = "auto",
    force: bool = False,
    reserved_threshold: float = 0.65,
    unused_threshold_gib: float = 1.0,
    free_threshold_gib: float = 8.0,
) -> bool:
    """Release only unused CUDA allocator blocks at a safe boundary."""
    if mode == "off" or device.type != "cuda":
        return False
    allocated = torch.cuda.memory_allocated(device)
    reserved = torch.cuda.memory_reserved(device)
    free, total = torch.cuda.mem_get_info(device)
    unused = reserved - allocated
    gib = float(1024**3)
    should_cleanup = (
        force
        or free <= free_threshold_gib * gib
        or reserved >= total * reserved_threshold
        or unused >= unused_threshold_gib * gib
    )
    if not should_cleanup:
        return False
    started = time.perf_counter()
    torch.cuda.synchronize(device)
    gc.collect()
    torch.cuda.empty_cache()
    after_allocated = torch.cuda.memory_allocated(device)
    after_reserved = torch.cuda.memory_reserved(device)
    after_free, _ = torch.cuda.mem_get_info(device)
    reason = "forced" if force else "threshold"
    print(
        f"[FRD3D] CUDA cleanup {label} ({reason}) | "
        f"allocated {allocated / gib:.2f}->{after_allocated / gib:.2f} GiB | "
        f"reserved {reserved / gib:.2f}->{after_reserved / gib:.2f} GiB | "
        f"free {free / gib:.2f}->{after_free / gib:.2f} GiB | "
        f"{time.perf_counter() - started:.2f}s"
    )
    return True
