from __future__ import annotations

from pathlib import Path
import torch


def scan(obj, path=""):
    bad = []
    tensors = 0
    if torch.is_tensor(obj):
        tensors = obj.numel()
        if not torch.isfinite(obj).all():
            bad.append((path, tuple(obj.shape), str(obj.dtype)))
    elif isinstance(obj, dict):
        for key, value in obj.items():
            child = f"{path}.{key}" if path else str(key)
            n, b = scan(value, child)
            tensors += n
            bad.extend(b)
    elif isinstance(obj, (list, tuple)):
        for index, value in enumerate(obj):
            n, b = scan(value, f"{path}[{index}]")
            tensors += n
            bad.extend(b)
    return tensors, bad


def main() -> None:
    root = Path(r"__BASELINES_ROOT__/PTv3_FRD3D")
    run = root / "log" / "frd3d" / "PTv3m1-RPE128-FRD3D-Voxel001-Loop12-P100K-B3A4-Weighted-20260911-131744"
    paths = [run / "checkpoint" / "best_val_miou.pth", run / "checkpoint" / "epoch_0010.pth", run / "checkpoint" / "epoch_0020.pth", run / "checkpoint" / "latest.pth"]
    for checkpoint_path in paths:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        print("\nFILE", checkpoint_path.name, "epoch", checkpoint.get("epoch"))
        print("best", checkpoint.get("best"))
        for name in ("model", "optimizer"):
            count, bad = scan(checkpoint.get(name), name)
            print(name, "numel", count, "bad", len(bad))
            for item in bad[:5]:
                print("  ", item)
        model = checkpoint["model"]
        largest = []
        for key, value in model.items():
            if torch.is_tensor(value) and value.numel() and value.is_floating_point():
                finite = value[torch.isfinite(value)]
                if finite.numel():
                    largest.append((float(finite.abs().max()), key, tuple(value.shape), str(value.dtype)))
        print("largest_model_values")
        for item in sorted(largest, reverse=True)[:10]:
            print("  ", item)
        learned = []
        for key, value in model.items():
            if torch.is_tensor(value) and value.numel() and value.is_floating_point() and not any(token in key for token in ("running_mean", "running_var")):
                finite = value[torch.isfinite(value)]
                if finite.numel():
                    learned.append((float(finite.abs().max()), key, tuple(value.shape)))
        print("largest_learned_values")
        for item in sorted(learned, reverse=True)[:10]:
            print("  ", item)
        opt = checkpoint["optimizer"]
        state = opt.get("state", {}) if isinstance(opt, dict) else {}
        largest_state = []
        for pid, entry in state.items():
            for key, value in entry.items():
                if torch.is_tensor(value) and value.numel() and value.is_floating_point():
                    finite = value[torch.isfinite(value)]
                    if finite.numel():
                        largest_state.append((float(finite.abs().max()), str(pid), key, tuple(value.shape)))
        print("largest_optimizer_values")
        for item in sorted(largest_state, reverse=True)[:10]:
            print("  ", item)


if __name__ == "__main__":
    main()
