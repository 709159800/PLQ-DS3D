from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create an atomic, LR-rescaled rollback checkpoint."
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--expected-epoch", type=int, required=True)
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--best-val-miou", type=float, required=True)
    parser.add_argument("--best-val-defect-iou", type=float, required=True)
    parser.add_argument("--best-val-map", type=float, required=True)
    parser.add_argument("--best-val-defect-f1", type=float, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 < args.scale < 1.0:
        raise ValueError("--scale must be in (0, 1)")

    source = args.source.resolve()
    destination = args.destination.resolve()
    checkpoint = torch.load(source, map_location="cpu", weights_only=False)
    epoch = int(checkpoint.get("epoch", -1))
    if epoch != args.expected_epoch:
        raise RuntimeError(
            f"Rollback source epoch mismatch: expected {args.expected_epoch}, found {epoch}"
        )

    before_groups: list[dict[str, float | None]] = []
    after_groups: list[dict[str, float | None]] = []
    for group in checkpoint["optimizer"]["param_groups"]:
        before_groups.append(
            {key: group.get(key) for key in ("lr", "initial_lr", "max_lr", "min_lr")}
        )
        for key in ("lr", "initial_lr", "max_lr", "min_lr"):
            if key in group:
                group[key] = float(group[key]) * args.scale
        after_groups.append(
            {key: group.get(key) for key in ("lr", "initial_lr", "max_lr", "min_lr")}
        )

    scheduler = checkpoint.get("scheduler", {})
    for key in ("base_lrs", "_last_lr"):
        if key in scheduler:
            scheduler[key] = [float(value) * args.scale for value in scheduler[key]]

    checkpoint["best"] = {
        "val_miou": args.best_val_miou,
        "val_defect_iou": args.best_val_defect_iou,
        "val_map": args.best_val_map,
        "val_defect_f1": args.best_val_defect_f1,
    }
    configuration = dict(checkpoint.get("configuration", {}))
    configuration["stable_rollback"] = {
        "tag": args.tag,
        "source": str(source),
        "source_epoch": epoch,
        "lr_scale": args.scale,
        "before_optimizer_groups": before_groups,
        "after_optimizer_groups": after_groups,
    }
    checkpoint["configuration"] = configuration

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    os.replace(temporary, destination)
    print(f"ROLLBACK_READY source={source}")
    print(f"destination={destination} epoch={epoch} scale={args.scale}")
    print(f"before={before_groups}")
    print(f"after={after_groups}")
    print(f"best={checkpoint['best']}")


if __name__ == "__main__":
    main()
