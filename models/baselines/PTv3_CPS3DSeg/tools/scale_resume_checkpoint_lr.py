from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Atomically apply a tagged one-time LR rescale to a training checkpoint."
    )
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--scale", type=float, required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--expected-epoch", type=int, default=None)
    return parser.parse_args()


def scale_values(values: list[float], scale: float) -> list[float]:
    return [float(value) * scale for value in values]


def main() -> None:
    args = parse_args()
    if not 0.0 < args.scale < 1.0:
        raise ValueError("--scale must be in (0, 1)")
    checkpoint_path = args.checkpoint.resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    epoch = int(checkpoint.get("epoch", -1))
    if args.expected_epoch is not None and epoch != args.expected_epoch:
        raise RuntimeError(
            f"Checkpoint epoch mismatch: expected {args.expected_epoch}, found {epoch}"
        )

    configuration = dict(checkpoint.get("configuration", {}))
    applied_tags = list(configuration.get("lr_rescale_tags", []))
    if args.tag in applied_tags:
        print(f"NOOP tag={args.tag} already applied at epoch={epoch}")
        return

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
            scheduler[key] = scale_values(scheduler[key], args.scale)

    applied_tags.append(args.tag)
    configuration["lr_rescale_tags"] = applied_tags
    configuration["last_lr_rescale"] = {
        "tag": args.tag,
        "scale": args.scale,
        "epoch": epoch,
        "before_optimizer_groups": before_groups,
        "after_optimizer_groups": after_groups,
    }
    checkpoint["configuration"] = configuration

    backup = checkpoint_path.with_name(
        f"{checkpoint_path.stem}.before_{args.tag}{checkpoint_path.suffix}"
    )
    if not backup.exists():
        shutil.copy2(checkpoint_path, backup)

    temporary = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    torch.save(checkpoint, temporary)
    os.replace(temporary, checkpoint_path)
    print(f"RESCALED checkpoint={checkpoint_path}")
    print(f"epoch={epoch} scale={args.scale} tag={args.tag}")
    print(f"before={before_groups}")
    print(f"after={after_groups}")
    print(f"backup={backup}")


if __name__ == "__main__":
    main()
