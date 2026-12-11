from __future__ import annotations

import argparse
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from oneformer3d_optsnd import (  # noqa: E402
    OPTSNDDataset,
    OneFormer3DSemantic,
    list_collate,
    semantic_mask_loss,
)
from oneformer3d_optsnd.engine import (  # noqa: E402
    evaluate,
    format_duration,
    load_pretrained_backbone,
    print_metrics,
    save_training_curves,
    set_seed,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "configs" / "optsnd_oneformer3d_semantic.json"),
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--precision", choices=["fp32", "bf16", "fp16"])
    parser.add_argument("--resume", default="")
    parser.add_argument("--use-class-weight", action="store_true")
    parser.add_argument("--no-class-weight", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    return parser.parse_args()


def resolve_manifest(value: str) -> str:
    path = Path(value)
    return str(path if path.is_absolute() else PROJECT_ROOT / path)


def save_checkpoint(path, model, optimizer, scheduler, epoch, best, run_dir, config):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "best": best,
            "run_dir": str(run_dir),
            "config": config,
        },
        path,
    )


def main():
    args = parse_args()
    if args.use_class_weight and args.no_class_weight:
        raise ValueError("Class-weight switches are mutually exclusive.")
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.workers is not None:
        config["workers"] = args.workers
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if args.precision is not None:
        config["precision"] = args.precision
    if args.use_class_weight:
        config["class_weight_enabled"] = True
    if args.no_class_weight:
        config["class_weight_enabled"] = False
    set_seed(int(config["seed"]))
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")

    train_set = OPTSNDDataset(
        config["data_root"],
        resolve_manifest(config["train_manifest"]),
        training=True,
        seed=int(config["seed"]),
    )
    val_set = OPTSNDDataset(
        config["data_root"],
        resolve_manifest(config["val_manifest"]),
        training=False,
        seed=int(config["seed"]),
    )
    model = OneFormer3DSemantic(
        num_classes=int(config["num_classes"]),
        voxel_size=float(config["voxel_size_mm"]),
        num_channels=int(config["num_channels"]),
        min_spatial_shape=int(config["min_spatial_shape"]),
    ).to(device)

    if args.preflight:
        sizes = []
        for index, path in enumerate(train_set.files):
            sizes.append((np.load(path, allow_pickle=False)["points"].shape[0], index))
        indices = [index for _, index in sorted(sizes, reverse=True)[: config["batch_size"]]]
        batch = [train_set[index] for index in indices]
        moved = [
            {
                **sample,
                "points": sample["points"].to(device),
                "labels": sample["labels"].to(device),
            }
            for sample in batch
        ]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        model.train()
        amp = config["precision"] in {"bf16", "fp16"}
        dtype = torch.bfloat16 if config["precision"] == "bf16" else torch.float16
        with torch.autocast("cuda", enabled=amp, dtype=dtype):
            outputs = model(moved)
            loss = semantic_mask_loss(outputs)
        loss.backward()
        peak = torch.cuda.max_memory_allocated(device) / 1024**3
        reserved = torch.cuda.max_memory_reserved(device) / 1024**3
        print(
            f"[PREFLIGHT] precision={config['precision']} batch={len(batch)} "
            f"raw_points={[len(sample['points']) for sample in batch]} "
            f"voxels={outputs['voxel_counts']} loss={loss.item():.4f} "
            f"peak_allocated={peak:.2f} GiB peak_reserved={reserved:.2f} GiB"
        )
        return

    resume_path = Path(args.resume) if args.resume else None
    checkpoint = None
    if resume_path:
        checkpoint = torch.load(resume_path, map_location="cpu", weights_only=False)
        run_dir = Path(checkpoint["run_dir"])
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        weight_tag = "Weighted" if config["class_weight_enabled"] else "Unweighted"
        run_dir = (
            PROJECT_ROOT
            / "log"
            / "optsnd"
            / f"OneFormer3D-Semantic200-{weight_tag}-{stamp}"
        )
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "config.json").write_text(
            json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: max(
            0.0, 1.0 - epoch / float(config["epochs"])
        )
        ** float(config["scheduler_power"]),
    )
    start_epoch = 1
    best = {
        "miou": -1.0,
        "defect_miou": -1.0,
        "pit_stain_miou": -1.0,
        "map": -1.0,
    }
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best.update(checkpoint.get("best", {}))
        print(f"[OPTSND] Resumed: {resume_path} -> epoch {start_epoch}")
    else:
        preload = load_pretrained_backbone(model, Path(config["pretrained"]))
        print(f"[OPTSND] Pretrained backbone: {preload}")

    train_loader = DataLoader(
        train_set,
        batch_size=int(config["batch_size"]),
        shuffle=True,
        num_workers=int(config["workers"]),
        persistent_workers=False,
        pin_memory=True,
        drop_last=False,
        collate_fn=list_collate,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
        collate_fn=list_collate,
    )
    parameters = sum(parameter.numel() for parameter in model.parameters())
    print(f"[OPTSND] Run: {run_dir}")
    print(f"[OPTSND] Model: OneFormer3D official S3DIS semantic-query adaptation")
    print(f"[OPTSND] Parameters: {parameters:,}")
    print(
        "[OPTSND] Input: sparse_coord=XYZ/0.05mm, "
        "feature=[nx,ny,nz,centered XYZ]"
    )
    print(
        f"[OPTSND] Split: train={len(train_set)}, val={len(val_set)}, "
        "fixed test=163 (not run during training)"
    )
    print(
        f"[OPTSND] Epochs={config['epochs']} val_interval={config['val_interval']} "
        f"batch={config['batch_size']} precision={config['precision']} "
        f"class_weight={config['class_weights'] if config['class_weight_enabled'] else None}"
    )
    class_weights = None
    if config["class_weight_enabled"]:
        class_weights = torch.tensor(
            config["class_weights"], device=device, dtype=torch.float32
        )
    amp = config["precision"] in {"bf16", "fp16"}
    amp_dtype = torch.bfloat16 if config["precision"] == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=config["precision"] == "fp16")
    epoch_durations = []

    for epoch in range(start_epoch, int(config["epochs"]) + 1):
        epoch_start = time.perf_counter()
        train_start = epoch_start
        train_set.set_epoch(epoch)
        model.train()
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        progress = tqdm(
            train_loader,
            desc=f"Train Epoch [{epoch}/{config['epochs']}]",
            dynamic_ncols=True,
        )
        for step, batch in enumerate(progress, start=1):
            moved = [
                {
                    **sample,
                    "points": sample["points"].to(device, non_blocking=True),
                    "labels": sample["labels"].to(device, non_blocking=True),
                }
                for sample in batch
            ]
            with torch.autocast("cuda", enabled=amp, dtype=amp_dtype):
                outputs = model(moved)
                loss = semantic_mask_loss(outputs, class_weights=class_weights)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            running_loss += float(loss.detach().cpu())
            progress.set_postfix(loss=f"{running_loss / step:.4f}")
        train_duration = time.perf_counter() - train_start
        scheduler.step()

        val_duration = 0.0
        metrics = None
        should_validate = (
            epoch % int(config["val_interval"]) == 0
            or epoch == int(config["epochs"])
        )
        if should_validate:
            val_start = time.perf_counter()
            metrics = evaluate(
                model,
                val_loader,
                device,
                config["precision"],
                collect_ap=True,
                description="Val complete raw point clouds",
            )
            val_duration = time.perf_counter() - val_start
            print_metrics(f"[OPTSND] Epoch {epoch:03d}", metrics)
            for key, filename in [
                ("miou", "best_val_miou.pth"),
                ("defect_miou", "best_val_defect_miou.pth"),
                ("pit_stain_miou", "best_val_pit_stain_miou.pth"),
                ("map", "best_val_map.pth"),
            ]:
                if metrics[key] > best[key]:
                    best[key] = metrics[key]
                    save_checkpoint(
                        run_dir / "checkpoint" / filename,
                        model,
                        optimizer,
                        scheduler,
                        epoch,
                        best,
                        run_dir,
                        config,
                    )
                    print(f"[OPTSND] Saved {filename}: {metrics[key]:.4f}")

        epoch_duration = time.perf_counter() - epoch_start
        epoch_durations.append(epoch_duration)
        remaining = int(config["epochs"]) - epoch
        eta = np.mean(epoch_durations) * remaining
        print(
            f"[OPTSND] Epoch {epoch}/{config['epochs']} timing | "
            f"train {format_duration(train_duration)} | "
            f"val {format_duration(val_duration)} | "
            f"epoch_total {format_duration(epoch_duration)} | "
            f"avg_epoch {format_duration(float(np.mean(epoch_durations)))} | "
            f"ETA {format_duration(float(eta))}"
        )
        save_checkpoint(
            run_dir / "checkpoint" / "latest.pth",
            model,
            optimizer,
            scheduler,
            epoch,
            best,
            run_dir,
            config,
        )
        history_path = run_dir / "history.jsonl"
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "epoch": epoch,
                        "train_loss": running_loss / max(len(train_loader), 1),
                        "lr": optimizer.param_groups[0]["lr"],
                        "metrics": metrics,
                        "train_seconds": train_duration,
                        "val_seconds": val_duration,
                        "epoch_seconds": epoch_duration,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
        if should_validate:
            save_training_curves(history_path, run_dir / "training_curves.png")


if __name__ == "__main__":
    main()
