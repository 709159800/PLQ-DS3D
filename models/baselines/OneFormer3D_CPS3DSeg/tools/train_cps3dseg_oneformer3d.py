from __future__ import annotations

import argparse
import json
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

from oneformer3d_cps3dseg import (  # noqa: E402
    CPS3DSegDataset,
    OneFormer3DSemantic,
    list_collate,
    semantic_mask_loss,
)
from oneformer3d_cps3dseg.engine import (  # noqa: E402
    evaluate,
    format_duration,
    load_pretrained_backbone,
    metrics_from_confusion,
    print_metrics,
    save_training_curves,
    set_seed,
    update_confusion,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=str(
            PROJECT_ROOT / "configs" / "cps3dseg_oneformer3d_semantic.json"
        ),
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
    train_set = CPS3DSegDataset(
        config["data_root"],
        resolve_manifest(config["train_manifest"]),
        training=True,
        seed=int(config["seed"]),
    )
    val_set = CPS3DSegDataset(
        config["data_root"],
        resolve_manifest(config["val_manifest"]),
        training=False,
        seed=int(config["seed"]),
    )
    model = OneFormer3DSemantic(
        num_classes=int(config["num_classes"]),
        voxel_size=float(config["voxel_size"]),
        in_channels=int(config["in_channels"]),
        num_channels=int(config["num_channels"]),
        min_spatial_shape=int(config["min_spatial_shape"]),
    ).to(device)
    class_weights = None
    if config["class_weight_enabled"]:
        class_weights = torch.tensor(
            config["class_weights"], device=device, dtype=torch.float32
        )

    if args.preflight:
        preload = load_pretrained_backbone(model, Path(config["pretrained"]))
        sizes = [
            (np.load(path, mmap_mode="r", allow_pickle=False).shape[0], index)
            for index, path in enumerate(train_set.files)
        ]
        indices = [
            index
            for _, index in sorted(sizes, reverse=True)[: int(config["batch_size"])]
        ]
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
            loss = semantic_mask_loss(outputs, class_weights=class_weights)
        loss.backward()
        print(
            f"[PREFLIGHT] pretrained={preload} precision={config['precision']} "
            f"batch={len(batch)} raw_points={[len(x['points']) for x in batch]} "
            f"voxels={outputs['voxel_counts']} loss={loss.item():.4f} "
            f"peak_allocated={torch.cuda.max_memory_allocated(device) / 1024**3:.2f} GiB "
            f"peak_reserved={torch.cuda.max_memory_reserved(device) / 1024**3:.2f} GiB"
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
            / "cps3dseg"
            / f"OneFormer3D-Semantic{config['epochs']}-{weight_tag}-{stamp}"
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
    best = {"miou": -1.0, "defect_iou": -1.0, "map": -1.0}
    if checkpoint is not None:
        model.load_state_dict(checkpoint["model"], strict=True)
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best.update(checkpoint.get("best", {}))
        print(f"[CPS3D] Resumed: {resume_path} -> epoch {start_epoch}")
    else:
        preload = load_pretrained_backbone(model, Path(config["pretrained"]))
        if preload["loaded"] != 273:
            raise RuntimeError(f"Unexpected pretrained-backbone load result: {preload}")
        print(f"[CPS3D] Pretrained backbone: {preload}")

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
    print(f"[CPS3D] Run: {run_dir}")
    print("[CPS3D] Model: official OneFormer3D S3DIS semantic-query adaptation")
    print(f"[CPS3D] Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(
        "[CPS3D] Input: sparse_coord=normalized XYZ/0.0025, "
        "feature=centered normalized XYZ (3 channels)"
    )
    print(
        f"[CPS3D] Split: train={len(train_set)}, val={len(val_set)}, "
        "fixed test=195 (not run during training)"
    )
    print(
        f"[CPS3D] Epochs={config['epochs']} val_interval={config['val_interval']} "
        f"batch={config['batch_size']} updates/epoch={len(train_loader)} "
        f"precision={config['precision']} "
        f"class_weight={config['class_weights'] if config['class_weight_enabled'] else None}"
    )

    amp = config["precision"] in {"bf16", "fp16"}
    amp_dtype = torch.bfloat16 if config["precision"] == "bf16" else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=config["precision"] == "fp16")
    epoch_durations = []

    for epoch in range(start_epoch, int(config["epochs"]) + 1):
        epoch_start = time.perf_counter()
        train_set.set_epoch(epoch)
        model.train()
        running_loss = 0.0
        train_confusion = np.zeros((2, 2), dtype=np.int64)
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
            for logits, target in zip(outputs["masks"], outputs["voxel_labels"]):
                prediction = logits.detach().argmax(0).cpu().numpy()
                update_confusion(
                    train_confusion, target.detach().cpu().numpy(), prediction
                )
            progress.set_postfix(loss=f"{running_loss / step:.4f}")
        train_duration = time.perf_counter() - epoch_start
        train_metrics = metrics_from_confusion(train_confusion)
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
            print_metrics(f"[CPS3D] Epoch {epoch:03d}", metrics)
            for key, filename in [
                ("miou", "best_val_miou.pth"),
                ("defect_iou", "best_val_defect_iou.pth"),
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
                    print(f"[CPS3D] Saved {filename}: {metrics[key]:.4f}")

        epoch_duration = time.perf_counter() - epoch_start
        epoch_durations.append(epoch_duration)
        eta = np.mean(epoch_durations) * (int(config["epochs"]) - epoch)
        print(
            f"[CPS3D] Epoch {epoch}/{config['epochs']} "
            f"train_mIoU {train_metrics['miou']:.2f} "
            f"train_defect_IoU {train_metrics['defect_iou']:.2f} timing | "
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
        interval = int(config["stage_checkpoint_interval"])
        if epoch % interval == 0:
            save_checkpoint(
                run_dir / "checkpoint" / f"epoch_{epoch:04d}.pth",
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
                        "train_metrics": train_metrics,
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
