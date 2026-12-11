from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
import time
from datetime import datetime
from functools import partial
from pathlib import Path

os.environ.setdefault("CUMM_CUDA_ARCH_LIST", "12.0")
os.environ.setdefault("CUMM_DISABLE_JIT", "1")
os.environ.setdefault("SPCONV_DISABLE_JIT", "1")

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from optsnd_oacnns.constants import CLASSES, EXPECTED_SPLIT_HASHES
from optsnd_oacnns.data import OPTSNDTrainDataset, file_sha256, sparse_collate
from optsnd_oacnns.evaluation import (
    evaluate_paths,
    rows_from_split,
    serializable_metrics,
)
from optsnd_oacnns.metrics import confusion, confusion_metrics
from optsnd_oacnns.model import OACNNs


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", default=str(ROOT / "configs" / "optsnd_oacnns_v1m1.yaml")
    )
    weight_group = parser.add_mutually_exclusive_group()
    weight_group.add_argument(
        "--use-class-weight", dest="use_class_weight", action="store_true"
    )
    weight_group.add_argument(
        "--no-class-weight", dest="use_class_weight", action="store_false"
    )
    parser.set_defaults(use_class_weight=None)
    parser.add_argument("--resume", default="")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=0, help="Smoke-test override")
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--run-name", default="")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = False


def format_duration(seconds: float) -> str:
    seconds = max(0, int(round(float(seconds))))
    days, seconds = divmod(seconds, 24 * 60 * 60)
    hours, seconds = divmod(seconds, 60 * 60)
    minutes, seconds = divmod(seconds, 60)
    if days:
        return f"{days}d {hours:02d}:{minutes:02d}:{seconds:02d}"
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def restore_timing_state(checkpoint: dict | None, csv_path: Path) -> tuple[float, int]:
    if checkpoint is not None:
        timing = checkpoint.get("timing", {})
        tracked_epochs = int(timing.get("tracked_epochs", 0))
        if tracked_epochs > 0:
            return (
                float(timing.get("tracked_training_seconds", 0.0)),
                tracked_epochs,
            )
    if csv_path.is_file():
        with csv_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        seconds = [
            float(row["seconds"])
            for row in rows
            if row.get("seconds") not in (None, "")
        ]
        return float(sum(seconds)), len(seconds)
    return 0.0, 0


def move_batch(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True)
        for key, value in batch.items()
    }


def save_checkpoint(
    path: Path,
    model,
    optimizer,
    scheduler,
    scaler,
    epoch: int,
    best: dict,
    metrics: dict,
    cfg: dict,
    use_class_weight: bool,
    timing: dict,
    include_training_state: bool = True,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "model": model.state_dict(),
        "best": best,
        "metrics": serializable_metrics(metrics),
        "config": cfg,
        "use_class_weight": use_class_weight,
        "timing": timing,
        "scaler": scaler.state_dict(),
    }
    if include_training_state:
        payload.update(
            {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all(),
            },
            }
        )
    torch.save(payload, path)


def load_checkpoint(
    path: Path,
    model,
    optimizer=None,
    scheduler=None,
    scaler=None,
    expected_protocol: str | None = None,
):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    checkpoint_protocol = checkpoint.get("config", {}).get("training_protocol")
    if expected_protocol and checkpoint_protocol != expected_protocol:
        raise RuntimeError(
            "Checkpoint training protocol does not match this run: "
            f"{checkpoint_protocol!r} != {expected_protocol!r}. "
            "Old cosine/unweighted checkpoints cannot exactly resume the "
            "current OneCycle protocol."
        )
    if optimizer is not None or scheduler is not None or scaler is not None:
        missing = [
            key
            for key in ("optimizer", "scheduler", "scaler")
            if key not in checkpoint
        ]
        if missing:
            raise RuntimeError(
                f"Checkpoint is weights-only and cannot exactly resume: {missing}"
            )
    state = checkpoint.get("model", checkpoint)
    model.load_state_dict(
        {key.removeprefix("module."): value for key, value in state.items()},
        strict=True,
    )
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])
    if scaler is not None and "scaler" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler"])
    rng_state = checkpoint.get("rng_state")
    if rng_state:
        random.setstate(rng_state["python"])
        np.random.set_state(rng_state["numpy"])
        torch.set_rng_state(rng_state["torch"])
        torch.cuda.set_rng_state_all(rng_state["cuda"])
    return checkpoint


def append_metrics(path: Path, row: dict) -> None:
    exists = path.is_file()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def plot_curves(csv_path: Path, output_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        return
    epochs = [int(row["epoch"]) for row in rows]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, [float(row["loss"]) for row in rows], label="train loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].grid(alpha=0.25)
    for key, label in (
        ("train_miou", "train mIoU"),
        ("val_miou", "val mIoU"),
        ("val_defect_miou", "val defect mIoU"),
        ("val_pit_stain_miou", "val Pit/Stain mIoU"),
    ):
        axes[1].plot(epochs, [float(row[key]) for row in rows], label=label)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("percent")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main():
    args = parse_args()
    config_path = Path(args.config).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if args.epochs > 0:
        cfg["epochs"] = args.epochs
    data_root = Path(cfg["data_root"])
    split_root = Path(cfg["split_root"])
    for name, expected in EXPECTED_SPLIT_HASHES.items():
        path = split_root / name
        if not path.is_file() or file_sha256(path) != expected:
            raise RuntimeError(f"Fixed protocol split is missing or changed: {path}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the official SpConv OA-CNNs")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    set_seed(int(cfg["seed"]))

    if args.use_class_weight:
        raise ValueError(
            "The official-logic protocol uses unweighted CrossEntropyLoss. "
            "Remove --use-class-weight."
        )
    weighted = False
    model_name = "OACNNs-v1m1-XYZNormal-Official500"
    if args.resume:
        resume_path = Path(args.resume).resolve()
        run_dir = resume_path.parent.parent
    else:
        suffix = args.run_name or datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = Path(cfg["output_root"]) / f"{model_name}-{suffix}"
        resume_path = None
    checkpoint_dir = run_dir / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, run_dir / config_path.name)
    (run_dir / "resolved_config.json").write_text(
        json.dumps(
            {
                **cfg,
                "resolved_model_name": model_name,
                "use_class_weight": weighted,
                "input_semantics": {
                    "grid_coord": "voxelized XYZ at 0.02",
                    "feat": "centered x, y, z, nx, ny, nz",
                    "in_channels": 6,
                },
                "oacnns_compatibility": (
                    "official architecture; native PyTorch equivalents for "
                    "torch_geometric voxel_grid/scatter"
                ),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    train_dataset = OPTSNDTrainDataset(
        data_root=data_root,
        split_root=split_root,
        voxel_size=float(cfg["voxel_size"]),
        sample_rate=float(cfg["train_sample_rate"]),
        voxel_max=int(cfg["train_voxel_max"]),
        loop=int(cfg["train_loop"]),
        seed=int(cfg["seed"]),
        augmentation_cfg=dict(cfg["augmentation"]),
        limit=args.train_limit,
    )
    loader_generator = torch.Generator().manual_seed(int(cfg["seed"]))
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(cfg["batch_size"]),
        shuffle=True,
        num_workers=int(cfg["num_workers"]),
        collate_fn=partial(sparse_collate, mix_prob=float(cfg["mix_prob"])),
        pin_memory=True,
        drop_last=True,
        persistent_workers=False,
        generator=loader_generator,
    )
    val_rows = rows_from_split(
        data_root,
        split_root,
        cfg["validation"]["split_file"],
        limit=args.val_limit,
    )
    accumulation_steps = int(cfg.get("gradient_accumulation", 1))
    if accumulation_steps < 1:
        raise ValueError("gradient_accumulation must be at least 1")
    optimizer_updates_per_epoch = (
        len(train_loader) + accumulation_steps - 1
    ) // accumulation_steps
    total_optimizer_steps = optimizer_updates_per_epoch * int(cfg["epochs"])

    model = OACNNs(
        in_channels=int(cfg["in_channels"]),
        num_classes=int(cfg["num_classes"]),
        **cfg["model"],
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["optimizer"]["lr"]),
        weight_decay=float(cfg["optimizer"]["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=float(cfg["scheduler"]["max_lr"]),
        total_steps=total_optimizer_steps,
        pct_start=float(cfg["scheduler"]["pct_start"]),
        anneal_strategy=str(cfg["scheduler"]["anneal_strategy"]),
        div_factor=float(cfg["scheduler"]["div_factor"]),
        final_div_factor=float(cfg["scheduler"]["final_div_factor"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    class_weight = None
    label_smoothing = float(cfg["loss"]["label_smoothing"])

    start_epoch = 1
    resume_checkpoint = None
    best = {
        "val_miou": float("-inf"),
        "val_defect_miou": float("-inf"),
        "val_pit_stain_miou": float("-inf"),
        "val_map": float("-inf"),
    }
    if resume_path is not None:
        resume_checkpoint = load_checkpoint(
            resume_path,
            model,
            optimizer,
            scheduler,
            scaler,
            expected_protocol=str(cfg["training_protocol"]),
        )
        if bool(resume_checkpoint.get("use_class_weight", weighted)) != weighted:
            raise RuntimeError("Resume checkpoint class-weight mode does not match command")
        start_epoch = int(resume_checkpoint["epoch"]) + 1
        best.update(resume_checkpoint.get("best", {}))

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    amp_dtype_name = str(cfg.get("amp_dtype", "float16")).lower()
    if amp_dtype_name != "float16":
        raise ValueError("The official-logic protocol requires amp_dtype=float16")
    amp_dtype = torch.float16
    print(f"[OPTSND] Run: {run_dir}")
    print(f"[OPTSND] Model: {model_name} | parameters: {parameter_count:,}")
    print(
        f"[OPTSND] Input: grid_coord=XYZ/0.02, "
        "feat=centered XYZ + normal XYZ (6 channels)"
    )
    print(
        f"[OPTSND] Precision: FP16 AMP + GradScaler | "
        f"physical batch={cfg['batch_size']} | "
        f"gradient accumulation={accumulation_steps} | "
        f"effective batch={int(cfg['batch_size']) * accumulation_steps}"
    )
    print(
        f"[OPTSND] Evaluation precision: "
        f"Val={cfg['validation'].get('amp_dtype', 'float32')}, "
        f"Test={cfg['test'].get('amp_dtype', 'float32')}"
    )
    print(
        f"[OPTSND] Loss: class_weight="
        f"{None if class_weight is None else class_weight.tolist()}, "
        f"label_smoothing={label_smoothing}"
    )
    print(
        f"[OPTSND] Optimizer: AdamW lr={cfg['optimizer']['lr']} "
        f"weight_decay={cfg['optimizer']['weight_decay']} | "
        f"OneCycleLR steps={total_optimizer_steps}, "
        f"pct_start={cfg['scheduler']['pct_start']}"
    )
    print(
        f"[OPTSND] Official data logic: voxel={cfg['voxel_size']}, "
        f"sample_rate={cfg['train_sample_rate']}, "
        f"point_max={cfg['train_voxel_max']}, loop={cfg['train_loop']}, "
        f"mix_prob={cfg['mix_prob']}"
    )
    print(
        f"[OPTSND] Split: train={len(train_dataset.paths)}, val={len(val_rows)}, "
        "test=163 (not run during training)"
    )

    metrics_csv = run_dir / "training_metrics.csv"
    tracked_training_seconds, tracked_epochs = restore_timing_state(
        resume_checkpoint, metrics_csv
    )
    total_epochs = int(cfg["epochs"])
    for epoch in range(start_epoch, total_epochs + 1):
        epoch_start = time.perf_counter()
        train_dataset.set_epoch(epoch)
        train_start = time.perf_counter()
        model.train()
        running_loss = 0.0
        optimizer_updates = 0
        train_hist = np.zeros((6, 6), dtype=np.int64)
        optimizer.zero_grad(set_to_none=True)
        progress = tqdm(
            train_loader,
            desc=f"Train Epoch [{epoch}/{total_epochs}]",
            dynamic_ncols=True,
        )
        for step, batch in enumerate(progress, start=1):
            batch = move_batch(batch, device)
            with torch.autocast(
                device_type="cuda", dtype=amp_dtype, enabled=True
            ):
                logits = model(batch)
                loss = F.cross_entropy(
                    logits,
                    batch["segment"],
                    weight=class_weight,
                    label_smoothing=label_smoothing,
                )
            if not torch.isfinite(logits).all():
                nonfinite_count = int((~torch.isfinite(logits)).sum().item())
                raise FloatingPointError(
                    "Non-finite training logits detected at "
                    f"epoch={epoch}, batch={step}/{len(train_loader)}, "
                    f"nonfinite_values={nonfinite_count}."
                )
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    "Non-finite training loss detected at "
                    f"epoch={epoch}, batch={step}/{len(train_loader)}: "
                    f"{loss.item()!r}"
                )
            group_start = ((step - 1) // accumulation_steps) * accumulation_steps
            group_size = min(
                accumulation_steps, len(train_loader) - group_start
            )
            scaler.scale(loss / group_size).backward()
            if step % accumulation_steps == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(cfg["optimizer"]["grad_clip"])
                )
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                optimizer_stepped = scaler.get_scale() >= old_scale
                if optimizer_stepped:
                    scheduler.step()
                    optimizer_updates += 1
                optimizer.zero_grad(set_to_none=True)
            running_loss += float(loss.item())
            prediction = logits.detach().argmax(dim=1).cpu().numpy()
            train_hist += confusion(
                prediction, batch["segment"].detach().cpu().numpy()
            )
            progress.set_postfix(loss=f"{running_loss / step:.4f}")
        train_metrics = confusion_metrics(train_hist)
        train_seconds = time.perf_counter() - train_start

        val_start = time.perf_counter()
        val_metrics = evaluate_paths(
            model=model,
            data_root=data_root,
            rows=val_rows,
            voxel_size=float(cfg["voxel_size"]),
            device=device,
            description="Val full point clouds",
            max_votes=0,
            amp_dtype=str(cfg["validation"].get("amp_dtype", "float32")),
        )
        val_hist = np.asarray(val_metrics["hist"], dtype=np.float64)
        val_point_count = max(float(val_hist.sum()), 1.0)
        val_gt_ratios = val_hist.sum(axis=1) / val_point_count * 100.0
        val_pred_ratios = val_hist.sum(axis=0) / val_point_count * 100.0
        val_seconds = time.perf_counter() - val_start
        epoch_seconds = time.perf_counter() - epoch_start
        tracked_training_seconds += epoch_seconds
        tracked_epochs += 1
        average_epoch_seconds = tracked_training_seconds / tracked_epochs
        remaining_epochs = max(0, total_epochs - epoch)
        eta_seconds = average_epoch_seconds * remaining_epochs
        timing_state = {
            "tracked_training_seconds": tracked_training_seconds,
            "tracked_epochs": tracked_epochs,
        }
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "loss": running_loss / max(len(train_loader), 1),
            "optimizer_updates": optimizer_updates,
            "train_miou": train_metrics["miou"],
            "val_miou": val_metrics["miou"],
            "val_defect_miou": val_metrics["defect_miou"],
            "val_pit_stain_miou": val_metrics["pit_stain_miou"],
            "val_map": val_metrics["map"],
            "val_defect_map": val_metrics["defect_map"],
            "val_pit_stain_map": val_metrics["pit_stain_map"],
            "seconds": epoch_seconds,
        }
        for class_index, class_name in enumerate(CLASSES):
            row[f"val_gt_ratio_{class_name}"] = val_gt_ratios[class_index]
            row[f"val_pred_ratio_{class_name}"] = val_pred_ratios[class_index]
        append_metrics(metrics_csv, row)
        print(
            f"[OPTSND] Epoch {epoch:03d} loss {row['loss']:.4f} "
            f"train_mIoU {row['train_miou']:.2f} val_mIoU {row['val_miou']:.2f} "
            f"val_defect_mIoU {row['val_defect_miou']:.2f} "
            f"val_PitStain_mIoU {row['val_pit_stain_miou']:.2f} "
            f"val_mAP {row['val_map']:.2f} time {epoch_seconds / 60:.1f} min"
        )
        print(
            "[OPTSND] Val IoU per class:",
            np.array2string(val_metrics["ious"], precision=2),
        )
        print(
            "[OPTSND] Val AP per class:",
            np.array2string(val_metrics["aps"], precision=2),
        )
        print(
            f"[OPTSND] Val mAP/defect-mAP/PitStain-mAP: "
            f"{val_metrics['map']:.2f} {val_metrics['defect_map']:.2f} "
            f"{val_metrics['pit_stain_map']:.2f}"
        )
        print(
            "[OPTSND] Val GT ratio per class:",
            np.array2string(val_gt_ratios, precision=2),
        )
        print(
            "[OPTSND] Val Pred ratio per class:",
            np.array2string(val_pred_ratios, precision=2),
        )
        print(
            f"[OPTSND] Epoch {epoch}/{total_epochs} timing | "
            f"train {format_duration(train_seconds)} | "
            f"val {format_duration(val_seconds)} | "
            f"epoch_total {format_duration(epoch_seconds)} | "
            f"avg_epoch {format_duration(average_epoch_seconds)} | "
            f"ETA {format_duration(eta_seconds)}"
        )
        save_checkpoint(
            checkpoint_dir / "latest.pth",
            model,
            optimizer,
            scheduler,
            scaler,
            epoch,
            best,
            val_metrics,
            cfg,
            weighted,
            timing_state,
        )
        candidates = {
            "val_miou": ("miou", "best_val_miou.pth"),
            "val_defect_miou": ("defect_miou", "best_val_defect_miou.pth"),
            "val_pit_stain_miou": (
                "pit_stain_miou",
                "best_val_pit_stain_miou.pth",
            ),
            "val_map": ("map", "best_val_map.pth"),
        }
        for best_name, (metric_name, filename) in candidates.items():
            if val_metrics[metric_name] > best[best_name]:
                best[best_name] = float(val_metrics[metric_name])
                save_checkpoint(
                    checkpoint_dir / filename,
                    model,
                    optimizer,
                    scheduler,
                    scaler,
                    epoch,
                    best,
                    val_metrics,
                    cfg,
                    weighted,
                    timing_state,
                    include_training_state=False,
                )
                print(f"[OPTSND] Saved {filename}: {best[best_name]:.4f}")
        # Rewrite latest after best-score updates so resume preserves them.
        save_checkpoint(
            checkpoint_dir / "latest.pth",
            model,
            optimizer,
            scheduler,
            scaler,
            epoch,
            best,
            val_metrics,
            cfg,
            weighted,
            timing_state,
        )
        plot_curves(metrics_csv, run_dir / "training_curves.png")

    print(f"[OPTSND] Training complete: {run_dir}")
    print("[OPTSND] Test was not run automatically. Select a Val checkpoint first.")


if __name__ == "__main__":
    main()
