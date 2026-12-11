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

from cps3d_oacnns.constants import EXPECTED_HASHES
from cps3d_oacnns.data import (
    CPS3DTrainDataset,
    file_sha256,
    sparse_collate,
)
from cps3d_oacnns.evaluation import (
    evaluate_split,
    serializable_metrics,
)
from cps3d_oacnns.metrics import confusion, confusion_metrics
from cps3d_oacnns.model import OACNNs


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=str(ROOT / "configs" / "cps3dseg_oacnns_v1m1_z.yaml"),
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
    epoch: int,
    best: dict,
    metrics: dict,
    cfg: dict,
    use_class_weight: bool,
    timing: dict,
    include_training_state: bool,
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
        "input": {
            "grid_coord": "normalized XYZ / 0.0025",
            "feat": "mean normalized z per voxel",
            "in_channels": 1,
        },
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


def load_resume(
    path: Path,
    model,
    optimizer,
    scheduler,
    use_class_weight: bool,
    expected_protocol: str,
):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    checkpoint_protocol = checkpoint.get("config", {}).get("training_protocol")
    if checkpoint_protocol != expected_protocol:
        raise RuntimeError(
            "Checkpoint training protocol does not match this run: "
            f"{checkpoint_protocol!r} != {expected_protocol!r}"
        )
    if bool(checkpoint.get("use_class_weight", True)) != use_class_weight:
        raise RuntimeError("Resume checkpoint class-weight mode does not match command")
    model.load_state_dict(
        {
            key.removeprefix("module."): value
            for key, value in checkpoint["model"].items()
        },
        strict=True,
    )
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    rng = checkpoint.get("rng_state")
    if rng:
        random.setstate(rng["python"])
        np.random.set_state(rng["numpy"])
        torch.set_rng_state(rng["torch"])
        torch.cuda.set_rng_state_all(rng["cuda"])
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
    epochs = [int(row["epoch"]) for row in rows]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, [float(row["loss"]) for row in rows])
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("weighted CE loss")
    axes[0].grid(alpha=0.25)
    for key, label in (
        ("train_miou_voxel", "train voxel mIoU"),
        ("val_miou_raw", "val raw-point mIoU"),
        ("val_iou_defect_raw", "val raw-point defect IoU"),
        ("val_ap_defect_raw", "val raw-point defect AP"),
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
    protocol_files = {
        "train.txt": data_root / "splits" / "train.txt",
        "val.txt": data_root / "splits" / "val.txt",
        "test.txt": data_root / "splits" / "test.txt",
        "manifest.csv": data_root / "metadata" / "manifest.csv",
    }
    for name, path in protocol_files.items():
        if not path.is_file() or file_sha256(path) != EXPECTED_HASHES[name]:
            raise RuntimeError(f"Protocol file is missing or changed: {path}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for SpConv OA-CNNs")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    set_seed(int(cfg["seed"]))
    weighted = (
        bool(cfg["loss"].get("default_use_class_weight", True))
        if args.use_class_weight is None
        else bool(args.use_class_weight)
    )

    if args.resume:
        resume_path = Path(args.resume).resolve()
        run_dir = resume_path.parent.parent
    else:
        resume_path = None
        suffix = args.run_name or datetime.now().strftime("%Y%m%d-%H%M%S")
        variant_name = "Weighted" if weighted else "Unweighted"
        run_dir = (
            Path(cfg["output_root"])
            / f"OACNNs-v1m1-Z-{variant_name}-OneCycle100-{suffix}"
        )
    checkpoint_dir = run_dir / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, run_dir / config_path.name)
    (run_dir / "resolved_config.json").write_text(
        json.dumps({**cfg, "use_class_weight": weighted}, indent=2) + "\n",
        encoding="utf-8",
    )

    train_dataset = CPS3DTrainDataset(
        data_root=data_root,
        voxel_size=float(cfg["voxel_size"]),
        seed=int(cfg["seed"]),
        limit=args.train_limit,
    )
    optimizer_updates_per_epoch = len(train_dataset)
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
    class_weight = (
        torch.tensor(
            cfg["loss"]["weighted_class_weights"],
            dtype=torch.float32,
            device=device,
        )
        if weighted
        else None
    )
    label_smoothing = float(
        cfg["loss"]["weighted_label_smoothing"]
        if weighted
        else cfg["loss"]["baseline_label_smoothing"]
    )
    start_epoch = 1
    resume_checkpoint = None
    best = {"val_miou": float("-inf"), "val_iou_defect": float("-inf")}
    if resume_path is not None:
        resume_checkpoint = load_resume(
            resume_path,
            model,
            optimizer,
            scheduler,
            weighted,
            str(cfg["training_protocol"]),
        )
        start_epoch = int(resume_checkpoint["epoch"]) + 1
        best.update(resume_checkpoint.get("best", {}))

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    val_count = args.val_limit if args.val_limit > 0 else 195
    print(f"[CPS3D] Run: {run_dir}")
    print(
        f"[CPS3D] Model: OACNNs-v1m1-Z | parameters: {parameter_count:,} "
        f"| variant: {'weighted' if weighted else 'unweighted'}"
    )
    print(
        "[CPS3D] Input: normalized XYZ -> grid_coord / 0.0025; "
        "mean normalized z -> feat (1 channel)"
    )
    print(
        f"[CPS3D] Loss: class_weight="
        f"{None if class_weight is None else class_weight.tolist()}, "
        f"label_smoothing={label_smoothing}"
    )
    print(
        f"[CPS3D] Optimizer: AdamW lr={cfg['optimizer']['lr']} "
        f"weight_decay={cfg['optimizer']['weight_decay']} | "
        f"OneCycleLR steps={total_optimizer_steps}, "
        f"pct_start={cfg['scheduler']['pct_start']}"
    )
    print("[CPS3D] Precision: BF16 AMP | batch size=1 full cloud")
    print(
        f"[CPS3D] Split: train={len(train_dataset)}, val={val_count}, "
        "fixed test=195 (not run during training)"
    )

    metrics_csv = run_dir / "training_metrics.csv"
    tracked_training_seconds, tracked_epochs = restore_timing_state(
        resume_checkpoint, metrics_csv
    )
    total_epochs = int(cfg["epochs"])
    for epoch in range(start_epoch, total_epochs + 1):
        epoch_start = time.perf_counter()
        train_dataset.set_epoch(epoch)
        epoch_generator = torch.Generator().manual_seed(int(cfg["seed"]) + epoch)
        train_loader = DataLoader(
            train_dataset,
            batch_size=1,
            shuffle=True,
            num_workers=0,
            collate_fn=sparse_collate,
            pin_memory=True,
            drop_last=False,
            generator=epoch_generator,
        )
        train_start = time.perf_counter()
        model.train()
        running_loss = 0.0
        train_hist = np.zeros((2, 2), dtype=np.int64)
        progress = tqdm(
            train_loader,
            desc=f"Train Epoch [{epoch}/{total_epochs}]",
            dynamic_ncols=True,
        )
        for step, batch in enumerate(progress, start=1):
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=True
            ):
                logits = model(batch)
                loss = F.cross_entropy(
                    logits,
                    batch["segment"],
                    weight=class_weight,
                    label_smoothing=label_smoothing,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(cfg["optimizer"]["grad_clip"])
            )
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())
            prediction = logits.detach().argmax(dim=1).cpu().numpy()
            train_hist += confusion(
                prediction, batch["segment"].detach().cpu().numpy()
            )
            progress.set_postfix(loss=f"{running_loss / step:.4f}")
        train_metrics = confusion_metrics(train_hist)
        train_seconds = time.perf_counter() - train_start

        val_start = time.perf_counter()
        val_metrics = evaluate_split(
            model=model,
            data_root=data_root,
            split_file=cfg["validation"]["split_file"],
            voxel_size=float(cfg["voxel_size"]),
            device=device,
            description="Val full original points",
            limit=args.val_limit,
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
            "train_miou_voxel": train_metrics["miou"],
            "val_miou_raw": val_metrics["miou"],
            "val_iou_background_raw": val_metrics["iou_background"],
            "val_iou_defect_raw": val_metrics["iou_defect"],
            "val_precision_defect_raw": val_metrics["precision_defect"],
            "val_recall_defect_raw": val_metrics["recall_defect"],
            "val_f1_defect_raw": val_metrics["f1_defect"],
            "val_ap_defect_raw": val_metrics["ap_defect"],
            "seconds": epoch_seconds,
            "val_gt_ratio_background": val_gt_ratios[0],
            "val_gt_ratio_defect": val_gt_ratios[1],
            "val_pred_ratio_background": val_pred_ratios[0],
            "val_pred_ratio_defect": val_pred_ratios[1],
        }
        append_metrics(metrics_csv, row)
        print(
            f"[CPS3D] Epoch {epoch:03d} loss {row['loss']:.4f} "
            f"train_voxel_mIoU {row['train_miou_voxel']:.2f} "
            f"val_raw_mIoU {row['val_miou_raw']:.2f} "
            f"val_defect_IoU {row['val_iou_defect_raw']:.2f} "
            f"val_defect_F1 {row['val_f1_defect_raw']:.2f} "
            f"val_defect_AP {row['val_ap_defect_raw']:.2f} "
            f"time {epoch_seconds / 60.0:.1f} min"
        )
        print(
            f"[CPS3D] Val GT ratio: Background {val_gt_ratios[0]:.2f} | "
            f"Defect {val_gt_ratios[1]:.2f}"
        )
        print(
            f"[CPS3D] Val Pred ratio: Background {val_pred_ratios[0]:.2f} | "
            f"Defect {val_pred_ratios[1]:.2f}"
        )
        print(
            f"[CPS3D] Epoch {epoch}/{total_epochs} timing | "
            f"train {format_duration(train_seconds)} | "
            f"val {format_duration(val_seconds)} | "
            f"epoch_total {format_duration(epoch_seconds)} | "
            f"avg_epoch {format_duration(average_epoch_seconds)} | "
            f"ETA {format_duration(eta_seconds)}"
        )

        candidates = {
            "val_miou": ("miou", "best_val_miou.pth"),
            "val_iou_defect": ("iou_defect", "best_val_iou_defect.pth"),
        }
        for best_name, (metric_name, filename) in candidates.items():
            if val_metrics[metric_name] > best[best_name]:
                best[best_name] = float(val_metrics[metric_name])
                save_checkpoint(
                    checkpoint_dir / filename,
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    best,
                    val_metrics,
                    cfg,
                    weighted,
                    timing_state,
                    include_training_state=False,
                )
                print(f"[CPS3D] Saved {filename}: {best[best_name]:.4f}")
        save_checkpoint(
            checkpoint_dir / "latest.pth",
            model,
            optimizer,
            scheduler,
            epoch,
            best,
            val_metrics,
            cfg,
            weighted,
            timing_state,
            include_training_state=True,
        )
        plot_curves(metrics_csv, run_dir / "training_curves.png")

    print(f"[CPS3D] Training complete: {run_dir}")
    print("[CPS3D] Test was not run automatically. Select a Val checkpoint first.")


if __name__ == "__main__":
    main()
