from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rsrd_3dgcn.constants import EXPECTED_SPLIT_HASHES
from rsrd_3dgcn.data import RSRDTrainDataset, file_sha256, full_cloud_collate
from rsrd_3dgcn.evaluation import evaluate_rows, rows_from_split, serializable_metrics
from rsrd_3dgcn.metrics import confusion, confusion_metrics
from rsrd_3dgcn.model import GCN3DSemSeg


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "rsrd_3dgcn.yaml"))
    parser.add_argument("--use-class-weight", action="store_true")
    parser.add_argument("--resume", default="")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--stop-after-epoch", type=int, default=0)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--run-name", default="")
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def duration(seconds: float) -> str:
    value = max(0, int(round(seconds)))
    days, value = divmod(value, 86400)
    hours, value = divmod(value, 3600)
    minutes, seconds = divmod(value, 60)
    return (
        f"{days}d {hours:02d}:{minutes:02d}:{seconds:02d}"
        if days else f"{hours:02d}:{minutes:02d}:{seconds:02d}"
    )


def save_checkpoint(
    path, model, optimizer, scheduler, epoch, best, metrics, cfg,
    weighted, timing, include_training_state=True
):
    payload = {
        "epoch": epoch,
        "model": model.state_dict(),
        "best": best,
        "metrics": serializable_metrics(metrics),
        "config": cfg,
        "use_class_weight": weighted,
        "timing": timing,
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
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(path, model, optimizer, scheduler):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(
        {key.removeprefix("module."): value for key, value in checkpoint["model"].items()},
        strict=True,
    )
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["scheduler"])
    state = checkpoint.get("rng_state")
    if state:
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        torch.cuda.set_rng_state_all(state["cuda"])
    return checkpoint


def append_csv(path: Path, row: dict):
    exists = path.is_file()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def plot_curves(csv_path: Path, output_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    epochs = [int(row["epoch"]) for row in rows]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, [float(row["loss"]) for row in rows])
    axes[0].set_title("Train loss")
    for key, label in (
        ("train_miou", "Train mIoU"),
        ("val_miou", "Val mIoU"),
        ("val_iou_defect", "Val defect IoU"),
    ):
        axes[1].plot(epochs, [float(row[key]) for row in rows], label=label)
    axes[1].legend()
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.set_xlabel("Epoch")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main():
    args = parse_args()
    config_path = Path(args.config).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if args.epochs:
        cfg["epochs"] = args.epochs
    data_root, split_root = Path(cfg["data_root"]), Path(cfg["split_root"])
    for name, expected in EXPECTED_SPLIT_HASHES.items():
        if file_sha256(split_root / name) != expected:
            raise RuntimeError(f"Frozen split mismatch: {split_root / name}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    set_seed(int(cfg["seed"]))

    weighted = bool(args.use_class_weight)
    model_name = "3D-GCN-XYZ-Weighted" if weighted else "3D-GCN-XYZ"
    resume_path = Path(args.resume).resolve() if args.resume else None
    if resume_path:
        run_dir = resume_path.parent.parent
    else:
        suffix = args.run_name or datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = Path(cfg["output_root"]) / f"{model_name}-{suffix}"
    checkpoint_dir = run_dir / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, run_dir / config_path.name)
    (run_dir / "resolved_config.json").write_text(
        json.dumps(
            {
                **cfg,
                "resolved_model_name": model_name,
                "use_class_weight": weighted,
                "input": "aligned complete variable-length XYZ",
                "rgb_used": False,
                "normals_used": False,
                "test_during_training": False,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    train_dataset = RSRDTrainDataset(
        data_root, split_root, cfg["seed"], args.train_limit
    )
    val_rows = rows_from_split(split_root, cfg["validation"]["split_file"], args.val_limit)
    model = GCN3DSemSeg(num_classes=2, **cfg["model"]).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg["optimizer"]["lr"],
        weight_decay=cfg["optimizer"]["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=cfg["scheduler"]["step_size"],
        gamma=cfg["scheduler"]["gamma"]
    )
    if weighted:
        class_weight = torch.tensor(cfg["loss"]["weighted_class_weights"], device=device)
        label_smoothing = cfg["loss"]["weighted_label_smoothing"]
    else:
        class_weight = None
        label_smoothing = cfg["loss"]["default_label_smoothing"]

    best = {"val_miou": float("-inf"), "val_iou_defect": float("-inf")}
    start_epoch, tracked_seconds, tracked_epochs = 1, 0.0, 0
    if resume_path:
        checkpoint = load_checkpoint(resume_path, model, optimizer, scheduler)
        if bool(checkpoint.get("use_class_weight", False)) != weighted:
            raise RuntimeError("Resume checkpoint class-weight mode does not match command")
        start_epoch = int(checkpoint["epoch"]) + 1
        best.update(checkpoint.get("best", {}))
        timing = checkpoint.get("timing", {})
        tracked_seconds = float(timing.get("tracked_training_seconds", 0))
        tracked_epochs = int(timing.get("tracked_epochs", 0))

    print(f"[RSRD] Run: {run_dir}")
    print(f"[RSRD] Model: {model_name} | parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("[RSRD] Input: aligned complete variable-length XYZ; RGB/normals excluded")
    print(f"[RSRD] Split: train={len(train_dataset)}, val={len(val_rows)}, fixed test=90 (not run)")
    print(f"[RSRD] Loss: class_weight={None if class_weight is None else cfg['loss']['weighted_class_weights']}, label_smoothing={label_smoothing}")

    metrics_csv = run_dir / "training_metrics.csv"
    total_epochs = int(cfg["epochs"])
    final_epoch = min(total_epochs, args.stop_after_epoch) if args.stop_after_epoch else total_epochs
    accumulation = int(cfg["gradient_accumulation"])
    for epoch in range(start_epoch, final_epoch + 1):
        epoch_start = time.perf_counter()
        train_dataset.set_epoch(epoch)
        generator = torch.Generator().manual_seed(int(cfg["seed"]) + epoch)
        loader = DataLoader(
            train_dataset, batch_size=1, shuffle=True,
            num_workers=cfg["num_workers"], collate_fn=full_cloud_collate,
            pin_memory=True, generator=generator
        )
        model.train()
        train_start = time.perf_counter()
        running_loss = 0.0
        hist = np.zeros((2, 2), dtype=np.int64)
        optimizer.zero_grad(set_to_none=True)
        progress = tqdm(loader, desc=f"Train Epoch [{epoch}/{total_epochs}]", dynamic_ncols=True)
        for step, batch in enumerate(progress, 1):
            xyz = batch["xyz"].to(device, non_blocking=True)
            target = batch["segment"].to(device, non_blocking=True)
            logits = model(xyz)
            raw_loss = F.cross_entropy(
                logits.reshape(-1, 2), target.reshape(-1),
                weight=class_weight, label_smoothing=label_smoothing
            )
            (raw_loss / accumulation).backward()
            if step % accumulation == 0 or step == len(loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["optimizer"]["grad_clip"])
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            running_loss += float(raw_loss.item())
            hist += confusion(
                logits.detach().argmax(2).cpu().numpy().reshape(-1),
                target.detach().cpu().numpy().reshape(-1)
            )
            progress.set_postfix(loss=f"{running_loss / step:.4f}")
        scheduler.step()
        train_seconds = time.perf_counter() - train_start
        train_metrics = confusion_metrics(hist)

        val_start = time.perf_counter()
        val_metrics = evaluate_rows(
            model, data_root, Path(cfg["source_pcd_root"]), val_rows,
            device, "Val complete point clouds"
        )
        val_seconds = time.perf_counter() - val_start
        epoch_seconds = time.perf_counter() - epoch_start
        tracked_seconds += epoch_seconds
        tracked_epochs += 1
        average = tracked_seconds / tracked_epochs
        timing = {
            "tracked_training_seconds": tracked_seconds,
            "tracked_epochs": tracked_epochs,
        }
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "loss": running_loss / max(len(loader), 1),
            "train_miou": train_metrics["miou"],
            "val_miou": val_metrics["miou"],
            "val_iou_background": val_metrics["iou_background"],
            "val_iou_defect": val_metrics["iou_defect"],
            "val_f1_defect": val_metrics["f1_defect"],
            "val_ap_defect": val_metrics["ap_defect"],
            "val_gt_background_pct": (
                float(val_metrics["hist"][0].sum())
                / max(float(val_metrics["hist"].sum()), 1.0) * 100.0
            ),
            "val_gt_defect_pct": (
                float(val_metrics["hist"][1].sum())
                / max(float(val_metrics["hist"].sum()), 1.0) * 100.0
            ),
            "val_pred_background_pct": (
                float(val_metrics["hist"][:, 0].sum())
                / max(float(val_metrics["hist"].sum()), 1.0) * 100.0
            ),
            "val_pred_defect_pct": (
                float(val_metrics["hist"][:, 1].sum())
                / max(float(val_metrics["hist"].sum()), 1.0) * 100.0
            ),
            "seconds": epoch_seconds,
        }
        append_csv(metrics_csv, row)
        print(
            f"[RSRD] Epoch {epoch:03d} loss {row['loss']:.4f} "
            f"train_mIoU {row['train_miou']:.2f} val_mIoU {row['val_miou']:.2f} "
            f"val_defect_IoU {row['val_iou_defect']:.2f} "
            f"val_defect_F1 {row['val_f1_defect']:.2f} val_defect_AP {row['val_ap_defect']:.2f}"
        )
        print(f"[RSRD] Val IoU per class: {np.array2string(val_metrics['ious'], precision=2)}")
        print(
            "[RSRD] Val GT ratio [background, defect]: "
            f"[{row['val_gt_background_pct']:.2f}, {row['val_gt_defect_pct']:.2f}]% | "
            "Pred ratio [background, defect]: "
            f"[{row['val_pred_background_pct']:.2f}, {row['val_pred_defect_pct']:.2f}]%"
        )
        print(
            f"[RSRD] Epoch {epoch}/{total_epochs} timing | "
            f"train {duration(train_seconds)} | val {duration(val_seconds)} | "
            f"epoch_total {duration(epoch_seconds)} | avg_epoch {duration(average)} | "
            f"ETA {duration(average * (total_epochs - epoch))}"
        )
        candidates = {
            "val_miou": (val_metrics["miou"], "best_val_miou.pth"),
            "val_iou_defect": (val_metrics["iou_defect"], "best_val_iou_defect.pth"),
        }
        for key, (value, filename) in candidates.items():
            if value > best[key]:
                best[key] = float(value)
                save_checkpoint(
                    checkpoint_dir / filename, model, optimizer, scheduler,
                    epoch, best, val_metrics, cfg, weighted, timing, False
                )
                print(f"[RSRD] Saved {filename}: {value:.4f}")
        save_checkpoint(
            checkpoint_dir / "latest.pth", model, optimizer, scheduler,
            epoch, best, val_metrics, cfg, weighted, timing, True
        )
        plot_curves(metrics_csv, run_dir / "training_curves.png")
    print(f"[RSRD] Training stopped at epoch {final_epoch}: {run_dir}")
    print("[RSRD] Fixed Test-90 was not run automatically.")


if __name__ == "__main__":
    main()
