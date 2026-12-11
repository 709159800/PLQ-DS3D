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

from frd3d_spunet.constants import CLASSES, NUM_CLASSES
from frd3d_spunet.data import FRD3DTrainDataset, read_split, sparse_collate
from frd3d_spunet.losses import lovasz_softmax_loss
from frd3d_spunet.metrics import confusion, confusion_metrics
from frd3d_spunet.model import SpUNetBase
from frd3d_eval_core import evaluate_paths, print_metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Official SpUNet-v1m1 on fixed FRD3D")
    parser.add_argument("--config", default=str(ROOT / "configs" / "frd3d_spunet_v1m1.yaml"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--workers", type=int, default=-1)
    parser.add_argument("--loop", type=int, default=0)
    parser.add_argument("--class-weight-mode", choices=["mild", "none"], default="")
    parser.add_argument("--sampling-mode", choices=["hybrid50", "official_random"], default="")
    parser.add_argument("--resume", default="")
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
    days, seconds = divmod(seconds, 86400)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{days}d {hours:02d}:{minutes:02d}:{seconds:02d}" if days else f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def json_ready(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {key: json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_ready(item) for item in value]
    return value


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch: int, best: dict, metrics: dict, cfg: dict, timing: dict, full_state: bool = True):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "model": model.state_dict(),
        "best": best,
        "metrics": json_ready(metrics),
        "config": json_ready(cfg),
        "timing": timing,
    }
    if full_state:
        payload.update({
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all(),
            },
        })
    torch.save(payload, path)


def load_checkpoint(path: Path, model, optimizer=None, scheduler=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model", checkpoint)
    model.load_state_dict({key.removeprefix("module."): value for key, value in state.items()}, strict=True)
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])
    return checkpoint


def append_csv(path: Path, row: dict) -> None:
    exists = path.is_file()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def plot_curves(csv_path: Path, output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        return
    epoch = [int(row["epoch"]) for row in rows]
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epoch, [float(row["loss"]) for row in rows], label="train loss")
    for key in ("train_miou", "val_miou", "val_defect_miou", "val_map"):
        axes[1].plot(epoch, [float(row[key]) for row in rows], label=key)
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.set_xlabel("epoch")
    axes[1].legend()
    figure.tight_layout()
    figure.savefig(output, dpi=160)
    plt.close(figure)


def restore_timing(checkpoint: dict | None) -> tuple[float, int]:
    timing = checkpoint.get("timing", {}) if checkpoint else {}
    return float(timing.get("tracked_seconds", 0.0)), int(timing.get("tracked_epochs", 0))


def main():
    args = parse_args()
    config_path = Path(args.config).resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if args.batch_size > 0:
        cfg["batch_size"] = args.batch_size
    if args.workers >= 0:
        cfg["num_workers"] = args.workers
    if args.loop > 0:
        cfg["train_loop"] = args.loop
    if args.class_weight_mode:
        cfg["loss"]["class_weight_mode"] = args.class_weight_mode
    if args.sampling_mode:
        cfg["sampling_mode"] = args.sampling_mode
    if args.epochs > 0:
        cfg["epochs"] = args.epochs
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for SpUNet")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    set_seed(int(cfg["seed"]))

    mode = cfg["loss"]["class_weight_mode"]
    model_name = f"SpUNet-v1m1-Luminance-Voxel001-{mode}-Hybrid50"
    if args.resume:
        resume_path = Path(args.resume).resolve()
        if not resume_path.is_file():
            raise FileNotFoundError(resume_path)
        run_dir = resume_path.parent.parent
    else:
        suffix = args.run_name or datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = Path(cfg["output_root"]) / f"{model_name}-{suffix}"
        resume_path = None
    checkpoint_dir = run_dir / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_path, run_dir / config_path.name)
    (run_dir / "resolved_config.json").write_text(json.dumps(json_ready(cfg), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    dataset = FRD3DTrainDataset(
        cfg["data_root"], cfg["train_cache_root"], cfg["cache_index_root"], cfg["split_root"],
        voxel_size=cfg["voxel_size"], voxel_max=cfg["train_voxel_max"], loop=cfg["train_loop"],
        sampling_mode=cfg["sampling_mode"], defect_probability=cfg["defect_crop_probability"],
        crop_span_mm=cfg["crop_span_mm"], seed=cfg["seed"], limit=args.train_limit,
    )
    workers = int(cfg["num_workers"])
    loader = DataLoader(
        dataset, batch_size=int(cfg["batch_size"]), shuffle=True, num_workers=workers,
        collate_fn=sparse_collate, pin_memory=True, drop_last=True,
        persistent_workers=workers > 0,
        generator=torch.Generator().manual_seed(int(cfg["seed"])),
    )
    model = SpUNetBase(in_channels=1, num_classes=NUM_CLASSES).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(cfg["optimizer"]["lr"]), weight_decay=float(cfg["optimizer"]["weight_decay"]))
    total_epochs = int(cfg["epochs"])
    total_steps = total_epochs * len(loader)
    if total_steps < 2:
        raise RuntimeError("OneCycleLR preflight requires at least two optimizer steps")
    pct_start = max(float(cfg["scheduler"]["pct_start"]), min(0.5, 2.0 / total_steps))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=float(cfg["optimizer"]["lr"]), epochs=total_epochs,
        steps_per_epoch=len(loader), pct_start=pct_start,
        anneal_strategy="cos", div_factor=float(cfg["scheduler"]["div_factor"]),
        final_div_factor=float(cfg["scheduler"]["final_div_factor"]),
    )
    class_weight = None if mode == "none" else torch.tensor(cfg["loss"]["class_weights"], dtype=torch.float32, device=device)
    start_epoch = 1
    best = {"val_miou": float("-inf"), "val_defect_miou": float("-inf"), "val_map": float("-inf")}
    checkpoint = None
    if resume_path is not None:
        # Restore the model and optimizer first.  The scheduler state can only be
        # reused when the number of batches per epoch is unchanged.
        checkpoint = load_checkpoint(resume_path, model, optimizer, scheduler=None)
        previous = checkpoint.get("config", {})
        if "batch_size" in previous and int(previous["batch_size"]) != int(cfg["batch_size"]):
            raise RuntimeError(
                f"Resume batch_size mismatch: checkpoint={previous['batch_size']} command={cfg['batch_size']}"
            )
        previous_loop = int(previous.get("train_loop", cfg["train_loop"]))
        loop_changed = previous_loop != int(cfg["train_loop"])
        start_epoch = int(checkpoint["epoch"]) + 1
        if loop_changed:
            # Rebuild OneCycleLR on the new epoch length and advance it to the
            # same completed-epoch fraction.  This makes an intentional Loop
            # transition resumable without loading an incompatible total_steps.
            completed_new_steps = int(checkpoint["epoch"]) * len(loader)
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                for _ in range(completed_new_steps):
                    scheduler.step()
            print(
                f"[FRD3D] Resume Loop transition: {previous_loop} -> {cfg['train_loop']}; "
                f"scheduler rebuilt and aligned to completed epoch {checkpoint['epoch']}."
            )
        elif "scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler"])
        best.update(checkpoint.get("best", {}))
        rng = checkpoint.get("rng_state")
        if rng:
            random.setstate(rng["python"])
            np.random.set_state(rng["numpy"])
            torch.set_rng_state(rng["torch"])
            torch.cuda.set_rng_state_all(rng["cuda"])

    split_root = Path(cfg["split_root"])
    data_root = Path(cfg["data_root"])
    val_relative = read_split(split_root, cfg["validation"]["split_file"])
    if args.val_limit > 0:
        val_relative = val_relative[: args.val_limit]
    val_paths = [data_root / relative for relative in val_relative]
    val_ids = [path.stem for path in val_paths]
    stats = json.loads((Path(cfg["metadata_root"]) / "luminance_stats.json").read_text(encoding="utf-8"))

    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"[FRD3D] Run: {run_dir}")
    print(f"[FRD3D] Model: official SpUNet-v1m1 | parameters={parameter_count:,}")
    print("[FRD3D] Input: metric XYZ sparse coordinates; P1/P99 normalized luminance (1 channel)")
    print(f"[FRD3D] Voxel=0.01 mm | crop=24,000 | loop={cfg['train_loop']} | sampling={cfg['sampling_mode']}")
    print(f"[FRD3D] Split: train={len(dataset.paths)}, val={len(val_paths)}, fixed test=152 (not run during training)")
    print(f"[FRD3D] Batch={cfg['batch_size']} FP32 workers={workers} | steps/epoch={len(loader)}")
    print(f"[FRD3D] Loss: class_weight={None if class_weight is None else cfg['loss']['class_weights']} + Lovasz")
    print(f"[FRD3D] Val every epoch on all {len(val_paths)} complete raw point clouds")

    metrics_csv = run_dir / "training_metrics.csv"
    tracked_seconds, tracked_epochs = restore_timing(checkpoint)
    for epoch in range(start_epoch, total_epochs + 1):
        epoch_started = time.perf_counter()
        dataset.set_epoch(epoch)
        model.train()
        torch.cuda.reset_peak_memory_stats(device)
        hist = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
        running_loss = running_ce = running_lovasz = 0.0
        train_started = time.perf_counter()
        progress = tqdm(loader, desc=f"Train Epoch [{epoch}/{total_epochs}]", dynamic_ncols=True)
        for step, batch in enumerate(progress, 1):
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            ce = F.cross_entropy(logits, batch["segment"], weight=class_weight, label_smoothing=float(cfg["loss"]["label_smoothing"]))
            lovasz = lovasz_softmax_loss(logits, batch["segment"])
            loss = float(cfg["loss"]["ce_weight"]) * ce + float(cfg["loss"]["lovasz_weight"]) * lovasz
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["optimizer"]["grad_clip"]))
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())
            running_ce += float(ce.item())
            running_lovasz += float(lovasz.item())
            hist += confusion(logits.detach().argmax(1).cpu().numpy(), batch["segment"].detach().cpu().numpy())
            progress.set_postfix(loss=f"{running_loss / step:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")
        train_seconds = time.perf_counter() - train_started
        train_metrics = confusion_metrics(hist)
        torch.cuda.empty_cache()

        val_started = time.perf_counter()
        val_result = evaluate_paths(
            model, val_paths, val_ids, float(cfg["voxel_size"]), int(cfg["eval_voxel_max"]),
            float(stats["p1"]), float(stats["p99"]), device, save_dir=None,
        )
        val_seconds = time.perf_counter() - val_started
        val_metrics = val_result["metrics"]
        val_ranking = val_result["ranking"]
        epoch_seconds = time.perf_counter() - epoch_started
        tracked_seconds += epoch_seconds
        tracked_epochs += 1
        average = tracked_seconds / tracked_epochs
        eta = average * max(total_epochs - epoch, 0)
        peak = torch.cuda.max_memory_allocated(device) / 1024**3
        row = {
            "epoch": epoch,
            "lr": scheduler.get_last_lr()[0],
            "loss": running_loss / len(loader),
            "ce": running_ce / len(loader),
            "lovasz": running_lovasz / len(loader),
            "train_oa": train_metrics["oa"],
            "train_macc": train_metrics["macc"],
            "train_miou": train_metrics["miou"],
            "train_defect_miou": train_metrics["defect_miou"],
            "val_oa": val_metrics["oa"],
            "val_macc": val_metrics["macc"],
            "val_miou": val_metrics["miou"],
            "val_defect_miou": val_metrics["defect_miou"],
            "val_map": val_ranking["map"],
            "val_defect_map": val_ranking["defect_map"],
            "peak_gib": peak,
            "seconds": epoch_seconds,
        }
        append_csv(metrics_csv, row)
        print(f"[FRD3D] Epoch {epoch:03d} loss {row['loss']:.4f} CE {row['ce']:.4f} Lovasz {row['lovasz']:.4f} train_mIoU {row['train_miou']:.2f}")
        print_metrics("[FRD3D] Val", val_result)
        print(f"[FRD3D] Epoch {epoch}/{total_epochs} timing | train {format_duration(train_seconds)} | val {format_duration(val_seconds)} | epoch_total {format_duration(epoch_seconds)} | avg_epoch {format_duration(average)} | ETA {format_duration(eta)} | peak {peak:.2f} GiB")
        timing = {"tracked_seconds": tracked_seconds, "tracked_epochs": tracked_epochs}
        candidates = {
            "val_miou": "best_val_miou.pth",
            "val_defect_miou": "best_val_defect_miou.pth",
            "val_map": "best_val_map.pth",
        }
        for key, filename in candidates.items():
            value = float(row[key])
            if value > float(best[key]):
                best[key] = value
                save_checkpoint(checkpoint_dir / filename, model, optimizer, scheduler, epoch, best, row, cfg, timing, full_state=False)
                print(f"[FRD3D] Saved {filename}: epoch={epoch}, {key}={value:.4f}")
        save_checkpoint(checkpoint_dir / "latest.pth", model, optimizer, scheduler, epoch, best, row, cfg, timing, full_state=True)
        if epoch % 10 == 0:
            save_checkpoint(checkpoint_dir / f"epoch_{epoch:04d}.pth", model, optimizer, scheduler, epoch, best, row, cfg, timing, full_state=False)
        plot_curves(metrics_csv, run_dir / "training_curves.png")
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
