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

from frd3d_3dgcn.constants import CLASSES, NUM_CLASSES
from frd3d_3dgcn.data import FRD3DDenseTrainDataset, dense_collate, read_split, verify_protocol
from frd3d_3dgcn.evaluation import evaluate_paths, split_paths
from frd3d_3dgcn.metrics import confusion, confusion_metrics
from frd3d_3dgcn.model import GCN3DSemSeg


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(ROOT / "configs" / "frd3d_3dgcn.yaml"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=0)
    parser.add_argument("--workers", type=int, default=-1)
    parser.add_argument("--resume", default="")
    parser.add_argument("--no-class-weight", action="store_true")
    parser.add_argument("--epochs", type=int, default=0)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--stop-after-epoch", type=int, default=0)
    parser.add_argument("--run-name", default="")
    return parser.parse_args()


def duration(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    days, seconds = divmod(seconds, 86400)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return (f"{days}d " if days else "") + f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def save_checkpoint(path: Path, model, optimizer, scheduler, epoch: int, best: dict, cfg: dict, weighted: bool, metrics: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "best": best,
        "config": cfg,
        "weighted": weighted,
        "metrics": {key: float(metrics[key]) for key in ("oa", "macc", "miou", "defect_miou", "map", "defect_map")},
    }, path)


def main():
    args = parse_args()
    cfg_path = Path(args.config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    if args.batch_size > 0:
        cfg["batch_size"] = args.batch_size
        cfg["eval_batch_size"] = args.batch_size
    if args.workers >= 0:
        cfg["num_workers"] = args.workers
    if args.epochs > 0:
        cfg["epochs"] = args.epochs
    split_root = Path(cfg["split_root"])
    verify_protocol(split_root)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")
    seed = int(cfg["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True

    weighted = not args.no_class_weight
    model_name = "3D-GCN-XYZ-Official100-Loop30-Weighted" if weighted else "3D-GCN-XYZ-Official100-Loop30-Unweighted"
    if args.resume:
        resume = Path(args.resume).resolve()
        run_dir = resume.parent.parent
    else:
        suffix = args.run_name or datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = Path(cfg["output_root"]) / f"{model_name}-B{cfg['batch_size']}-{suffix}"
        resume = None
    checkpoint_dir = run_dir / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(cfg_path, run_dir / cfg_path.name)
    (run_dir / "resolved_config.json").write_text(json.dumps({**cfg, "input": "centered metric XYZ only", "luminance_used": False, "weighted": weighted}, indent=2) + "\n", encoding="utf-8")

    train_dataset = FRD3DDenseTrainDataset(
        cache_root=cfg["train_cache_root"], cache_index_root=cfg["cache_index_root"],
        split_root=split_root, point_count=cfg["point_count"], loop=cfg["train_loop"],
        defect_probability=cfg["defect_probability"], crop_span_mm=cfg["crop_span_mm"],
        seed=seed, limit=args.train_limit,
    )
    val_paths, val_ids = split_paths(Path(cfg["data_root"]), split_root, cfg["validation"]["split_file"], read_split)
    if args.val_limit > 0:
        val_paths, val_ids = val_paths[:args.val_limit], val_ids[:args.val_limit]
    model = GCN3DSemSeg(num_classes=NUM_CLASSES, **cfg["model"]).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["optimizer"]["lr"], weight_decay=cfg["optimizer"]["weight_decay"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg["scheduler"]["step_size"], gamma=cfg["scheduler"]["gamma"])
    class_weight = torch.tensor(cfg["loss"]["mild_class_weights"], device=device) if weighted else None
    start_epoch = 1
    best = {"miou": float("-inf"), "defect_miou": float("-inf"), "map": float("-inf")}
    if resume is not None:
        payload = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict({key.removeprefix("module."): value for key, value in payload["model"].items()}, strict=True)
        optimizer.load_state_dict(payload["optimizer"]); scheduler.load_state_dict(payload["scheduler"])
        if bool(payload.get("weighted", weighted)) != weighted:
            raise RuntimeError("Checkpoint class-weight mode does not match command")
        start_epoch = int(payload["epoch"]) + 1
        best.update(payload.get("best", {}))

    print(f"[FRD3D] Run: {run_dir}")
    print(f"[FRD3D] Model: official 3D-GCN semantic architecture | parameters={sum(p.numel() for p in model.parameters()):,}")
    print(f"[FRD3D] Input: centered metric XYZ only [B,{cfg['point_count']},3]; luminance/normals/RGB excluded")
    print(f"[FRD3D] Graph: K={cfg['model']['neighbor_num']} support_num={cfg['model']['support_num']} | FP32")
    print(f"[FRD3D] Split: train={len(train_dataset.paths)}, val={len(val_paths)}, fixed test=152 (not run during training)")
    print(f"[FRD3D] Train samples/epoch: {len(train_dataset.paths)} x loop {cfg['train_loop']} = {len(train_dataset):,}")
    print(f"[FRD3D] Batch={cfg['batch_size']} workers={cfg['num_workers']} class_weight={None if class_weight is None else class_weight.tolist()}")

    metrics_path = run_dir / "training_metrics.csv"
    total_epochs = int(cfg["epochs"])
    final_epoch = min(total_epochs, args.stop_after_epoch) if args.stop_after_epoch else total_epochs
    average_seconds = []
    for epoch in range(start_epoch, final_epoch + 1):
        epoch_started = time.perf_counter(); train_started = epoch_started
        train_dataset.set_epoch(epoch)
        loader = DataLoader(
            train_dataset, batch_size=cfg["batch_size"], shuffle=True,
            num_workers=cfg["num_workers"], collate_fn=dense_collate,
            pin_memory=True, drop_last=True, persistent_workers=cfg["num_workers"] > 0,
            generator=torch.Generator().manual_seed(seed + epoch),
        )
        model.train(); hist = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64); loss_sum = 0.0
        progress = tqdm(loader, desc=f"Train Epoch [{epoch}/{total_epochs}]", dynamic_ncols=True)
        for step, batch in enumerate(progress, 1):
            xyz = batch["xyz"].to(device, non_blocking=True)
            target = batch["segment"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xyz)
            loss = F.cross_entropy(logits.reshape(-1, NUM_CLASSES), target.reshape(-1), weight=class_weight, label_smoothing=cfg["loss"]["label_smoothing"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["optimizer"]["grad_clip"])
            optimizer.step(); loss_sum += float(loss.item())
            hist += confusion(logits.detach().argmax(-1).cpu().numpy().reshape(-1), target.cpu().numpy().reshape(-1))
            progress.set_postfix(loss=f"{loss_sum / step:.4f}")
        scheduler.step(); train_seconds = time.perf_counter() - train_started
        train_metrics = confusion_metrics(hist)
        val_started = time.perf_counter()
        val_metrics = evaluate_paths(
            model, val_paths, val_ids, cfg["voxel_size"], cfg["point_count"], cfg["core_points"],
            cfg["eval_batch_size"], device,
        )
        val_seconds = time.perf_counter() - val_started
        epoch_seconds = time.perf_counter() - epoch_started; average_seconds.append(epoch_seconds)
        row = {
            "epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "loss": loss_sum / max(len(loader), 1),
            "train_miou": train_metrics["miou"], "val_oa": val_metrics["oa"], "val_macc": val_metrics["macc"],
            "val_miou": val_metrics["miou"], "val_defect_miou": val_metrics["defect_miou"],
            "val_map": val_metrics["map"], "val_defect_map": val_metrics["defect_map"], "seconds": epoch_seconds,
        }
        exists = metrics_path.is_file()
        with metrics_path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row));
            if not exists: writer.writeheader()
            writer.writerow(row)
        eta = sum(average_seconds) / len(average_seconds) * (total_epochs - epoch)
        print(f"[FRD3D] Epoch {epoch:03d} loss {row['loss']:.4f} train_mIoU {row['train_miou']:.2f} val_OA {row['val_oa']:.2f} val_mAcc {row['val_macc']:.2f} val_mIoU {row['val_miou']:.2f} val_defect_mIoU {row['val_defect_miou']:.2f} val_mAP {row['val_map']:.2f} val_defect_mAP {row['val_defect_map']:.2f}")
        print("[FRD3D] Val IoU per class:", np.array2string(val_metrics["iou"], precision=2))
        print("[FRD3D] Val AP per class:", np.array2string(val_metrics["aps"], precision=2))
        print(f"[FRD3D] Epoch {epoch}/{total_epochs} timing | train {duration(train_seconds)} | val {duration(val_seconds)} | epoch_total {duration(epoch_seconds)} | avg_epoch {duration(sum(average_seconds)/len(average_seconds))} | ETA {duration(eta)}")
        for key, filename in (("miou", "best_val_miou.pth"), ("defect_miou", "best_val_defect_miou.pth"), ("map", "best_val_map.pth")):
            if val_metrics[key] > best[key]:
                best[key] = float(val_metrics[key]); save_checkpoint(checkpoint_dir / filename, model, optimizer, scheduler, epoch, best, cfg, weighted, val_metrics)
                print(f"[FRD3D] Saved {filename}: {best[key]:.4f}")
        save_checkpoint(checkpoint_dir / "latest.pth", model, optimizer, scheduler, epoch, best, cfg, weighted, val_metrics)
    print(f"[FRD3D] Training finished/stopped at epoch {final_epoch}; fixed Test-152 was not run during training.")


if __name__ == "__main__":
    main()

