import argparse
import csv
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agconv_core"))
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.architectures import Net
from agconv_rsrd.config import RSRDConfig
from agconv_rsrd.dataset import CLASS_NAMES, RSRDDataset, S3DISCollate, S3DISSampler
from agconv_rsrd.evaluation import evaluate_complete_clouds
from agconv_rsrd.metrics import confusion_matrix, metrics_from_arrays, serializable


def parse_args():
    parser = argparse.ArgumentParser("Train AGConv on frozen RSRD")
    parser.add_argument(
        "--data-root",
        default=str(ROOT / "data_cache" / "rsrd_official90_v1"),
    )
    parser.add_argument("--split-root", default=str(ROOT / "data_splits"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--workers", type=int, default=4)
    weight_group = parser.add_mutually_exclusive_group()
    weight_group.add_argument("--class-weight", dest="weighted", action="store_true")
    weight_group.add_argument("--no-class-weight", dest="weighted", action="store_false")
    parser.set_defaults(weighted=True)
    parser.add_argument("--resume", default="")
    parser.add_argument("--max-epochs", type=int, default=200)
    return parser.parse_args()


def duration(seconds):
    seconds = max(int(round(seconds)), 0)
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state):
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def potential_state(dataset):
    return [array.clone() for array in dataset.potentials]


def restore_potentials(dataset, state):
    if not state or len(state) != len(dataset.potentials):
        return
    for cloud_index, saved in enumerate(state):
        if saved.shape != dataset.potentials[cloud_index].shape:
            continue
        dataset.potentials[cloud_index].copy_(saved)
        index = int(torch.argmin(dataset.potentials[cloud_index]))
        dataset.argmin_potentials[cloud_index] = index
        dataset.min_potentials[cloud_index] = dataset.potentials[cloud_index][index]


def calibrate(train_loader, train_sampler, val_loader, val_sampler):
    train_sampler.calibration(train_loader, verbose=True)
    val_sampler.calibration(val_loader, verbose=False)


def run_train_epoch(model, loader, optimizer, config, device, epoch):
    model.train()
    total_loss = 0.0
    total_points = 0
    matrix = np.zeros((2, 2), dtype=np.int64)
    bar = tqdm(loader, total=config.epoch_steps, desc=f"Train Epoch [{epoch}/{config.max_epoch}]", unit="it")
    for batch in bar:
        batch.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch, config)
        loss = model.loss(logits, batch.labels)
        loss.backward()
        if config.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_value_(model.parameters(), config.grad_clip_norm)
        optimizer.step()
        prediction = logits.argmax(dim=1).detach().cpu().numpy()
        truth = batch.labels.detach().cpu().numpy()
        matrix += confusion_matrix(truth, prediction)
        count = truth.size
        total_loss += float(loss.detach()) * count
        total_points += count
        bar.set_postfix(loss=f"{total_loss / max(total_points, 1):.4f}")
    tp = np.diag(matrix).astype(np.float64)
    denom = matrix.sum(0) + matrix.sum(1) - tp
    return total_loss / max(total_points, 1), float((100.0 * tp / np.maximum(denom, 1)).mean())


def run_online_validation(model, loader, config, device):
    model.eval()
    truth_parts = []
    probability_parts = []
    with torch.inference_mode():
        bar = tqdm(loader, total=config.validation_size, desc="Val sampled spheres", unit="it")
        for batch in bar:
            batch.to(device)
            logits = model(batch, config)
            probability_parts.append(torch.softmax(logits, dim=1).cpu().numpy())
            truth_parts.append(batch.labels.cpu().numpy())
    return metrics_from_arrays(np.concatenate(truth_parts), np.concatenate(probability_parts), CLASS_NAMES)


def checkpoint_payload(epoch, model, optimizer, best, timing, weighted, train_dataset, val_dataset, run_dir):
    return {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best": best,
        "timing": timing,
        "weighted": weighted,
        "rng_state": rng_state(),
        "train_potentials": potential_state(train_dataset),
        "val_potentials": potential_state(val_dataset),
        "run_dir": str(run_dir),
        "config": {
            "model": "official AdaptConv semantic architecture",
            "classes": CLASS_NAMES,
            "voxel": 0.01,
            "radius": 0.50,
            "batch_num": 6,
            "epoch_steps": 500,
            "max_epoch": 200,
            "input": "per-cloud aligned metric XYZ graph coordinates + [1, local z]",
        },
    }


def main():
    args = parse_args()
    random.seed(20260724)
    np.random.seed(20260724)
    torch.manual_seed(20260724)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(20260724)
    config = RSRDConfig(weighted=args.weighted)
    config.input_threads = max(args.workers, 0)
    config.max_epoch = args.max_epochs

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu")
    train_dataset = RSRDDataset(
        config, args.data_root, args.split_root, "train.txt", "training", use_potentials=True
    )
    val_dataset = RSRDDataset(
        config, args.data_root, args.split_root, "val.txt", "validation", use_potentials=True
    )
    train_sampler = S3DISSampler(train_dataset)
    val_sampler = S3DISSampler(val_dataset)
    train_loader = DataLoader(
        train_dataset, batch_size=1, sampler=train_sampler, collate_fn=S3DISCollate,
        num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=1, sampler=val_sampler, collate_fn=S3DISCollate,
        num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0,
    )
    calibrate(train_loader, train_sampler, val_loader, val_sampler)

    model = Net(config, np.arange(2, dtype=np.int32), np.array([], dtype=np.int32)).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=config.learning_rate, momentum=config.momentum,
        weight_decay=config.weight_decay,
    )
    mode = "Weighted" if args.weighted else "Unweighted"
    start_epoch = 1
    best = {"val_miou": -1.0, "val_iou_defect": -1.0, "val_map": -1.0}
    timing = {"completed_epochs": 0, "total_seconds": 0.0}
    weight_switched = False
    resumed_from_weighted = None
    if args.resume:
        resume_path = Path(args.resume).resolve()
        saved = torch.load(resume_path, map_location="cpu", weights_only=False)
        resumed_from_weighted = bool(saved.get("weighted", False))
        weight_switched = resumed_from_weighted != bool(args.weighted)
        if weight_switched:
            print(
                "[RSRD] Loss-weight transition on resume: "
                f"{'weighted' if resumed_from_weighted else 'unweighted'} -> "
                f"{'weighted' if args.weighted else 'unweighted'}. "
                "Model/optimizer/LR/epoch are restored; the loss weights change from the next epoch."
            )
        load_result = model.load_state_dict(
            {key.removeprefix("module."): value for key, value in saved["model"].items()},
            strict=not weight_switched,
        )
        if weight_switched:
            allowed_missing = {"criterion.weight"}
            unexpected = set(load_result.unexpected_keys)
            disallowed_missing = set(load_result.missing_keys) - allowed_missing
            if unexpected or disallowed_missing:
                raise RuntimeError(
                    "Checkpoint mismatch beyond the expected loss-weight transition: "
                    f"missing={sorted(disallowed_missing)}, unexpected={sorted(unexpected)}"
                )
        optimizer.load_state_dict(saved["optimizer"])
        start_epoch = int(saved["epoch"]) + 1
        if weight_switched:
            best = {key: -1.0 for key in best}
        else:
            best.update(saved.get("best", {}))
        timing.update(saved.get("timing", {}))
        restore_rng(saved.get("rng_state"))
        restore_potentials(train_dataset, saved.get("train_potentials"))
        restore_potentials(val_dataset, saved.get("val_potentials"))
        run_dir = Path(saved.get("run_dir", resume_path.parent.parent))
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_dir = ROOT / "log" / "rsrd" / f"AGConv-XYZ-Z-Official200-{mode}-{stamp}"
    checkpoint_dir = run_dir / "checkpoint"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "run_config.json").write_text(json.dumps({
        "data_root": str(Path(args.data_root).resolve()),
        "split_root": str(Path(args.split_root).resolve()),
        "train": len(train_dataset.files),
        "val": len(val_dataset.files),
        "fixed_test": 90,
        "test_during_training": False,
        "class_weight": config.class_w or None,
        "resumed_from_weighted": resumed_from_weighted,
        "loss_weight_switched_on_resume": weight_switched,
        "loss_weight_switch_epoch": start_epoch if weight_switched else None,
        "official_epoch_steps": 500,
        "official_epochs": 200,
        "full_val_at": "epoch 1 and every 10 epochs",
    }, indent=2), encoding="utf-8")
    print(f"[RSRD] Run: {run_dir}")
    print(f"[RSRD] Model: AdaptConv official semantic architecture | parameters: {sum(p.numel() for p in model.parameters()):,}")
    print("[RSRD] Input: per-cloud aligned metric XYZ graph coordinates; features=[1,local_z]")
    print(f"[RSRD] Loss class_weight={config.class_w or None}, label_smoothing=0")
    print("[RSRD] Split: train=496, val=124, fixed test=90 (not run during training)")

    csv_path = run_dir / "training_metrics.csv"
    csv_columns = [
        "epoch", "lr", "loss", "train_miou",
        "online_val_miou", "online_val_iou_defect", "online_val_map", "online_val_ap_defect",
        "online_val_precision_defect", "online_val_recall_defect", "online_val_f1_defect",
        "full_val_miou", "full_val_iou_defect", "full_val_map", "full_val_ap_defect",
        "full_val_precision_defect", "full_val_recall_defect", "full_val_f1_defect",
        "train_seconds", "val_seconds", "epoch_seconds", "avg_epoch_seconds", "eta_seconds",
    ]
    old_rows = []
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != csv_columns:
                old_rows = list(reader)
    if not csv_path.exists() or old_rows:
        with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=csv_columns)
            writer.writeheader()
            for row in old_rows:
                writer.writerow({key: row.get(key, "") for key in csv_columns})

    for epoch in range(start_epoch, config.max_epoch + 1):
        epoch_started = time.perf_counter()
        train_started = time.perf_counter()
        loss, train_miou = run_train_epoch(model, train_loader, optimizer, config, device, epoch)
        train_seconds = time.perf_counter() - train_started
        val_started = time.perf_counter()
        online = run_online_validation(model, val_loader, config, device)
        full = None
        if epoch == 1 or epoch % 10 == 0:
            full, _ = evaluate_complete_clouds(
                model, val_dataset, config, device, coverage=1,
                progress_desc=f"Val complete clouds epoch {epoch}",
            )
        val_seconds = time.perf_counter() - val_started
        epoch_seconds = time.perf_counter() - epoch_started
        timing["completed_epochs"] = int(timing.get("completed_epochs", 0)) + 1
        timing["total_seconds"] = float(timing.get("total_seconds", 0.0)) + epoch_seconds
        avg_epoch = timing["total_seconds"] / max(timing["completed_epochs"], 1)
        eta = avg_epoch * max(config.max_epoch - epoch, 0)

        full_miou = full["miou"] if full else float("nan")
        full_defect = full["defect_iou"] if full else float("nan")
        full_map = full["map"] if full else float("nan")
        print(
            f"[RSRD] Epoch {epoch:03d} loss {loss:.4f} train_mIoU {train_miou:.2f} "
            f"online_val_mIoU {online['miou']:.2f} "
            f"online_val_BumpPothole_IoU {online['defect_iou']:.2f}"
        )
        print(
            f"[RSRD] Online Val mAP {online['map']:.2f} BumpPothole_AP {online['defect_ap']:.2f} "
            f"BumpPothole_P/R/F1 {online['defect_precision']:.2f}/{online['defect_recall']:.2f}/{online['defect_f1']:.2f}"
        )
        print(f"[RSRD] Online Val IoU per class: {np.round(online['iou_per_class'], 2)}")
        print(f"[RSRD] Online Val AP per class: {np.round(online['ap_per_class'], 2)}")
        print(f"[RSRD] Online Val GT ratio per class: {np.round(online['gt_ratio_per_class'], 3)}")
        print(f"[RSRD] Online Val Pred ratio per class: {np.round(online['pred_ratio_per_class'], 3)}")
        if full:
            print(
                f"[RSRD] Full Val mIoU {full['miou']:.2f} BumpPothole_IoU {full['defect_iou']:.2f} "
                f"mAP {full['map']:.2f} BumpPothole_AP {full['defect_ap']:.2f} "
                f"BumpPothole_P/R/F1 {full['defect_precision']:.2f}/{full['defect_recall']:.2f}/{full['defect_f1']:.2f}"
            )
            print(f"[RSRD] Full Val IoU per class: {np.round(full['iou_per_class'], 2)}")
            print(f"[RSRD] Full Val AP per class: {np.round(full['ap_per_class'], 2)}")
            print(f"[RSRD] Full Val GT ratio per class: {np.round(full['gt_ratio_per_class'], 3)}")
            print(f"[RSRD] Full Val Pred ratio per class: {np.round(full['pred_ratio_per_class'], 3)}")
        print(
            f"[RSRD] Epoch {epoch}/{config.max_epoch} timing | train {duration(train_seconds)} | "
            f"val {duration(val_seconds)} | epoch_total {duration(epoch_seconds)} | "
            f"avg_epoch {duration(avg_epoch)} | ETA {duration(eta)}"
        )

        if epoch in config.lr_decays:
            for group in optimizer.param_groups:
                group["lr"] *= config.lr_decays[epoch]
        if full:
            candidates = {
                "val_miou": (full["miou"], "best_full_val_miou.pth"),
                "val_iou_defect": (full["defect_iou"], "best_full_val_defect_iou.pth"),
                "val_map": (full["map"], "best_full_val_map.pth"),
            }
            for key, (value, filename) in candidates.items():
                if value > best[key]:
                    best[key] = float(value)
                    payload = checkpoint_payload(
                        epoch, model, optimizer, best, timing, args.weighted,
                        train_dataset, val_dataset, run_dir,
                    )
                    payload["full_val_metrics"] = serializable(full)
                    torch.save(payload, checkpoint_dir / filename)
        payload = checkpoint_payload(
            epoch, model, optimizer, best, timing, args.weighted,
            train_dataset, val_dataset, run_dir,
        )
        payload["online_val_metrics"] = serializable(online)
        if full:
            payload["full_val_metrics"] = serializable(full)
        torch.save(payload, checkpoint_dir / "latest.pth")
        if epoch % config.checkpoint_gap == 0:
            torch.save(payload, checkpoint_dir / f"epoch_{epoch:04d}.pth")
        with csv_path.open("a", encoding="utf-8-sig", newline="") as handle:
            csv.DictWriter(handle, fieldnames=csv_columns).writerow({
                "epoch": epoch,
                "lr": optimizer.param_groups[0]["lr"],
                "loss": loss,
                "train_miou": train_miou,
                "online_val_miou": online["miou"],
                "online_val_iou_defect": online["defect_iou"],
                "online_val_map": online["map"],
                "online_val_ap_defect": online["defect_ap"],
                "online_val_precision_defect": online["defect_precision"],
                "online_val_recall_defect": online["defect_recall"],
                "online_val_f1_defect": online["defect_f1"],
                "full_val_miou": full_miou,
                "full_val_iou_defect": full_defect,
                "full_val_map": full_map,
                "full_val_ap_defect": full["defect_ap"] if full else float("nan"),
                "full_val_precision_defect": full["defect_precision"] if full else float("nan"),
                "full_val_recall_defect": full["defect_recall"] if full else float("nan"),
                "full_val_f1_defect": full["defect_f1"] if full else float("nan"),
                "train_seconds": train_seconds,
                "val_seconds": val_seconds,
                "epoch_seconds": epoch_seconds,
                "avg_epoch_seconds": avg_epoch,
                "eta_seconds": eta,
            })
    print(f"[RSRD] Training complete: {run_dir}")


if __name__ == "__main__":
    main()
