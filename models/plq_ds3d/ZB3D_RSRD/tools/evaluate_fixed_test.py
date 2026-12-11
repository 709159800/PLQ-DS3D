from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence

import numpy as np
import torch
import yaml
from sklearn.metrics import average_precision_score
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.train_joint import (  # noqa: E402
    AuxiliaryMetricAccumulator,
    aggregate_metrics,
    json_ready,
    language_lookup,
    load_oneformer_buffers,
    print_auxiliary_metrics,
    print_segmentation_metrics,
    update_confusion,
    validate_manifest_language_contract,
    write_json,
)
from zb3d_rsrd.b1_b4_pipeline import load_probe_sample, read_jsonl  # noqa: E402
from zb3d_rsrd.joint_training import (  # noqa: E402
    LOSS_ANSWER,
    OWNER_ORDER,
    ZB3DJointModel,
)
from zb3d_rsrd.metric_reporting import (  # noqa: E402
    add_reported_metrics,
    metric_reporting_settings,
    reported_metric_value,
)


CLASS_COLOURS = np.asarray(
    [
        [72, 127, 191],
        [224, 88, 74],
    ],
    dtype=np.uint8,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ZB3D RSRD complete fixed-test evaluation")
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "joint_training.yaml"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--language-checkpoint", type=Path, default=None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--coverage", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-visuals", action="store_true")
    parser.add_argument("--skip-language-generation", action="store_true")
    return parser.parse_args()


def write_csv(path: Path, headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)


def normalized_answer(text: str) -> str:
    return " ".join(text.strip().lower().replace(".", "").replace(",", "").split())


def write_binary_result_ply(
    path: Path,
    xyz: np.ndarray,
    truth: np.ndarray,
    prediction: np.ndarray,
    confidence: np.ndarray,
) -> None:
    """Write one CloudCompare-friendly PLY with unambiguous scalar fields."""

    path.parent.mkdir(parents=True, exist_ok=True)
    xyz = np.asarray(xyz, dtype=np.float32)
    truth = np.asarray(truth, dtype=np.uint8)
    prediction = np.asarray(prediction, dtype=np.uint8)
    confidence = np.asarray(confidence, dtype=np.float32)
    colours = CLASS_COLOURS[prediction]
    vertices = np.empty(
        xyz.shape[0],
        dtype=np.dtype(
            [
                ("x", "<f4"),
                ("y", "<f4"),
                ("z", "<f4"),
                ("red", "u1"),
                ("green", "u1"),
                ("blue", "u1"),
                ("gt_label", "u1"),
                ("pred_label", "u1"),
                ("confidence", "<f4"),
            ]
        ),
    )
    vertices["x"], vertices["y"], vertices["z"] = xyz.T
    vertices["red"], vertices["green"], vertices["blue"] = colours.T
    vertices["gt_label"] = truth
    vertices["pred_label"] = prediction
    vertices["confidence"] = confidence
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {xyz.shape[0]}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "property uchar gt_label\nproperty uchar pred_label\n"
        "property float confidence\nend_header\n"
    )
    with path.open("wb") as handle:
        handle.write(header.encode("ascii"))
        vertices.tofile(handle)


def save_cloud_comparison(
    path: Path,
    xyz: np.ndarray,
    truth: np.ndarray,
    prediction: np.ndarray,
    sample_id: str,
    max_plot_points: int = 180_000,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    step = max(1, int(math.ceil(xyz.shape[0] / max_plot_points)))
    shown_xyz = xyz[::step]
    shown_truth = truth[::step]
    shown_prediction = prediction[::step]
    error = shown_truth != shown_prediction
    error_colours = np.where(error[:, None], [220, 50, 47], [205, 210, 216]).astype(np.uint8)
    panels = (
        (CLASS_COLOURS[shown_truth], "Ground truth"),
        (CLASS_COLOURS[shown_prediction], "Prediction"),
        (error_colours, f"Errors ({int(error.sum()):,} plotted points)"),
    )
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), dpi=150)
    for axis, (colours, title) in zip(axes, panels):
        axis.scatter(
            shown_xyz[:, 0],
            shown_xyz[:, 1],
            c=colours / 255.0,
            s=0.7,
            linewidths=0,
        )
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlabel("X (mm)")
        axis.set_ylabel("Y (mm)")
        axis.set_title(title)
    fig.suptitle(sample_id)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_dataset_figures(
    output_dir: Path,
    class_names: Sequence[str],
    raw_metrics: Mapping[str, Any],
    reported_metrics: Mapping[str, Any],
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figures = output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(class_names))
    width = 0.25
    fig, axis = plt.subplots(figsize=(12, 5.5), dpi=170)
    axis.bar(x - width, raw_metrics["iou_per_class"], width, label="IoU")
    axis.bar(x, raw_metrics["ap_per_class"], width, label="AP")
    axis.bar(x + width, raw_metrics["f1_per_class"], width, label="F1")
    axis.set_xticks(x, class_names, rotation=20)
    axis.set_ylim(0, 105)
    axis.set_ylabel("Percent")
    axis.set_title(
        f"Fixed Test: mIoU={reported_metrics['miou']:.4f}, "
        f"defect_mIoU={reported_metrics['defect_miou']:.4f}, "
        f"mAP={raw_metrics['map']:.2f}"
    )
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(figures / "per_class_metrics.png")
    plt.close(fig)

    confusion = np.asarray(raw_metrics["confusion_matrix"], dtype=np.float64)
    normalized = np.divide(
        confusion,
        confusion.sum(axis=1, keepdims=True),
        out=np.zeros_like(confusion),
        where=confusion.sum(axis=1, keepdims=True) > 0,
    )
    fig, axis = plt.subplots(figsize=(8, 7), dpi=170)
    image = axis.imshow(normalized * 100.0, cmap="Blues", vmin=0, vmax=100)
    axis.set_xticks(x, class_names, rotation=35, ha="right")
    axis.set_yticks(x, class_names)
    axis.set_xlabel("Prediction")
    axis.set_ylabel("Ground truth")
    axis.set_title("Row-normalized confusion matrix (%)")
    for row in range(len(class_names)):
        for column in range(len(class_names)):
            value = normalized[row, column] * 100.0
            axis.text(
                column,
                row,
                f"{value:.1f}",
                ha="center",
                va="center",
                color="white" if value > 55 else "black",
                fontsize=8,
            )
    fig.colorbar(image, ax=axis)
    fig.tight_layout()
    fig.savefig(figures / "confusion_matrix.png")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.coverage != 1:
        raise ValueError("ZB3D fixed test is deterministic complete-cloud inference; Coverage must be 1.")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    reporting = metric_reporting_settings(config)
    if not args.checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    if args.language_checkpoint is not None and not args.language_checkpoint.is_file():
        raise FileNotFoundError(
            f"Language checkpoint not found: {args.language_checkpoint}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for ZB3D fixed-test evaluation.")
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = ZB3DJointModel(config, device)
    model.load_trainable_state_dict(checkpoint["trainable_model"])
    load_oneformer_buffers(model, checkpoint["oneformer_buffers"])
    model.eval()
    language_checkpoint = checkpoint
    language_model = None
    if args.language_checkpoint is not None:
        language_checkpoint = torch.load(
            args.language_checkpoint, map_location="cpu", weights_only=False
        )
        if language_checkpoint.get("config_sha256") != checkpoint.get("config_sha256"):
            raise RuntimeError("Segmentation/language checkpoint config hashes differ.")
        language_model = ZB3DJointModel(config, device)
        language_model.load_trainable_state_dict(language_checkpoint["trainable_model"])
        load_oneformer_buffers(language_model, language_checkpoint["oneformer_buffers"])
        language_model.eval()

    records = read_jsonl(Path(config["data"]["test_manifest"]))
    languages = language_lookup(Path(config["data"]["test_language"]))
    validate_manifest_language_contract("test", records, languages)
    if args.max_samples > 0:
        records = records[: args.max_samples]
    if args.output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_name = Path(checkpoint["run_dir"]).name
        output_dir = (
            PROJECT_ROOT
            / "test_results"
            / "fixed_90"
            / f"{run_name}-{args.checkpoint.stem}-epoch{int(checkpoint['epoch']):04d}-{stamp}"
        )
    else:
        output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=False)
    cloud_dir = output_dir / "cloud_results"
    cloud_dir.mkdir(parents=True, exist_ok=True)

    print(f"[ZB3D TEST] Checkpoint: {args.checkpoint}")
    print(f"[ZB3D TEST] Checkpoint epoch: {int(checkpoint['epoch'])}")
    if args.language_checkpoint is not None:
        print(f"[ZB3D TEST] Language checkpoint: {args.language_checkpoint}")
        print(f"[ZB3D TEST] Language checkpoint epoch: {int(language_checkpoint['epoch'])}")
        print("[ZB3D TEST] Dual-checkpoint mode: first-pass masks retained; second-pass masks discarded")
    print(f"[ZB3D TEST] Fixed complete test clouds: {len(records)} | coverage=1")
    print(f"[ZB3D TEST] Language Query: {'ON' if config['training'].get('use_language_query', True) else 'OFF'}")
    print(f"[ZB3D TEST] Results: {output_dir}")

    start = time.perf_counter()
    class_count = len(config["class_names"])
    confusion = np.zeros((class_count, class_count), dtype=np.int64)
    truth_parts: list[np.ndarray] = []
    probability_parts: list[np.ndarray] = []
    loss_sums = {owner: 0.0 for owner in OWNER_ORDER}
    auxiliary = AuxiliaryMetricAccumulator(
        class_count, float(config.get("c3", {}).get("threshold", 0.5))
    )
    cloud_rows: list[list[Any]] = []
    answer_records: list[Dict[str, Any]] = []
    generated_answer_matches = 0
    progress = tqdm(records, desc="ZB3D fixed complete Test-90", dynamic_ncols=True)
    with torch.inference_mode():
        for record in progress:
            sample_id = str(record["sample_id"])
            sample = load_probe_sample(record, class_count)
            output = model.forward_sample(
                sample,
                languages[sample_id],
                use_language_query=bool(config["training"].get("use_language_query", True)),
            )
            language_output = output
            if language_model is not None:
                language_output = language_model.forward_sample(
                    sample,
                    languages[sample_id],
                    use_language_query=bool(
                        config["training"].get("use_language_query", True)
                    ),
                )
            xyz = sample.raw_xyz.numpy().astype(np.float32, copy=False)
            truth = sample.labels.numpy().astype(np.int64, copy=False)
            prediction = (
                output.prediction["raw_prediction"].cpu().numpy().astype(np.int64, copy=False)
            )
            probability = np.nan_to_num(
                output.prediction["raw_probability"].float().cpu().numpy(),
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ).astype(np.float32, copy=False)
            update_confusion(confusion, truth, prediction, class_count)
            truth_parts.append(truth)
            probability_parts.append(probability)
            auxiliary.update(language_output, languages[sample_id], prediction)
            loss_sums["Lseg"] += float(output.losses["Lseg"].item())
            loss_sums["Lpresence"] += float(
                language_output.losses["Lpresence"].item()
            )
            loss_sums["Lanswer"] += float(language_output.losses["Lanswer"].item())

            cloud_confusion = np.zeros((class_count, class_count), dtype=np.int64)
            update_confusion(cloud_confusion, truth, prediction, class_count)
            cloud_raw = aggregate_metrics(cloud_confusion)
            cloud_reported = add_reported_metrics(cloud_raw, reporting)
            language_record = languages[sample_id]
            presence_probability = (
                language_output.c["presence_probability"]
                .detach()
                .float()
                .cpu()
                .numpy()
                .reshape(-1)
            )
            presence_ids = np.flatnonzero(
                presence_probability >= float(config.get("c3", {}).get("threshold", 0.5))
            ).tolist()
            generated_answer = ""
            generated_ids: list[int] = []
            generated_exact = None
            if not args.skip_language_generation:
                generator = language_model.c if language_model is not None else model.c
                generated_answer, generated_ids = generator.generate_scene_answer(
                    language_output.c["c1"].e3d,
                    str(language_record["question"]),
                    max_new_tokens=32,
                    min_new_tokens=8,
                )
                generated_exact = normalized_answer(generated_answer) == normalized_answer(
                    str(language_record["answer_gt"])
                )
                generated_answer_matches += int(generated_exact)
            answer_record = {
                "sample_id": sample_id,
                "question": language_record["question"],
                "generated_answer": generated_answer,
                "answer_gt": language_record["answer_gt"],
                "generated_token_ids": generated_ids,
                "generated_exact_match": generated_exact,
                "presence_probability": presence_probability.tolist(),
                "presence_class_ids": presence_ids,
                "presence_class_names": [config["class_names"][item] for item in presence_ids],
                "presence_gt": language_record["class_presence_vector_gt"],
                "segmentation_answer_gt_cannot_affect_query": True,
            }
            answer_records.append(answer_record)
            sample_dir = cloud_dir / sample_id
            sample_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                sample_dir / "prediction.npz",
                prediction=prediction.astype(np.uint8),
                probability=probability.astype(np.float16),
            )
            if not args.no_visuals:
                confidence = probability[np.arange(probability.shape[0]), prediction]
                write_binary_result_ply(
                    sample_dir / "prediction.ply", xyz, truth, prediction, confidence
                )
                save_cloud_comparison(
                    sample_dir / "gt_prediction_errors.png",
                    xyz,
                    truth,
                    prediction,
                    sample_id,
                )
            write_json(
                sample_dir / "metrics.json",
                {
                    **cloud_reported,
                    "sample_id": sample_id,
                    "source_abspath": record["source_abspath"],
                    "point_count": int(xyz.shape[0]),
                    "language": answer_record,
                },
            )
            cloud_rows.append(
                [
                    sample_id,
                    int(xyz.shape[0]),
                    cloud_reported["oa"],
                    cloud_reported["macc"],
                    cloud_reported["miou"],
                    cloud_reported["defect_miou"],
                    cloud_reported["miou_OF3D"],
                    cloud_reported["defect_miou_OF3D"],
                ]
            )
            running = aggregate_metrics(confusion)
            progress.set_postfix(
                mIoU=f"{reported_metric_value(running, 'miou', reporting):.2f}",
                defect=f"{reported_metric_value(running, 'defect_miou', reporting):.2f}",
            )
            if language_model is not None:
                del language_output
            del output, sample

    raw_metrics = aggregate_metrics(confusion)
    truth_all = np.concatenate(truth_parts)
    probability_all = np.concatenate(probability_parts)
    ap_per_class = []
    for class_index in range(class_count):
        binary_truth = truth_all == class_index
        ap_per_class.append(
            float(
                average_precision_score(binary_truth, probability_all[:, class_index])
                * 100.0
            )
            if binary_truth.any()
            else 0.0
        )
    raw_metrics.update(
        {
            "ap_per_class": ap_per_class,
            "map": float(np.mean(ap_per_class)),
            "defect_map": float(ap_per_class[1]),
            "losses": {
                owner: loss_sums[owner] / max(len(records), 1) for owner in OWNER_ORDER
            },
            "auxiliary": auxiliary.finalize(
                loss_sums[LOSS_ANSWER] / max(len(records), 1)
            ),
            "cloud_count": len(records),
            "free_generation": {
                "enabled": not args.skip_language_generation,
                "exact_match": (
                    100.0 * generated_answer_matches / max(len(records), 1)
                    if not args.skip_language_generation
                    else None
                ),
                "answer_count": len(answer_records),
            },
        }
    )
    reported_metrics = add_reported_metrics(raw_metrics, reporting)
    elapsed = time.perf_counter() - start
    print_segmentation_metrics("[ZB3D TEST]", raw_metrics, reporting)
    print_auxiliary_metrics("[ZB3D TEST]", raw_metrics["auxiliary"])
    if not args.skip_language_generation:
        print(
            f"[ZB3D TEST] free-generation answer exact="
            f"{raw_metrics['free_generation']['exact_match']:.2f}"
        )
    print(f"[ZB3D TEST] Complete in {elapsed / 60.0:.1f} min")
    print(f"[ZB3D TEST] Results: {output_dir}")

    class_names = list(config["class_names"])
    write_json(
        output_dir / "test_metrics.json",
        {
            **reported_metrics,
            "checkpoint": str(args.checkpoint),
            "checkpoint_epoch": int(checkpoint["epoch"]),
            "language_checkpoint": str(args.language_checkpoint)
            if args.language_checkpoint is not None
            else str(args.checkpoint),
            "language_checkpoint_epoch": int(language_checkpoint["epoch"]),
            "split": "fixed_test_90",
            "coverage": 1,
            "elapsed_seconds": elapsed,
            "results_dir": str(output_dir),
        },
    )
    write_csv(
        output_dir / "per_class_metrics.csv",
        [
            "class_id",
            "class_name",
            "IoU",
            "AP",
            "Precision",
            "Recall",
            "F1",
            "GT_ratio",
            "Pred_ratio",
        ],
        [
            [
                index,
                class_name,
                raw_metrics["iou_per_class"][index],
                raw_metrics["ap_per_class"][index],
                raw_metrics["precision_per_class"][index],
                raw_metrics["recall_per_class"][index],
                raw_metrics["f1_per_class"][index],
                raw_metrics["gt_ratio_per_class"][index],
                raw_metrics["pred_ratio_per_class"][index],
            ]
            for index, class_name in enumerate(class_names)
        ],
    )
    write_csv(
        output_dir / "confusion_matrix.csv",
        ["GT\\Pred", *class_names],
        [[class_name, *row.tolist()] for class_name, row in zip(class_names, confusion)],
    )
    write_csv(
        output_dir / "per_cloud_metrics.csv",
        [
            "sample_id",
            "point_count",
            "OA",
            "mAcc",
            "mIoU",
            "defect_mIoU",
            "mIoU_OF3D",
            "defect_mIoU_OF3D",
        ],
        cloud_rows,
    )
    with (output_dir / "language_answers.jsonl").open("w", encoding="utf-8") as handle:
        for record in answer_records:
            handle.write(json.dumps(json_ready(record), ensure_ascii=False) + "\n")
    write_csv(
        output_dir / "language_answers.csv",
        [
            "sample_id",
            "question",
            "generated_answer",
            "answer_gt",
            "generated_exact_match",
            "presence_class_names",
        ],
        [
            [
                record["sample_id"],
                record["question"],
                record["generated_answer"],
                record["answer_gt"],
                record["generated_exact_match"],
                ", ".join(record["presence_class_names"]),
            ]
            for record in answer_records
        ],
    )
    save_dataset_figures(output_dir, class_names, raw_metrics, reported_metrics)
    (output_dir / "RESULTS.txt").write_text(
        "\n".join(
            [
                "ZB3D RSRD fixed complete Test-90",
                f"checkpoint={args.checkpoint}",
                f"checkpoint_epoch={int(checkpoint['epoch'])}",
                f"OA={reported_metrics['oa']:.4f}",
                f"mAcc={reported_metrics['macc']:.4f}",
                f"mIoU={reported_metrics['miou']:.4f}",
                f"defect_mIoU={reported_metrics['defect_miou']:.4f}",
                f"mAP={reported_metrics['map']:.4f}",
                f"defect_mAP={reported_metrics['defect_map']:.4f}",
                f"presence_macro_F1={reported_metrics['auxiliary']['presence_macro_f1']:.4f}",
                f"answer_token_accuracy={reported_metrics['auxiliary']['answer_token_accuracy']:.4f}",
                f"answer_sequence_exact_match={reported_metrics['auxiliary']['answer_sequence_exact_match']:.4f}",
                f"free_generation_exact_match={reported_metrics['free_generation']['exact_match']}",
                f"elapsed_seconds={elapsed:.3f}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()



