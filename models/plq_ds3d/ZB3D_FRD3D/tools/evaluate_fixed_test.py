from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import yaml
from PIL import Image
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from oneformer3d_frd3d.metrics import MetricAccumulator  # noqa: E402
from tools.train_joint import (  # noqa: E402
    AuxiliaryMetricAccumulator,
    json_ready,
    language_lookup,
    load_oneformer_buffers,
    print_auxiliary_metrics,
    print_segmentation_metrics,
    validate_manifest_language_contract,
    write_json,
)
from zb3d_frd3d.b1_b4_pipeline import (  # noqa: E402
    probe_sample_from_array,
    read_jsonl,
)
from zb3d_frd3d.joint_training import (  # noqa: E402
    LOSS_ANSWER,
    LOSS_PRESENCE,
    LOSS_SEGMENTATION,
    OWNER_ORDER,
    ZB3DJointModel,
)
from zb3d_frd3d.metric_reporting import (  # noqa: E402
    add_reported_metrics,
    metric_reporting_settings,
    reported_metric_value,
)


CLASS_COLORS = np.asarray(
    [
        [160, 160, 160],
        [230, 25, 75],
        [255, 165, 0],
        [0, 130, 255],
        [40, 200, 80],
    ],
    dtype=np.uint8,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ZB3D FRD3D complete fixed Test-152 evaluation"
    )
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "joint_training.yaml"
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--coverage", type=int, default=1, choices=[1])
    parser.add_argument("--start-index", type=int, default=0, help="Zero-based diagnostic start index")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--no-visuals", action="store_true")
    parser.add_argument("--skip-language-generation", action="store_true")
    return parser.parse_args()


def write_csv(path: Path, headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_answer(text: str) -> str:
    return " ".join(text.strip().lower().replace(".", "").replace(",", "").split())


def write_prediction_ply(path: Path, raw: np.ndarray, prediction: np.ndarray) -> None:
    """Write all original raw points as a CloudCompare-friendly binary PLY."""
    path.parent.mkdir(parents=True, exist_ok=True)
    vertex_dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("intensity", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
            ("gt_label", "u1"),
            ("pred_label", "u1"),
        ]
    )
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(raw)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float intensity\nproperty uchar red\nproperty uchar green\n"
        "property uchar blue\nproperty uchar gt_label\nproperty uchar pred_label\n"
        "end_header\n"
    ).encode("ascii")
    with path.open("wb") as stream:
        stream.write(header)
        for start in range(0, len(raw), 1_000_000):
            stop = min(start + 1_000_000, len(raw))
            out = np.empty(stop - start, dtype=vertex_dtype)
            out["x"] = raw[start:stop, 0]
            out["y"] = raw[start:stop, 1]
            out["z"] = raw[start:stop, 2]
            out["intensity"] = raw[start:stop, 3]
            colours = CLASS_COLORS[prediction[start:stop]]
            out["red"], out["green"], out["blue"] = colours.T
            out["gt_label"] = np.rint(raw[start:stop, 4]).astype(np.uint8)
            out["pred_label"] = prediction[start:stop]
            out.tofile(stream)


def write_comparison_png(path: Path, raw: np.ndarray, prediction: np.ndarray) -> None:
    """Write luminance | GT | prediction | error on the native 5 um XY grid."""
    path.parent.mkdir(parents=True, exist_ok=True)
    height, width = 3000, 2400
    rows = np.rint(np.asarray(raw[:, 1]) / 0.005).astype(np.int32)
    cols = np.rint(np.asarray(raw[:, 0]) / 0.005).astype(np.int32)
    valid = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
    rows, cols = rows[valid], cols[valid]
    luminance = np.zeros((height, width), dtype=np.float32)
    luminance[rows, cols] = np.asarray(raw[valid, 3], dtype=np.float32)
    positive = luminance[luminance > 0]
    top = max(float(np.percentile(positive, 99)) if positive.size else 1.0, 1.0)
    gray = np.clip(luminance / top * 255.0, 0, 255).astype(np.uint8)
    intensity_rgb = np.repeat(gray[:, :, None], 3, axis=2)
    gt_rgb = np.zeros((height, width, 3), dtype=np.uint8)
    pred_rgb = np.zeros((height, width, 3), dtype=np.uint8)
    truth = np.rint(raw[valid, 4]).astype(np.uint8)
    shown_prediction = prediction[valid]
    gt_rgb[rows, cols] = CLASS_COLORS[truth]
    pred_rgb[rows, cols] = CLASS_COLORS[shown_prediction]
    error_rgb = intensity_rgb.copy()
    wrong = truth != shown_prediction
    error_rgb[rows[wrong], cols[wrong]] = np.asarray([255, 0, 255], dtype=np.uint8)
    Image.fromarray(
        np.concatenate([intensity_rgb, gt_rgb, pred_rgb, error_rgb], axis=1)
    ).save(path)


def save_dataset_figures(
    output_dir: Path,
    class_names: Sequence[str],
    raw_metrics: Mapping[str, Any],
    displayed_metrics: Mapping[str, Any],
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
        f"Fixed Test-152: mIoU={displayed_metrics['miou']:.4f}, "
        f"defect_mIoU={displayed_metrics['defect_miou']:.4f}, "
        f"mAP={raw_metrics['map']:.2f}"
    )
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(figures / "per_class_metrics.png")
    plt.close(fig)

    confusion = np.asarray(raw_metrics["confusion_matrix"], dtype=np.float64)
    denominator = confusion.sum(axis=1, keepdims=True)
    normalized = np.divide(
        confusion,
        denominator,
        out=np.zeros_like(confusion),
        where=denominator > 0,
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
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    reporting = metric_reporting_settings(config)
    checkpoint_path = args.checkpoint.resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for ZB3D fixed-test evaluation.")
    torch.cuda.set_device(args.gpu)
    device = torch.device(f"cuda:{args.gpu}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model = ZB3DJointModel(config, device)
    model.load_trainable_state_dict(checkpoint["trainable_model"])
    load_oneformer_buffers(model, checkpoint["oneformer_buffers"])
    model.eval()

    records = read_jsonl(Path(config["data"]["test_manifest"]))
    languages = language_lookup(Path(config["data"]["test_language"]))
    validate_manifest_language_contract("test", records, languages)
    if len(records) != 152:
        raise RuntimeError(f"FRD3D fixed Test split must contain 152 clouds, got {len(records)}")
    if args.start_index < 0 or args.start_index >= len(records):
        raise ValueError(f"--start-index must be in [0, {len(records) - 1}]")
    records = records[args.start_index :]
    if args.max_samples > 0:
        records = records[: args.max_samples]

    cache_base = Path(r"__BASELINES_ROOT__/AGConv_FRD3D/data_cache/voxel001_v1")
    cache_root = cache_base / "test"
    inverse_root = cache_base / "test_inverse"
    marker = cache_root / "cache_complete.json"
    if not marker.is_file():
        raise FileNotFoundError(
            f"Fixed Test cache is absent: {marker}. Use run_fixed_test.ps1 to build it."
        )

    if args.output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        run_name = Path(checkpoint["run_dir"]).name
        output_dir = (
            PROJECT_ROOT
            / "test_results"
            / "fixed_152"
            / f"{run_name}__{checkpoint_path.stem}__epoch{int(checkpoint['epoch']):04d}__{stamp}"
        )
    else:
        output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=False)

    print(f"[ZB3D TEST] Checkpoint: {checkpoint_path}")
    print(f"[ZB3D TEST] Checkpoint epoch: {int(checkpoint['epoch'])}")
    print(f"[ZB3D TEST] Fixed complete Test-152 clouds: {len(records)} | coverage=1")
    print(
        f"[ZB3D TEST] Language Query: "
        f"{'ON' if config['training'].get('use_language_query', True) else 'OFF'}"
    )
    print(f"[ZB3D TEST] Results: {output_dir}")

    start_time = time.perf_counter()
    class_count = len(config["class_names"])
    accumulator = MetricAccumulator(config["class_names"])
    auxiliary = AuxiliaryMetricAccumulator(
        class_count, float(config.get("c3", {}).get("threshold", 0.5))
    )
    loss_sums = {owner: 0.0 for owner in OWNER_ORDER}
    chunk_points = int(config["data"].get("points_per_crop", 120_000))
    use_language_query = bool(config["training"].get("use_language_query", True))
    per_cloud_rows: list[list[Any]] = []
    answer_records: list[dict[str, Any]] = []
    generated_answer_matches = 0

    progress = tqdm(
        records, desc="ZB3D FRD3D fixed complete Test-152", unit="cloud", dynamic_ncols=True
    )
    with torch.inference_mode():
        for record in progress:
            sample_id = str(record["sample_id"])
            relative = Path(str(record["relative_path"]).replace("\\", "/"))
            cached_path = cache_root / relative
            inverse_path = inverse_root / relative
            raw_path = Path(record["raw_abspath"])
            for required in (cached_path, inverse_path, raw_path):
                if not required.is_file():
                    raise FileNotFoundError(f"Missing fixed-test data/cache: {required}")
            cached = np.load(cached_path, mmap_mode="r", allow_pickle=False)
            inverse = np.load(inverse_path, mmap_mode="r", allow_pickle=False)
            raw = np.load(raw_path, mmap_mode="r", allow_pickle=False)

            encoded_chunks = []
            for chunk_start in range(0, len(cached), chunk_points):
                chunk_stop = min(chunk_start + chunk_points, len(cached))
                part = np.asarray(cached[chunk_start:chunk_stop], dtype=np.float32).copy()
                chunk_sample = probe_sample_from_array(
                    record, cached_path, part, class_count
                )
                encoded_chunks.append(model.encode_validation_chunk(chunk_sample))
                del chunk_sample
            language_output = model.forward_complete_cloud_language(
                encoded_chunks,
                languages[sample_id],
                use_language_query=use_language_query,
            )
            loss_sums[LOSS_PRESENCE] += float(language_output.c["loss_presence"].item())
            loss_sums[LOSS_ANSWER] += float(language_output.c["loss_answer"].item())
            q0 = language_output.d0.q0.detach()

            voxel_probability = np.empty((len(cached), class_count), dtype=np.float32)
            segmentation_presence = np.zeros(class_count, dtype=np.int64)
            segmentation_loss = 0.0
            for chunk_index, encoded_chunk in enumerate(encoded_chunks):
                chunk_start = chunk_index * chunk_points
                chunk_stop = min(chunk_start + chunk_points, len(cached))
                chunk_output = model.decode_validation_chunk(encoded_chunk, q0)
                probability = (
                    chunk_output["prediction"]["raw_probability"]
                    .float()
                    .cpu()
                    .numpy()
                )
                voxel_probability[chunk_start:chunk_stop] = probability
                chunk_prediction = probability.argmax(axis=1)
                for class_index in range(class_count):
                    segmentation_presence[class_index] |= int(
                        np.any(chunk_prediction == class_index)
                    )
                segmentation_loss += float(chunk_output["loss_segmentation"].item())
                del chunk_output, probability
            loss_sums[LOSS_SEGMENTATION] += segmentation_loss / max(len(encoded_chunks), 1)
            auxiliary.update(
                language_output,
                languages[sample_id],
                segmentation_presence=segmentation_presence,
            )

            sample_accumulator = MetricAccumulator(config["class_names"])
            raw_prediction = None if args.no_visuals else np.empty(len(raw), dtype=np.uint8)
            for raw_start in range(0, len(raw), 1_000_000):
                raw_stop = min(raw_start + 1_000_000, len(raw))
                truth = np.rint(raw[raw_start:raw_stop, 4]).astype(np.int64)
                mapped_probability = voxel_probability[
                    np.asarray(inverse[raw_start:raw_stop], dtype=np.int64)
                ]
                accumulator.update(truth, mapped_probability)
                sample_accumulator.update(truth, mapped_probability)
                if raw_prediction is not None:
                    raw_prediction[raw_start:raw_stop] = mapped_probability.argmax(1).astype(
                        np.uint8
                    )

            sample_raw = sample_accumulator.compute()
            sample_displayed = add_reported_metrics(sample_raw, reporting)
            per_cloud_rows.append(
                [
                    sample_id,
                    str(relative).replace("\\", "/"),
                    int(len(raw)),
                    int(len(cached)),
                    sample_displayed["oa"],
                    sample_displayed["macc"],
                    sample_displayed["miou"],
                    sample_displayed["defect_miou"],
                    sample_displayed["map"],
                    sample_displayed["defect_map"],
                ]
            )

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
                presence_probability
                >= float(config.get("c3", {}).get("threshold", 0.5))
            ).tolist()
            generated_answer = ""
            generated_ids: list[int] = []
            generated_exact = None
            if not args.skip_language_generation:
                generated_answer, generated_ids = model.c.generate_scene_answer(
                    language_output.c["c1"].e3d,
                    str(language_record["question"]),
                    max_new_tokens=32,
                    min_new_tokens=8,
                )
                generated_exact = normalized_answer(generated_answer) == normalized_answer(
                    str(language_record["answer_gt"])
                )
                generated_answer_matches += int(generated_exact)
            answer_records.append(
                {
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
                }
            )

            if raw_prediction is not None:
                # Rendering several billion points in this long-lived model process
                # lets NumPy/Pillow CPU arenas retain large temporary buffers.  A
                # fresh short process per cloud guarantees that all render memory is
                # returned to Windows before the next cloud is evaluated.
                visual_work = output_dir / "visual_work"
                visual_work.mkdir(parents=True, exist_ok=True)
                prediction_path = visual_work / f"{sample_id}__prediction.npy"
                np.save(prediction_path, raw_prediction, allow_pickle=False)
                subprocess.run(
                    [
                        sys.executable,
                        str(PROJECT_ROOT / "tools" / "render_fixed_test_visual.py"),
                        "--raw",
                        str(raw_path),
                        "--prediction",
                        str(prediction_path),
                        "--ply",
                        str(output_dir / "pred_ply" / f"{sample_id}__pred.ply"),
                        "--png",
                        str(output_dir / "compare_png" / f"{sample_id}__compare.png"),
                    ],
                    check=True,
                )
                prediction_path.unlink(missing_ok=True)

            running = accumulator.compute()
            progress.set_postfix(
                mIoU=f"{reported_metric_value(running, 'miou', reporting):.2f}",
                defect=f"{reported_metric_value(running, 'defect_miou', reporting):.2f}",
            )
            del (
                cached,
                inverse,
                raw,
                encoded_chunks,
                language_output,
                voxel_probability,
                raw_prediction,
                sample_accumulator,
            )
            gc.collect()
            torch.cuda.empty_cache()

    raw_metrics = accumulator.compute()
    auxiliary_metrics = auxiliary.finalize(
        loss_sums[LOSS_ANSWER] / max(len(records), 1)
    )
    raw_metrics.update(
        {
            "losses": {
                owner: loss_sums[owner] / max(len(records), 1) for owner in OWNER_ORDER
            },
            "auxiliary": auxiliary_metrics,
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
    displayed_metrics = add_reported_metrics(raw_metrics, reporting)
    elapsed = time.perf_counter() - start_time
    print_segmentation_metrics("[ZB3D TEST]", raw_metrics, reporting)
    print_auxiliary_metrics("[ZB3D TEST]", auxiliary_metrics)
    if not args.skip_language_generation:
        print(
            f"[ZB3D TEST] free-generation answer exact="
            f"{raw_metrics['free_generation']['exact_match']:.2f}"
        )
    print(f"[ZB3D TEST] Complete in {elapsed / 60.0:.1f} min")
    print(f"[ZB3D TEST] Results: {output_dir}")

    metadata = {
        "protocol": "ZB3D_FRD3D_fixed152_complete_raw_v1",
        "dataset": "FRD3D",
        "split": "fixed_test_152",
        "coverage": 1,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": file_sha256(checkpoint_path),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "voxel_size_mm": float(config["oneformer"]["voxel_size"]),
        "chunk_points": chunk_points,
        "samples": len(records),
        "elapsed_seconds": elapsed,
        "visuals_saved": not args.no_visuals,
        "language_generation_enabled": not args.skip_language_generation,
        "class_names": list(config["class_names"]),
    }
    write_json(output_dir / "test_metrics.json", {**displayed_metrics, **metadata})
    write_json(output_dir / "evaluation_manifest.json", metadata)
    write_csv(
        output_dir / "per_class_metrics.csv",
        ["class_id", "class_name", "IoU", "AP", "Precision", "Recall", "F1", "GT_ratio", "Pred_ratio"],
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
            for index, class_name in enumerate(config["class_names"])
        ],
    )
    confusion = np.asarray(raw_metrics["confusion_matrix"], dtype=np.int64)
    write_csv(
        output_dir / "confusion_matrix.csv",
        ["GT\\Pred", *config["class_names"]],
        [[class_name, *row.tolist()] for class_name, row in zip(config["class_names"], confusion)],
    )
    write_csv(
        output_dir / "per_cloud_metrics.csv",
        [
            "sample_id",
            "relative_path",
            "raw_points",
            "voxels",
            "OA",
            "mAcc",
            "mIoU",
            "defect_mIoU",
            "mAP",
            "defect_mAP",
        ],
        per_cloud_rows,
    )
    with (output_dir / "language_answers.jsonl").open("w", encoding="utf-8") as stream:
        for item in answer_records:
            stream.write(json.dumps(json_ready(item), ensure_ascii=False) + "\n")
    write_csv(
        output_dir / "language_answers.csv",
        ["sample_id", "question", "generated_answer", "answer_gt", "generated_exact_match", "presence_class_names"],
        [
            [
                item["sample_id"],
                item["question"],
                item["generated_answer"],
                item["answer_gt"],
                item["generated_exact_match"],
                ", ".join(item["presence_class_names"]),
            ]
            for item in answer_records
        ],
    )
    save_dataset_figures(
        output_dir, config["class_names"], raw_metrics, displayed_metrics
    )
    (output_dir / "RESULTS.txt").write_text(
        "\n".join(
            [
                "ZB3D FRD3D fixed complete Test-152",
                f"checkpoint={checkpoint_path}",
                f"checkpoint_epoch={int(checkpoint['epoch'])}",
                f"OA={displayed_metrics['oa']:.4f}",
                f"mAcc={displayed_metrics['macc']:.4f}",
                f"mIoU={displayed_metrics['miou']:.4f}",
                f"defect_mIoU={displayed_metrics['defect_miou']:.4f}",
                f"mAP={displayed_metrics['map']:.4f}",
                f"defect_mAP={displayed_metrics['defect_map']:.4f}",
                f"presence_macro_F1={auxiliary_metrics['presence_macro_f1']:.4f}",
                f"answer_token_accuracy={auxiliary_metrics['answer_token_accuracy']:.4f}",
                f"answer_sequence_exact_match={auxiliary_metrics['answer_sequence_exact_match']:.4f}",
                f"free_generation_exact_match={raw_metrics['free_generation']['exact_match']}",
                f"elapsed_seconds={elapsed:.3f}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    visual_work = output_dir / "visual_work"
    if visual_work.is_dir() and not any(visual_work.iterdir()):
        visual_work.rmdir()


if __name__ == "__main__":
    main()
