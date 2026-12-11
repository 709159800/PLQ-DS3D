from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Mapping, Sequence, Tuple

import numpy as np
import torch
import yaml
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.train_joint import load_oneformer_buffers, write_json  # noqa: E402
from zb3d_frd3d.b1_b4_pipeline import probe_sample_from_array, read_jsonl  # noqa: E402
from zb3d_frd3d.e1_e9_pipeline import (  # noqa: E402
    GroundedQASession,
    build_class_inventory,
    build_evidence,
    extract_class_instances,
    measure_instances,
)
from zb3d_frd3d.joint_training import ZB3DJointModel  # noqa: E402


CLASS_COLOURS = np.asarray(
    [
        [160, 160, 160],
        [230, 25, 75],
        [255, 165, 0],
        [0, 130, 255],
        [40, 200, 80],
    ],
    dtype=np.uint8,
)
SHARED_EVAL_CACHE = Path(r"__BASELINES_ROOT__/AGConv_FRD3D/data_cache/voxel001_v1")
LUMINANCE_P1 = 54.0
LUMINANCE_P99 = 809.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ZB3D-FRD3D dual-checkpoint single-cloud interactive inference"
    )
    parser.add_argument("--input-cloud", type=Path, required=True)
    parser.add_argument("--segmentation-checkpoint", type=Path, required=True)
    parser.add_argument("--language-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "joint_training.yaml"
    )
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--initial-question", type=str, default="What defect categories are present?")
    return parser.parse_args()


def load_checkpoint_into_model(
    model: ZB3DJointModel,
    path: Path,
    *,
    expected_config_sha256: str | None = None,
    expected_parameter_names: set[str] | None = None,
    expected_buffer_names: set[str] | None = None,
) -> Dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    parameter_names = set(checkpoint["trainable_model"])
    buffer_names = set(checkpoint["oneformer_buffers"])
    config_sha256 = str(checkpoint.get("config_sha256", ""))
    if expected_config_sha256 is not None and config_sha256 != expected_config_sha256:
        raise RuntimeError(
            "Segmentation/language checkpoint config mismatch: "
            f"expected {expected_config_sha256}, got {config_sha256} from {path}"
        )
    if expected_parameter_names is not None and parameter_names != expected_parameter_names:
        raise RuntimeError("Segmentation/language trainable parameter names do not match.")
    if expected_buffer_names is not None and buffer_names != expected_buffer_names:
        raise RuntimeError("Segmentation/language OneFormer buffer names do not match.")
    model.load_trainable_state_dict(checkpoint["trainable_model"])
    load_oneformer_buffers(model, checkpoint["oneformer_buffers"])
    return {
        "epoch": int(checkpoint["epoch"]),
        "config_sha256": config_sha256,
        "parameter_names": parameter_names,
        "buffer_names": buffer_names,
    }


def load_raw_cloud(path: Path) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() != ".npy":
        raise ValueError("ZB3D-FRD3D accepts processed .npy point clouds, not raw TIFF/PNG files.")
    raw = np.load(path, mmap_mode="r", allow_pickle=False)
    if raw.ndim != 2 or raw.shape[1] not in (4, 5):
        raise ValueError(
            f"Expected [N,4/5] = x,y,z,luminance[,label], got {raw.shape} from {path}"
        )
    if not np.isfinite(np.asarray(raw[: min(len(raw), 1_000_000), :4])).all():
        raise FloatingPointError(f"Input XYZ/luminance contains NaN or Inf: {path}")
    return raw


def normalized_path(path: Path) -> str:
    return str(path.resolve()).casefold()


def find_manifest_record(path: Path, config: Mapping[str, Any]) -> Tuple[str, Dict[str, Any]] | None:
    target = normalized_path(path)
    for split in ("train", "val", "test"):
        manifest = Path(config["data"][f"{split}_manifest"])
        for record in read_jsonl(manifest):
            candidates = [record.get("raw_abspath", ""), record.get("source_abspath", "")]
            if any(item and normalized_path(Path(item)) == target for item in candidates):
                return split, record
    return None


def fnv_hash_vec(array: np.ndarray) -> np.ndarray:
    values = np.asarray(array).copy()
    values -= values.min(axis=0)
    values = values.astype(np.uint64, copy=False)
    result = np.full(values.shape[0], np.uint64(14695981039346656037), dtype=np.uint64)
    for column in range(values.shape[1]):
        result *= np.uint64(1099511628211)
        result = np.bitwise_xor(result, values[:, column])
    return result


def build_temporary_cache(raw: np.ndarray, output_dir: Path, voxel_size: float) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    print("[ZB3D] No matching fixed Val/Test cache; building a deterministic 0.01 mm cache...")
    coord = np.asarray(raw[:, :3], dtype=np.float32).copy()
    coord -= coord.min(axis=0, keepdims=True)
    discrete = np.floor(coord / float(voxel_size))
    keys = fnv_hash_vec(discrete)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    _, inverse_sorted, counts = np.unique(
        sorted_keys, return_inverse=True, return_counts=True
    )
    starts = np.cumsum(np.insert(counts, 0, 0))[:-1]
    representative = order[starts]
    selected = np.asarray(raw[representative, :4], dtype=np.float32)
    cached = np.zeros((len(representative), 5), dtype=np.float32)
    cached[:, :4] = selected
    cached[:, 3] = np.clip(
        (cached[:, 3] - LUMINANCE_P1) / (LUMINANCE_P99 - LUMINANCE_P1), 0.0, 1.0
    )
    y_order = np.argsort(cached[:, 1], kind="stable")
    cached = np.ascontiguousarray(cached[y_order])
    old_to_new = np.empty(len(y_order), dtype=np.int32)
    old_to_new[y_order] = np.arange(len(y_order), dtype=np.int32)
    inverse = np.empty(len(raw), dtype=np.int32)
    inverse[order] = old_to_new[inverse_sorted]
    cache_path = output_dir / "input_voxel001.npy"
    inverse_path = output_dir / "input_inverse.npy"
    np.save(cache_path, cached, allow_pickle=False)
    np.save(inverse_path, inverse, allow_pickle=False)
    audit = {
        "source": "built_for_this_inference",
        "voxel_size_mm": float(voxel_size),
        "raw_points": int(len(raw)),
        "cached_voxels": int(len(cached)),
        "cache_path": str(cache_path),
        "inverse_path": str(inverse_path),
    }
    del coord, discrete, keys, order, sorted_keys, inverse_sorted, counts, representative
    gc.collect()
    return cached, inverse, audit


def resolve_input_cache(
    path: Path,
    raw: np.ndarray,
    config: Mapping[str, Any],
    output_dir: Path,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    match = find_manifest_record(path, config)
    if match is not None:
        split, record = match
        if split in {"val", "test"}:
            relative = Path(str(record["relative_path"]).replace("\\", "/"))
            cache_path = SHARED_EVAL_CACHE / split / relative
            inverse_path = SHARED_EVAL_CACHE / f"{split}_inverse" / relative
            if cache_path.is_file() and inverse_path.is_file():
                cached = np.load(cache_path, mmap_mode="r", allow_pickle=False)
                inverse = np.load(inverse_path, mmap_mode="r", allow_pickle=False)
                if len(inverse) != len(raw):
                    raise ValueError("Shared inverse-map length does not match the selected raw cloud.")
                return cached, inverse, {
                    "source": f"shared_fixed_{split}_cache",
                    "split": split,
                    "sample_id": record["sample_id"],
                    "voxel_size_mm": float(config["oneformer"]["voxel_size"]),
                    "raw_points": int(len(raw)),
                    "cached_voxels": int(len(cached)),
                    "cache_path": str(cache_path),
                    "inverse_path": str(inverse_path),
                }
    return build_temporary_cache(
        raw, output_dir, float(config["oneformer"]["voxel_size"])
    )


def dummy_language_record(class_count: int) -> Dict[str, Any]:
    return {
        "question": "What categories are present in this point cloud?",
        "answer_gt": "This point cloud contains background points only.",
        "class_presence_vector_gt": [1] + [0] * (class_count - 1),
    }


def encode_complete_cloud(
    model: ZB3DJointModel,
    cached: np.ndarray,
    record: Mapping[str, Any],
    source_path: Path,
    class_count: int,
    chunk_points: int,
) -> list[Any]:
    encoded_chunks = []
    for start in range(0, len(cached), chunk_points):
        stop = min(start + chunk_points, len(cached))
        part = np.asarray(cached[start:stop], dtype=np.float32).copy()
        part[:, 4] = 0.0  # Never expose optional GT labels to inference.
        sample = probe_sample_from_array(dict(record), source_path, part, class_count)
        encoded_chunks.append(model.encode_validation_chunk(sample))
        del sample, part
    return encoded_chunks


def run_complete_cloud(
    model: ZB3DJointModel,
    cached: np.ndarray,
    record: Mapping[str, Any],
    source_path: Path,
    config: Mapping[str, Any],
    *,
    decode: bool,
) -> Dict[str, Any]:
    class_count = len(config["class_names"])
    chunk_points = int(config["data"].get("points_per_crop", 120_000))
    encoded_chunks = encode_complete_cloud(
        model, cached, record, source_path, class_count, chunk_points
    )
    language_output = model.forward_complete_cloud_language(
        encoded_chunks,
        dummy_language_record(class_count),
        use_language_query=bool(config["training"].get("use_language_query", True)),
    )
    result = {
        "hcls": language_output.c["hcls"].detach().float().cpu().numpy(),
        "presence_probability": language_output.c["presence_probability"]
        .detach()
        .float()
        .cpu()
        .numpy()
        .reshape(-1),
        "alpha": language_output.c["alpha"].detach().float().cpu().numpy().reshape(-1),
    }
    if decode:
        q0 = language_output.d0.q0.detach()
        voxel_probability = np.empty((len(cached), class_count), dtype=np.float32)
        for chunk_index, encoded_chunk in enumerate(encoded_chunks):
            start = chunk_index * chunk_points
            stop = min(start + chunk_points, len(cached))
            decoded = model.decode_validation_chunk(encoded_chunk, q0)
            voxel_probability[start:stop] = (
                decoded["prediction"]["raw_probability"].float().cpu().numpy()
            )
            del decoded
        result["voxel_probability"] = voxel_probability
    del encoded_chunks, language_output
    gc.collect()
    torch.cuda.empty_cache()
    return result


def write_prediction_ply(
    path: Path,
    raw: np.ndarray,
    prediction: np.ndarray,
    confidence: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype(
        [
            ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("luminance", "<f4"),
            ("red", "u1"), ("green", "u1"), ("blue", "u1"),
            ("pred_label", "u1"), ("confidence", "<f4"),
        ]
    )
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(raw)}\n"
        "property float x\nproperty float y\nproperty float z\nproperty float luminance\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "property uchar pred_label\nproperty float confidence\nend_header\n"
    ).encode("ascii")
    with path.open("wb") as stream:
        stream.write(header)
        for start in range(0, len(raw), 1_000_000):
            stop = min(start + 1_000_000, len(raw))
            out = np.empty(stop - start, dtype=dtype)
            out["x"] = raw[start:stop, 0]
            out["y"] = raw[start:stop, 1]
            out["z"] = raw[start:stop, 2]
            out["luminance"] = raw[start:stop, 3]
            colours = CLASS_COLOURS[prediction[start:stop]]
            out["red"], out["green"], out["blue"] = colours.T
            out["pred_label"] = prediction[start:stop]
            out["confidence"] = confidence[start:stop]
            out.tofile(stream)


def write_prediction_png(path: Path, raw: np.ndarray, prediction: np.ndarray) -> None:
    height, width = 3000, 2400
    image = np.zeros((height, width, 3), dtype=np.uint8)
    for start in range(0, len(raw), 1_000_000):
        stop = min(start + 1_000_000, len(raw))
        rows = np.rint(np.asarray(raw[start:stop, 1]) / 0.005).astype(np.int32)
        cols = np.rint(np.asarray(raw[start:stop, 0]) / 0.005).astype(np.int32)
        valid = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
        image[rows[valid], cols[valid]] = CLASS_COLOURS[prediction[start:stop][valid]]
    Image.fromarray(image).save(path)


def write_measurements_csv(path: Path, measurements: Sequence[Any]) -> None:
    headers = [
        "instance_id", "class_id", "class_name", "point_count", "mean_confidence",
        "length_mm", "width_mm", "area_mm2", "max_depth_mm", "max_height_mm",
        "depression_volume_mm3", "protrusion_volume_mm3", "dominant_relief",
        "ring_points", "plane_rmse_mm",
    ]
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        for item in measurements:
            writer.writerow(
                [
                    item.instance_id, item.class_id, item.class_name, item.point_count,
                    item.mean_confidence, item.length_mm, item.width_mm, item.area_mm2,
                    item.max_depth_mm, item.max_height_mm, item.depression_volume_mm3,
                    item.protrusion_volume_mm3, item.dominant_relief,
                    item.reference_ring_points, item.plane_rmse_mm,
                ]
            )


def persist_session(path: Path, session: GroundedQASession, metadata: Dict[str, Any]) -> None:
    write_json(
        path,
        {
            **metadata,
            "history_contract": "Ht = H(t-1) + (Qt, At)",
            "turn_count": len(session.history),
            "history": session.history,
        },
    )


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for ZB3D-FRD3D interactive inference.")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    raw = load_raw_cloud(args.input_cloud)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir is not None
        else PROJECT_ROOT / "inference_results" / f"{stamp}-{args.input_cloud.stem}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    cached, inverse, cache_audit = resolve_input_cache(
        args.input_cloud, raw, config, output_dir
    )
    record = {
        "sample_id": args.input_cloud.stem,
        "source_abspath": str(args.input_cloud.resolve()),
    }

    model = ZB3DJointModel(config, device)
    segmentation_checkpoint = load_checkpoint_into_model(model, args.segmentation_checkpoint)
    model.eval()
    print(
        f"[ZB3D] Segmentation checkpoint epoch {segmentation_checkpoint['epoch']}: "
        f"{args.segmentation_checkpoint}"
    )
    print(
        f"[ZB3D] Input cloud: {args.input_cloud} | raw points={len(raw):,} | "
        f"voxel001={len(cached):,}"
    )
    print("[ZB3D] Pass 1/2: complete-cloud best-mIoU segmentation...")
    with torch.inference_mode():
        segmentation_state = run_complete_cloud(
            model, cached, record, args.input_cloud, config, decode=True
        )
    voxel_probability = segmentation_state.pop("voxel_probability")
    raw_probability = np.empty((len(raw), len(config["class_names"])), dtype=np.float16)
    for start in range(0, len(raw), 1_000_000):
        stop = min(start + 1_000_000, len(raw))
        raw_probability[start:stop] = voxel_probability[
            np.asarray(inverse[start:stop], dtype=np.int64)
        ].astype(np.float16)
    prediction = raw_probability.argmax(axis=1).astype(np.uint8)
    confidence = raw_probability[np.arange(len(raw)), prediction].astype(np.float32)
    del voxel_probability
    gc.collect()

    print("[ZB3D] Best-mIoU segmentation cached; second-pass masks will be discarded.")
    print("[ZB3D] Pass 2/2: loading the best validation-language checkpoint...")
    language_checkpoint = load_checkpoint_into_model(
        model,
        args.language_checkpoint,
        expected_config_sha256=segmentation_checkpoint["config_sha256"],
        expected_parameter_names=segmentation_checkpoint["parameter_names"],
        expected_buffer_names=segmentation_checkpoint["buffer_names"],
    )
    model.eval()
    with torch.inference_mode():
        language_state = run_complete_cloud(
            model, cached, record, args.input_cloud, config, decode=False
        )
    print(
        f"[ZB3D] Language checkpoint epoch {language_checkpoint['epoch']}: "
        f"{args.language_checkpoint}"
    )

    xyz = np.asarray(raw[:, :3], dtype=np.float32)
    probability_f32 = raw_probability.astype(np.float32)
    inventory = build_class_inventory(prediction, probability_f32, config["class_names"])
    _, instances, instance_audit = extract_class_instances(
        xyz,
        prediction,
        probability_f32,
        config["class_names"],
        radius_mm=0.09,
        min_points=5,
    )
    measurements, metrology_audit = measure_instances(
        xyz,
        prediction,
        instances,
        coordinate_scale=(1.0, 1.0, 1.0),
        ring_inner_mm=0.06,
        ring_outer_mm=0.35,
        min_ring_points=80,
    )
    metrology_audit.update(
        {
            "calibration_symbol": "theta_cal=(1,1,1)",
            "coordinate_unit": "mm",
            "instance_extraction": instance_audit,
            "input_cache": cache_audit,
        }
    )

    prediction_npz = output_dir / "prediction.npz"
    prediction_ply = output_dir / "prediction.ply"
    prediction_png = output_dir / "prediction_top.png"
    np.savez_compressed(
        prediction_npz,
        xyz=xyz,
        prediction=prediction,
        probability=raw_probability,
    )
    write_prediction_ply(prediction_ply, raw, prediction, confidence)
    write_prediction_png(prediction_png, raw, prediction)
    write_measurements_csv(output_dir / "metrology.csv", measurements)
    write_json(
        output_dir / "metrology.json",
        {"audit": metrology_audit, "instances": [asdict(item) for item in measurements]},
    )
    evidence = build_evidence(
        args.input_cloud.stem,
        inventory,
        measurements,
        None,
        {
            "mode": "dual_checkpoint_complete_cloud_language_residual",
            "segmentation_checkpoint_epoch": segmentation_checkpoint["epoch"],
            "language_checkpoint_epoch": language_checkpoint["epoch"],
            "segmentation_query_alpha": segmentation_state["alpha"].tolist(),
        },
        {
            "presence_probability": language_state["presence_probability"].tolist(),
            "checkpoint_epoch": language_checkpoint["epoch"],
        },
        None,
        {
            "prediction_npz": str(prediction_npz),
            "prediction_ply": str(prediction_ply),
            "prediction_png": str(prediction_png),
            "metrology_csv": str(output_dir / "metrology.csv"),
        },
        metrology_audit,
    )
    evidence["semantic_auxiliary"]["warning"] = (
        "The language state comes from the best validation-language checkpoint; "
        "the cached best-mIoU segmentation and deterministic measurements are authoritative."
    )
    write_json(output_dir / "Evidence_JSON.json", evidence)

    session = GroundedQASession(
        evidence=evidence,
        hcls=language_state["hcls"],
        qwen_runtime=model.c.qwen_runtime,
        device=device,
        hcls_scale=0.05,
        max_history_turns=12,
        max_new_tokens=96,
    )
    metadata = {
        "input_cloud": str(args.input_cloud.resolve()),
        "inference_strategy": "best_segmentation_then_best_validation_language",
        "segmentation_checkpoint": str(args.segmentation_checkpoint),
        "segmentation_checkpoint_epoch": segmentation_checkpoint["epoch"],
        "language_checkpoint": str(args.language_checkpoint),
        "language_checkpoint_epoch": language_checkpoint["epoch"],
        "language_query_enabled": bool(config["training"].get("use_language_query", True)),
        "result_directory": str(output_dir),
    }
    print(f"[ZB3D] Results saved: {output_dir}")
    print("[ZB3D] Detected: " + ", ".join(
        f"{item['class_name']}={item['point_count']}" for item in inventory
    ))
    first = session.ask(args.initial_question)
    print(f"ZB3D> {first['answer']}")
    persist_session(output_dir / "qa_session.json", session, metadata)
    print("[ZB3D] Continue asking in English. Type exit to finish.")
    while True:
        try:
            question = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            break
        turn = session.ask(question)
        print(f"ZB3D> {turn['answer']}")
        persist_session(output_dir / "qa_session.json", session, metadata)
    persist_session(output_dir / "qa_session.json", session, metadata)
    print(f"[ZB3D] Session saved: {output_dir}")


if __name__ == "__main__":
    main()
