from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Sequence

import numpy as np
import torch
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tools.train_joint import load_oneformer_buffers, write_json  # noqa: E402
from tools.prepare_dataset import read_binary_pcd_xyz_label  # noqa: E402
from zb3d_rsrd.b1_b4_pipeline import ProbeSample, save_top_view  # noqa: E402
from zb3d_rsrd.e1_e9_pipeline import (  # noqa: E402
    GroundedQASession,
    build_class_inventory,
    build_evidence,
    extract_class_instances,
    measure_instances,
)
from zb3d_rsrd.joint_training import ZB3DJointModel  # noqa: E402


CLASS_COLOURS = np.asarray(
    [
        [72, 127, 191],
        [224, 88, 74],
    ],
    dtype=np.uint8,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ZB3D single-cloud interactive inference")
    parser.add_argument("--input-cloud", type=Path, required=True)
    parser.add_argument("--segmentation-checkpoint", type=Path, required=True)
    parser.add_argument("--language-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "joint_training.yaml"
    )
    parser.add_argument(
        "--e-config", type=Path, default=PROJECT_ROOT / "configs" / "e_module.yaml"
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
        raise RuntimeError(
            "Segmentation/language trainable parameter mismatch: "
            f"missing={sorted(expected_parameter_names-parameter_names)}, "
            f"unexpected={sorted(parameter_names-expected_parameter_names)}"
        )
    if expected_buffer_names is not None and buffer_names != expected_buffer_names:
        raise RuntimeError(
            "Segmentation/language OneFormer buffer mismatch: "
            f"missing={sorted(expected_buffer_names-buffer_names)}, "
            f"unexpected={sorted(buffer_names-expected_buffer_names)}"
        )
    model.load_trainable_state_dict(checkpoint["trainable_model"])
    load_oneformer_buffers(model, checkpoint["oneformer_buffers"])
    return {
        "epoch": int(checkpoint["epoch"]),
        "config_sha256": config_sha256,
        "parameter_names": parameter_names,
        "buffer_names": buffer_names,
    }


def load_direct_cloud(path: Path) -> ProbeSample:
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".pcd":
        array = read_binary_pcd_xyz_label(path)
    elif path.suffix.lower() == ".npz":
        archive = np.load(path, allow_pickle=False)
        if "points" not in archive.files:
            raise KeyError(f"NPZ must contain a 'points' array; found {archive.files}")
        array = archive["points"]
    elif path.suffix.lower() == ".npy":
        array = np.load(path, allow_pickle=False)
    else:
        raise ValueError("ZB3D_RSRD accepts .pcd, .npz or .npy point clouds.")
    array = np.asarray(array, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] < 3:
        raise ValueError(
            f"Expected [N,3+] = x,y,z[,label], got {array.shape} from {path}"
        )
    if not np.isfinite(array[:, :3]).all():
        raise FloatingPointError(f"Input XYZ contains NaN or Inf: {path}")
    raw_xyz = array[:, :3].copy()
    # Match the frozen OneFormer3D_RSRD input contract exactly: the coordinate
    # stream remains aligned metric XYZ; B1 forms centered XYZ features.
    xyz = raw_xyz.astype(np.float32, copy=True)
    # Inference never consumes GT. Dummy Background labels only satisfy the
    # unchanged official training-forward interface while its losses are ignored.
    dummy = np.zeros(xyz.shape[0], dtype=np.int64)
    return ProbeSample(
        record={"sample_id": path.stem, "source_abspath": str(path)},
        source_path=path,
        raw_xyz=torch.from_numpy(raw_xyz.astype(np.float32, copy=False)),
        xyz=torch.from_numpy(xyz),
        labels=torch.from_numpy(dummy),
        raw_labels=torch.from_numpy(dummy.copy()),
    )


def write_prediction_ply(
    path: Path,
    xyz: np.ndarray,
    prediction: np.ndarray,
    confidence: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    prediction = prediction.astype(np.uint8, copy=False)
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
                ("pred_label", "u1"),
                ("confidence", "<f4"),
            ]
        ),
    )
    vertices["x"], vertices["y"], vertices["z"] = xyz.astype(np.float32).T
    vertices["red"], vertices["green"], vertices["blue"] = colours.T
    vertices["pred_label"] = prediction
    vertices["confidence"] = confidence.astype(np.float32)
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {xyz.shape[0]}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "property uchar pred_label\nproperty float confidence\nend_header\n"
    )
    with path.open("wb") as handle:
        handle.write(header.encode("ascii"))
        vertices.tofile(handle)


def write_measurements_csv(path: Path, measurements: Sequence[Any]) -> None:
    headers = [
        "instance_id",
        "class_id",
        "class_name",
        "point_count",
        "mean_confidence",
        "length_m",
        "width_m",
        "area_m2",
        "max_depth_m",
        "max_height_m",
        "depression_volume_m3",
        "protrusion_volume_m3",
        "dominant_relief",
        "ring_points",
        "plane_rmse_m",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for item in measurements:
            writer.writerow(
                [
                    item.instance_id,
                    item.class_id,
                    item.class_name,
                    item.point_count,
                    item.mean_confidence,
                    item.length_m,
                    item.width_m,
                    item.area_m2,
                    item.max_depth_m,
                    item.max_height_m,
                    item.depression_volume_m3,
                    item.protrusion_volume_m3,
                    item.dominant_relief,
                    item.reference_ring_points,
                    item.plane_rmse_m,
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
        raise RuntimeError("CUDA is required for ZB3D interactive inference.")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    e_config = yaml.safe_load(args.e_config.read_text(encoding="utf-8"))
    device = torch.device(f"cuda:{args.gpu}")
    torch.cuda.set_device(device)
    model = ZB3DJointModel(config, device)
    segmentation_checkpoint = load_checkpoint_into_model(
        model, args.segmentation_checkpoint
    )
    model.eval()
    sample = load_direct_cloud(args.input_cloud)
    if args.output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output_dir = PROJECT_ROOT / "inference_results" / f"{stamp}-{sample.source_path.stem}"
    else:
        output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=False)

    print(
        f"[ZB3D] Segmentation checkpoint epoch {segmentation_checkpoint['epoch']}: "
        f"{args.segmentation_checkpoint}"
    )
    print(f"[ZB3D] Input cloud: {args.input_cloud} | points={sample.xyz.shape[0]:,}")
    print("[ZB3D] Pass 1/2: running and caching best-mIoU segmentation...")
    dummy_language = {
        "question": "What categories are present in this point cloud?",
        "answer_gt": (
            "This point cloud contains background points only; "
            "no BumpPothole defect is present."
        ),
        "class_presence_vector_gt": [1, 0],
    }
    with torch.inference_mode():
        segmentation_output = model.forward_sample(
            sample,
            dummy_language,
            use_language_query=bool(config["training"].get("use_language_query", True)),
        )
    xyz = sample.raw_xyz.numpy().astype(np.float32, copy=False)
    prediction = (
        segmentation_output.prediction["raw_prediction"].cpu().numpy().astype(np.int64)
    )
    probability = (
        segmentation_output.prediction["raw_probability"]
        .float()
        .cpu()
        .numpy()
        .astype(np.float32)
    )
    segmentation_alpha = (
        segmentation_output.c["alpha"].detach().float().cpu().numpy().reshape(-1).tolist()
    )
    del segmentation_output
    gc.collect()
    torch.cuda.empty_cache()

    print("[ZB3D] Best-mIoU segmentation cached; it will not be recomputed or overwritten.")
    print("[ZB3D] Pass 2/2: loading the later language checkpoint...")
    language_checkpoint = load_checkpoint_into_model(
        model,
        args.language_checkpoint,
        expected_config_sha256=segmentation_checkpoint["config_sha256"],
        expected_parameter_names=segmentation_checkpoint["parameter_names"],
        expected_buffer_names=segmentation_checkpoint["buffer_names"],
    )
    model.eval()
    gc.collect()
    torch.cuda.empty_cache()
    print(
        f"[ZB3D] Language checkpoint epoch {language_checkpoint['epoch']}: "
        f"{args.language_checkpoint}"
    )
    print("[ZB3D] Building the later language state; its second-pass masks are discarded...")
    with torch.inference_mode():
        language_output = model.forward_sample(
            sample,
            dummy_language,
            use_language_query=bool(config["training"].get("use_language_query", True)),
        )
    hcls = language_output.c["hcls"].detach().float().cpu().numpy()
    language_presence_probability = (
        language_output.c["presence_probability"]
        .detach()
        .float()
        .cpu()
        .numpy()
        .reshape(-1)
        .tolist()
    )
    del language_output
    gc.collect()
    torch.cuda.empty_cache()

    confidence = probability[np.arange(probability.shape[0]), prediction]
    inventory = build_class_inventory(prediction, probability, config["class_names"])

    e3 = e_config["e3_instances"]
    _, instances, instance_audit = extract_class_instances(
        xyz,
        prediction,
        probability,
        config["class_names"],
        radius_m=float(e3["radius_m"]),
        min_points=int(e3["min_points"]),
    )
    e4 = e_config["e4_metrology"]
    measurements, metrology_audit = measure_instances(
        xyz,
        prediction,
        instances,
        coordinate_scale=e4["coordinate_scale_xyz"],
        ring_inner_m=float(e4["ring_inner_m"]),
        ring_outer_m=float(e4["ring_outer_m"]),
        min_ring_points=int(e4["min_ring_points"]),
    )
    metrology_audit["calibration_symbol"] = e4["calibration_symbol"]
    metrology_audit["coordinate_unit"] = str(e4.get("coordinate_unit", "m"))
    prediction_npz = output_dir / "prediction.npz"
    prediction_ply = output_dir / "prediction.ply"
    prediction_png = output_dir / "prediction_top.png"
    np.savez_compressed(
        prediction_npz,
        xyz=xyz,
        prediction=prediction.astype(np.uint8),
        probability=probability.astype(np.float16),
    )
    write_prediction_ply(prediction_ply, xyz, prediction, confidence)
    save_top_view(
        prediction_png,
        xyz,
        CLASS_COLOURS[prediction],
        "ZB3D RSRD binary prediction",
        float(e_config["visualization"]["point_size"]),
    )
    write_measurements_csv(output_dir / "metrology.csv", measurements)
    write_json(
        output_dir / "metrology.json",
        {
            "audit": metrology_audit,
            "instances": [asdict(item) for item in measurements],
        },
    )
    evidence = build_evidence(
        sample.source_path.stem,
        inventory,
        measurements,
        None,
        {
            "mode": "dual_checkpoint_language_residual",
            "segmentation_checkpoint_epoch": segmentation_checkpoint["epoch"],
            "language_checkpoint_epoch": language_checkpoint["epoch"],
            "segmentation_query_alpha": segmentation_alpha,
        },
        {
            "presence_probability": language_presence_probability,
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
        "Language state comes from the later checkpoint; cached best-mIoU "
        "segmentation/measurement evidence remains authoritative."
    )
    write_json(output_dir / "Evidence_JSON.json", evidence)

    qa_config = e_config["e6_qwen"]
    session = GroundedQASession(
        evidence=evidence,
        hcls=hcls,
        qwen_runtime=model.c.qwen_runtime,
        device=device,
        hcls_scale=float(qa_config["hcls_scale"]),
        max_history_turns=int(qa_config["max_history_turns"]),
        max_new_tokens=int(qa_config["max_new_tokens"]),
    )
    metadata = {
        "input_cloud": str(args.input_cloud),
        "inference_strategy": "best_segmentation_then_later_language",
        "segmentation_checkpoint": str(args.segmentation_checkpoint),
        "segmentation_checkpoint_epoch": segmentation_checkpoint["epoch"],
        "language_checkpoint": str(args.language_checkpoint),
        "language_checkpoint_epoch": language_checkpoint["epoch"],
        "language_query_enabled": bool(config["training"].get("use_language_query", True)),
        "result_directory": str(output_dir),
    }
    print("[ZB3D] Segmentation and deterministic metrology complete.")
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



