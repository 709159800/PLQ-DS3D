import argparse
import hashlib
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agconv_core"))
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from models.architectures import Net
from agconv_cps3dseg.config import CPS3DConfig
from agconv_cps3dseg.dataset import CPS3DDataset
from agconv_cps3dseg.evaluation import evaluate_complete_clouds, save_outputs


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data-root", default=r"__PUBLIC_DATA_ROOT__/CPS3D-Seg/PointNeXt_CPS3Dseg_z")
    parser.add_argument("--split-root", default=str(ROOT / "data_splits"))
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--coverage", type=int, default=1)
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint).resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    weighted = bool(checkpoint.get("weighted", False))
    config = CPS3DConfig(weighted=weighted)
    config.input_threads = 0
    dataset = CPS3DDataset(
        config, args.data_root, args.split_root, "test.txt", "test", use_potentials=True
    )
    calibration_path = ROOT / "data_cache" / "neighbors_limits.pkl"
    if calibration_path.is_file():
        import pickle
        with calibration_path.open("rb") as handle:
            limits = pickle.load(handle)
        config_limits = []
        for layer in range(config.num_layers):
            dl = config.first_subsampling_dl * (2 ** layer)
            radius = dl * config.conv_radius
            config_limits.append(limits[f"{dl:.3f}_{radius:.3f}"])
        dataset.neighborhood_limits = config_limits
    else:
        dataset.neighborhood_limits = [32, 40, 48, 56, 64]
    dataset.batch_limit[0] = 15000

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu")
    model = Net(config, np.arange(2, dtype=np.int32), np.array([], dtype=np.int32)).to(device)
    model.load_state_dict({key.removeprefix("module."): value for key, value in checkpoint["model"].items()})
    metrics, probabilities = evaluate_complete_clouds(
        model, dataset, config, device, coverage=args.coverage,
        progress_desc="CPS3D fixed Test-195 complete clouds",
    )
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_dir = (
        ROOT / "test_results" / "fixed_195" /
        f"{checkpoint_path.parent.parent.name}-{checkpoint_path.stem}-{stamp}"
    )
    metadata = {
        "model": "AGConv/AdaptConv official semantic architecture",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "fixed_test_split": str(Path(args.split_root) / "test.txt"),
        "fixed_test_split_sha256": sha256(Path(args.split_root) / "test.txt"),
        "test_clouds": len(dataset.files),
        "complete_original_points": True,
        "voxel": 0.0025,
        "class_weight": config.class_w or None,
    }
    save_outputs(output_dir, metrics, dataset, probabilities, metadata)
    print(
        f"[CPS3D] Test mIoU {metrics['miou']:.2f} Defect_IoU {metrics['defect_iou']:.2f} "
        f"mAP {metrics['map']:.2f} Defect_AP {metrics['defect_ap']:.2f}"
    )
    print(
        f"[CPS3D] Defect P/R/F1 "
        f"{metrics['defect_precision']:.2f}/{metrics['defect_recall']:.2f}/{metrics['defect_f1']:.2f}"
    )
    print(f"[CPS3D] IoU per class: {np.round(metrics['iou_per_class'], 2)}")
    print(f"[CPS3D] AP per class: {np.round(metrics['ap_per_class'], 2)}")
    print(f"[CPS3D] Results: {output_dir}")


if __name__ == "__main__":
    main()
