import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agconv_core"))
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from models.architectures import Net
from agconv_rsrd.config import RSRDConfig
from agconv_rsrd.dataset import RSRDDataset, S3DISCustomBatch
from agconv_rsrd.evaluation import evaluate_complete_clouds, save_outputs
from agconv_rsrd.metrics import serializable


def main():
    config = RSRDConfig(weighted=True)
    config.input_threads = 0
    dataset = RSRDDataset(
        config,
        ROOT / "data_cache" / "rsrd_official90_v1",
        ROOT / "data_splits",
        "smoke.txt",
        "validation",
        use_potentials=True,
    )
    with (ROOT / "data_cache" / "neighbors_limits.pkl").open("rb") as handle:
        saved_limits = pickle.load(handle)
    dataset.neighborhood_limits = []
    for layer in range(config.num_layers):
        dl = config.first_subsampling_dl * (2 ** layer)
        radius = dl * config.conv_radius
        dataset.neighborhood_limits.append(saved_limits[f"{dl:.3f}_{radius:.3f}"])
    dataset.batch_limit[0] = 15000
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = Net(
        config,
        np.arange(2, dtype=np.int32),
        np.array([], dtype=np.int32),
    ).to(device)
    model.train()
    real_batch = S3DISCustomBatch([dataset.potential_item(0)])
    real_batch.to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)
    optimizer.zero_grad(set_to_none=True)
    logits = model(real_batch, config)
    loss = model.loss(logits, real_batch.labels)
    assert torch.isfinite(loss), loss
    loss.backward()
    optimizer.step()
    metrics, probabilities = evaluate_complete_clouds(
        model,
        dataset,
        config,
        device,
        coverage=1,
        max_batches=500,
        progress_desc="RSRD one-cloud complete regression",
    )
    raw_count = len(dataset.validation_labels[0])
    assert probabilities[0].shape == (raw_count, 2), probabilities[0].shape
    assert np.isfinite(probabilities[0]).all()
    required = {
        "oa",
        "miou",
        "defect_iou",
        "map",
        "defect_ap",
        "defect_precision",
        "defect_recall",
        "defect_f1",
        "gt_ratio_per_class",
        "pred_ratio_per_class",
    }
    assert required.issubset(metrics), sorted(required - set(metrics))
    artifact = {
        "status": "PASS",
        "sample": dataset.cloud_names[0],
        "original_points": raw_count,
        "voxel_points": int(dataset.input_trees[0].data.shape[0]),
        "restored_probability_shape": list(probabilities[0].shape),
        "coverage_batches": int(metrics["coverage_batches"]),
        "real_weighted_train_loss": float(loss.detach().cpu()),
        "metrics_fields": sorted(metrics),
        "metrics": serializable(metrics),
    }
    output = ROOT / "verification_artifacts" / "complete_cloud_regression.json"
    output.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    smoke_output = ROOT / "verification_artifacts" / "complete_cloud_output"
    save_outputs(
        smoke_output,
        metrics,
        dataset,
        probabilities,
        {"verification_only": True, "checkpoint": "random one-step model"},
    )
    required_outputs = [
        "metrics.json",
        "metrics.csv",
        "per_class_metrics.csv",
        "per_sample_metrics.csv",
        "confusion_matrix.png",
        "confusion_matrix_normalized.png",
        "iou_ap_per_class.png",
        f"ply/{dataset.cloud_names[0]}.ply",
        f"probabilities/{dataset.cloud_names[0]}.npz",
    ]
    missing_outputs = [
        relative for relative in required_outputs
        if not (smoke_output / relative).is_file()
    ]
    assert not missing_outputs, missing_outputs
    print(
        f"[OK] complete original-point regression: sample={dataset.cloud_names[0]} "
        f"raw={raw_count:,}, voxel={dataset.input_trees[0].data.shape[0]:,}, "
        f"probabilities={probabilities[0].shape}, batches={metrics['coverage_batches']}, "
        f"weighted_loss={float(loss.detach().cpu()):.6f}"
    )


if __name__ == "__main__":
    main()
