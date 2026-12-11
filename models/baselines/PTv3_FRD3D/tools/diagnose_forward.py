from __future__ import annotations

import json
from pathlib import Path

import torch
from ptv3_frd3d.data import FRD3DPTv3TrainDataset, collate_clouds
from ptv3_frd3d.model import build_ptv3


def stats(name: str, x: torch.Tensor) -> None:
    y = x.detach().float()
    finite = torch.isfinite(y)
    if not finite.any():
        print(name, "all_nonfinite", tuple(y.shape))
        return
    z = y[finite]
    print(name, "shape", tuple(y.shape), "finite", int(finite.sum()), 
          "min", float(z.min()), "max", float(z.max()), "mean", float(z.mean()),
          "absmax", float(z.abs().max()))


def main() -> None:
    root = Path(r"__BASELINES_ROOT__/PTv3_FRD3D")
    cfg = json.loads((root / "configs" / "frd3d_ptv3m1_rpe128.json").read_text(encoding="utf-8"))
    run = root / "log" / "frd3d" / "PTv3m1-RPE128-FRD3D-Voxel001-Loop12-P100K-B3A4-Weighted-20260911-131744"
    checkpoint = torch.load(run / "checkpoint" / "latest.pth", map_location="cpu", weights_only=False)
    device = torch.device("cuda:0")
    dataset = FRD3DPTv3TrainDataset(
        cache_root=cfg["train_cache_root"], index_root=cfg["train_index_root"],
        manifest=root / cfg["train_manifest"], points_per_crop=100000, loop=12,
        seed=int(cfg["seed"]), defect_center_probability=float(cfg["defect_center_probability"]),
        augment=True, limit=707,
    )
    model = build_ptv3(num_classes=5, in_channels=4).to(device)
    model.load_state_dict(checkpoint["model"])
    # Keep training mode so the custom spconv kernel follows the same path as
    # the training script; disable gradients below to make this a read-only
    # numerical probe.
    model.train()
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.BatchNorm1d):
            stats("bn." + name + ".running_mean", module.running_mean)
            stats("bn." + name + ".running_var", module.running_var)
    wanted = {"pipe_mixed_247", "pipe_bump_089", "head_mixed_062", "pipe_scratch_064"}
    selected = [i for i, path in enumerate(dataset.files) if path.stem in wanted]
    print("selected_cloud_indices", selected)
    for cloud_index in selected:
        dataset.set_epoch(22)
        batch = collate_clouds([dataset[cloud_index * dataset.loop]])
        data = {key: batch[key].to(device) for key in ("coord", "grid_coord", "feat", "offset")}
        for key in ("coord", "grid_coord", "feat", "offset"):
            stats("input_" + dataset.files[cloud_index].stem + "." + key, data[key])
        with torch.no_grad():
            for enabled in (True, False):
                torch.cuda.empty_cache()
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=enabled):
                    logits = model(data)
                stats("logits_" + dataset.files[cloud_index].stem + "_amp_" + str(enabled), logits)
                del logits
        del data
    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
