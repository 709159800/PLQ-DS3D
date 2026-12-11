from pathlib import Path
import torch

root = Path(r"__BASELINES_ROOT__/PTv3_FRD3D/log/frd3d")
new = torch.load(root / "PTv3m1-RPE128-FRD3D-Voxel001-Loop12-P100K-B3A4-Weighted-20260911-131744" / "checkpoint" / "latest.pth", map_location="cpu", weights_only=False)
old = torch.load(root / "PTv3m1-RPE128-FRD3D-Voxel001-Loop9-P80K-B4A3-Weighted-20260817-201646" / "checkpoint" / "latest.pth", map_location="cpu", weights_only=False)
nk, ok = set(new["model"]), set(old["model"])
print("new epoch", new.get("epoch"), "old epoch", old.get("epoch"))
print("only_new", sorted(nk-ok))
print("only_old", sorted(ok-nk))
for key in sorted(nk & ok):
    if tuple(new["model"][key].shape) != tuple(old["model"][key].shape):
        print("shape", key, new["model"][key].shape, old["model"][key].shape)
print("model keys",len(nk),len(ok))
for label, ck in (("new",new),("old",old)):
    vals=[]
    for key,value in ck["model"].items():
        if key.endswith("running_var"):
            vals.append((float(value.max()),key))
    print(label,"max running_var",sorted(vals,reverse=True)[:5])
    means=[]
    for key,value in ck["model"].items():
        if key.endswith("running_mean"):
            means.append((float(value.abs().max()),key))
    print(label,"max running_mean",sorted(means,reverse=True)[:5])
