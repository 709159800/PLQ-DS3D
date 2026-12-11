from __future__ import annotations

import argparse, csv, json, sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import gc
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ptv3_frd3d.constants import CLASS_NAMES
from ptv3_frd3d.evaluation import _predict_voxel_cloud, print_metrics
from ptv3_frd3d.data import read_manifest
from ptv3_frd3d.metrics import MetricAccumulator

def write_ply(path, xyz, target, pred, conf):
    rgb=np.full((len(xyz),3),160,dtype=np.uint8); dt=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1'),('gt_label','u1'),('pred_label','u1'),('correct','u1'),('confidence','<f4')]); v=np.empty(len(xyz),dtype=dt); v['x'],v['y'],v['z']=xyz[:,0],xyz[:,1],xyz[:,2]; v['red'],v['green'],v['blue']=rgb.T; v['gt_label']=target; v['pred_label']=pred; v['correct']=(target==pred); v['confidence']=conf.astype(np.float32); h='\n'.join(['ply','format binary_little_endian 1.0',f'element vertex {len(v)}','property float x','property float y','property float z','property uchar red','property uchar green','property uchar blue','property uchar gt_label','property uchar pred_label','property uchar correct','property float confidence','end_header','']); path.parent.mkdir(parents=True,exist_ok=True); path.write_bytes(h.encode('ascii')+v.tobytes())
from ptv3_frd3d.model import build_ptv3

def main():
    p = argparse.ArgumentParser(description="PTv3 FRD3D fixed Test-152 evaluation")
    p.add_argument("--checkpoint", required=True); p.add_argument("--config", default=str(ROOT / "configs" / "frd3d_ptv3m1_rpe128.json"))
    p.add_argument("--gpu", type=int, default=0); p.add_argument("--fragment-point-max", type=int, default=100000); p.add_argument("--physical-batch", type=int, default=2)
    p.add_argument("--out-dir", default=""); p.add_argument("--limit", type=int, default=0); p.add_argument("--disable-amp", action="store_true")
    a = p.parse_args(); cfg = json.loads(Path(a.config).read_text(encoding="utf-8")); ck = Path(a.checkpoint).resolve()
    if not ck.is_file(): raise FileNotFoundError(ck)
    if not torch.cuda.is_available(): raise RuntimeError("CUDA is required for PTv3 fixed testing")
    torch.cuda.set_device(a.gpu); dev = torch.device(f"cuda:{a.gpu}")
    payload = torch.load(ck, map_location="cpu", weights_only=False)
    model = build_ptv3(num_classes=len(CLASS_NAMES), in_channels=4).to(dev); model.load_state_dict(payload["model"], strict=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out = Path(a.out_dir).resolve() if a.out_dir else ROOT / "test_results" / "fixed_152" / f"{ck.parent.parent.name}-{ck.stem}-{stamp}"
    out.mkdir(parents=True, exist_ok=True)
    manifest = read_manifest(ROOT / cfg["test_manifest"]); manifest = manifest[:a.limit] if a.limit > 0 else manifest
    cache_root = Path(cfg["val_cache_root"]).parent / "test"; inverse_root = Path(cfg["val_inverse_root"]).parent / "test_inverse"; acc = MetricAccumulator(CLASS_NAMES); state={"val_batches":0,"threshold_cleanups":0,"cloud_cleanups":0,"released_bytes":0}
    (out/"gt_label_color").mkdir(exist_ok=True); (out/"pred_label_color").mkdir(exist_ok=True); (out/"error_color").mkdir(exist_ok=True); sample_rows=[]
    for rel in tqdm(manifest, desc="FRD3D Test-152", unit="cloud", dynamic_ncols=True):
        raw=np.load(Path(cfg["pointcloud_root"])/rel, mmap_mode="r", allow_pickle=False); cached=np.load(cache_root/rel, mmap_mode="r", allow_pickle=False); inverse=np.load(inverse_root/rel, mmap_mode="r", allow_pickle=False)
        probs=_predict_voxel_cloud(model, cached, dev, a.fragment_point_max, a.physical_batch, not a.disable_amp, np.asarray(cached[:,:3]).min(axis=0).astype(np.float32), 0, .75, state); probs=probs[np.asarray(inverse,dtype=np.int64)]; truth=np.rint(raw[:,4]).astype(np.int64); pred=probs.argmax(1).astype(np.uint8); acc.update(truth,probs); sid=rel.stem
        write_ply(out/"gt_label_color"/f"{sid}.ply",raw[:,:3],truth,truth,probs.max(1)); write_ply(out/"pred_label_color"/f"{sid}.ply",raw[:,:3],truth,pred,probs.max(1)); write_ply(out/"error_color"/f"{sid}.ply",raw[:,:3],truth,pred,probs.max(1))
        sm=MetricAccumulator(CLASS_NAMES); sm.update(truth,probs); sm=sm.compute(); sample_rows.append({"sample_id":sid,"raw_points":len(truth),"oa":sm["oa"],"macc":sm["macc"],"miou":sm["miou"],"defect_miou":sm["defect_miou"],"defect_union_f1":sm["union_defect_f1"]})
        del raw,cached,inverse,probs
        gc.collect(); torch.cuda.empty_cache()
    metrics=acc.compute(); metrics["complete_raw_clouds"]=len(manifest); summary={k:metrics[k] for k in ("oa","macc","miou","defect_miou","map","defect_map","macro_f1","union_defect_f1")}; summary.update(protocol="FRD3D_fixed152_v1",checkpoint=str(ck),checkpoint_epoch=int(payload.get("epoch",-1)),classes=list(CLASS_NAMES),iou=metrics["iou_per_class"],precision=metrics["precision_per_class"],recall=metrics["recall_per_class"],f1=metrics["f1_per_class"],ap=metrics["ap_per_class"]); (out/"test_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8"); (out/"metrics.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2)+"\n",encoding="utf-8"); np.savetxt(out/"confusion_matrix.csv",np.asarray(metrics["confusion_matrix"]),fmt="%d",delimiter=",",header=",".join(CLASS_NAMES),comments="");
    with (out/"per_class_metrics.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f); w.writerow(["class","iou","precision","recall","f1","ap"]); [w.writerow([n,metrics["iou_per_class"][i],metrics["precision_per_class"][i],metrics["recall_per_class"][i],metrics["f1_per_class"][i],metrics["ap_per_class"][i]]) for i,n in enumerate(CLASS_NAMES)]
    with (out/"per_sample_metrics.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(sample_rows[0])); w.writeheader(); w.writerows(sample_rows)
    cm=np.asarray(metrics["confusion_matrix"],dtype=float); np.savetxt(out/"confusion_matrix_normalized.csv",cm/np.maximum(cm.sum(1,keepdims=True),1)*100,fmt="%.6f",delimiter=",")
    print_metrics("[FRD3D] Test", metrics)
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w=csv.writer(f); w.writerow(["OA","mAcc","mIoU","defect_mIoU","mAP","defect_mAP","macro_F1","defect_union_F1"]); w.writerow([metrics[k] for k in ("oa","macc","miou","defect_miou","map","defect_map","macro_f1","union_defect_f1")])
    print(f"[FRD3D] Results: {out}")
if __name__ == "__main__": main()
