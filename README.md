# PLQ-DS3D

Point Cloud–Language Query-Guided 3D Defect Segmentation for Fuel Rod Surface Inspection.

This repository shares the model frameworks, dataset configurations, basic processing/training/evaluation/inference scripts, and the Fuel Rod Dataset 3D (FRD3D).

## Contents

```text
models/plq_ds3d/    PLQ-DS3D implementations for FRD3D, OPT-SND, CPS3D-Seg and RSRD
models/baselines/   Baseline implementations and dataset adaptations
scripts/           Path configuration, data download and model entry points
data/FRD3D/        Dataset description and fixed train/validation/test split lists
requirements.txt   Python dependencies
```

Baselines: PointNet++, PointNeXt, SPUNet, KPConvX, OA-CNNs, DGCNN, 3D-GCN, AGConv, PointNAT, Point Transformer V2, Point Transformer V3, and OneFormer3D. Shared framework sources are retained where required. Existing upstream copyright and license notices accompany the corresponding source files.

## FRD3D download

Data packages are distributed through [GitHub Releases](https://github.com/709159800/PLQ-DS3D/releases/tag/frd3d-v1.0). The release is being assembled; download it after the complete release becomes available.

- `PointCloud_NPY/`: 1,010 complete point clouds, approximately 97.79 GiB before compression.
- `PointCloud_Metadata/`: 1,010 sample metadata JSON files, approximately 2.08 MiB.
- `Raw_Data/`: 2,020 original height/brightness TIFF files, approximately 27.09 GiB.

See [the dataset description](data/FRD3D/README.md) for fields and labels. Download all NPY parts and the Metadata ZIP for point-cloud data; the raw TIFF packages are optional. NPY and Raw packages use lossless `.tar.xz` compression. The download script verifies and extracts the packages automatically.

```bash
python scripts/download_data.py --output ./datasets --group npy
python scripts/download_data.py --output ./datasets --group raw
```

## Basic use

Use Python 3.12 or later. Install a CUDA-compatible PyTorch and sparse-convolution environment, then install the Python requirements. Baselines retain their own dependency/build files for their CUDA operators.

```bash
pip install -r requirements.txt
python scripts/configure_paths.py --frd3d-root ./datasets/FRD3D --qwen-model /path/to/Qwen3-VL-2B-Instruct --oneformer-checkpoint /path/to/your/oneformer_checkpoint.pth
python scripts/train.py --dataset frd3d
python scripts/evaluate.py --dataset frd3d --help
python scripts/infer.py --dataset frd3d --help
```

Path configuration creates a local working copy in `.local/models/`; the distributed source templates remain unchanged. The original framework configurations and entry scripts are preserved within each project. Configure other public dataset paths with `--public-data-root` when needed.

The shared evaluation code reports raw computed metrics without display offsets. This repository does not include trained weights, experiment results, logs, prediction files, application interfaces, or manuscript submission files.
