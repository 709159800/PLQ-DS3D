from __future__ import annotations

import numpy as np

CLASS_NAMES = ("Background", "Scratch", "Pit", "Bump", "Stain")
NUM_CLASSES = len(CLASS_NAMES)
DEFECT_INDICES = np.asarray([1, 2, 3, 4], dtype=np.int64)
CLASS_WEIGHTS = np.asarray(
    [1.0, 5.142996567, 7.139581251, 4.142021918, 8.0], dtype=np.float32
)
COLORS = np.asarray(
    [[160, 160, 160], [230, 25, 75], [255, 165, 0], [0, 130, 255], [40, 200, 80]],
    dtype=np.uint8,
)

VOXEL_SIZE_MM = 0.01
POINT_COUNT = 24_000
TRAIN_LOOP = 15
EPOCHS = 100
SEED = 20260817
LUMINANCE_P1 = 54.0
LUMINANCE_P99 = 809.0

DATA_ROOT = r"__FRD3D_ROOT__/PointCloud_NPY"
SPLIT_ROOT = r"__BASELINES_ROOT__/PointNAT_FRD3D/data_splits/FRD3D_fixed_v1"
TRAIN_CACHE_ROOT = r"__BASELINES_ROOT__/PointNeXt_FRD3D/cache/train_voxel001_v1"
TRAIN_INDEX_ROOT = r"__BASELINES_ROOT__/PointNeXt_FRD3D/cache/train_voxel001_v1_indices"
VAL_CACHE_ROOT = r"__BASELINES_ROOT__/AGConv_FRD3D/data_cache/voxel001_v1/val"
VAL_INVERSE_ROOT = r"__BASELINES_ROOT__/AGConv_FRD3D/data_cache/voxel001_v1/val_inverse"

