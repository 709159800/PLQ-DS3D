from __future__ import annotations

import numpy as np

CLASS_NAMES = ("Background", "Scratch", "Pit", "Bump", "Stain")
NUM_CLASSES = len(CLASS_NAMES)
DEFECT_INDICES = np.asarray([1, 2, 3, 4], dtype=np.int64)
CLASS_WEIGHTS = np.asarray(
    [1.0, 5.142996567, 7.139581251, 4.142021918, 8.0], dtype=np.float32
)
COLORS = np.asarray(
    [
        [160, 160, 160],
        [230, 25, 75],
        [255, 165, 0],
        [0, 130, 255],
        [40, 200, 80],
    ],
    dtype=np.uint8,
)

EXPECTED_SPLIT_HASHES = {
    "train.txt": "d4acbd7bd81c1e32563f42959273af3c47498175adfc7ef60d2d5e98f008f5e7",
    "val.txt": "bad235e4f65a050d229a1c06976bd9d407b3bb6593bd2b85907cfd04192ef80e",
    "test.txt": "c4c392d98e0c178d3aefe90f00b2f1cfc9f0a5be550d7ea3d7d1c0884c54b917",
}

RAW_DATA_ROOT = r"__FRD3D_ROOT__/PointCloud_NPY"
TRAIN_VOXEL_CACHE = r"__BASELINES_ROOT__/PointNeXt_FRD3D/cache/train_voxel001_v1"
LUMINANCE_P1 = 54.0
LUMINANCE_P99 = 809.0
VOXEL_SIZE = 0.01
BLOCK_SIZE = 2.0
POINTS_PER_BLOCK = 6144
K_NEIGHBORS = 20
EPOCHS = 100
SEED = 1111

