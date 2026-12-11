from __future__ import annotations

import numpy as np


CLASS_NAMES = ("Background", "Scratch", "Pit", "Bump", "Stain")
NUM_CLASSES = len(CLASS_NAMES)
CLASS_WEIGHTS = np.asarray(
    [1.0, 5.142996567, 7.139581251, 4.142021918, 8.0],
    dtype=np.float32,
)
COLORS = np.asarray(
    [
        [165, 165, 165],
        [230, 25, 75],
        [255, 225, 25],
        [145, 30, 180],
        [0, 130, 200],
    ],
    dtype=np.uint8,
)

VOXEL_SIZE_MM = 0.01
TRAIN_POINT_MAX = 100_000
TRAIN_LOOP = 12
EPOCHS = 100
VAL_INTERVAL = 1
SEED = 20260817
DEFECT_CENTER_PROBABILITY = 0.5
JITTER_SIGMA_MM = 0.005
JITTER_CLIP_MM = 0.02

# The PT-v2m2 official S3DIS configuration uses grid sizes 0.1/0.2/0.4
# after 0.04 voxelization.  FRD3D keeps the same 2.5x/5x/10x ratio.
PTV2_GRID_SIZES_MM = (0.025, 0.05, 0.1)
