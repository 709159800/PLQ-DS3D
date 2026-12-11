from __future__ import annotations

import numpy as np


CLASS_NAMES = ("Background", "Scratch", "Pit", "Bump", "Stain")
NUM_CLASSES = len(CLASS_NAMES)
CLASS_WEIGHTS = np.asarray(
    [1.0, 5.142996567, 7.139581251, 4.142021918, 8.0],
    dtype=np.float32,
)

VOXEL_SIZE_MM = 0.01
TRAIN_POINT_MAX = 80_000
TRAIN_LOOP = 9
EPOCHS = 100
VAL_INTERVAL = 1
SEED = 20260817
DEFECT_CENTER_PROBABILITY = 0.5
JITTER_SIGMA_MM = 0.005
JITTER_CLIP_MM = 0.02

