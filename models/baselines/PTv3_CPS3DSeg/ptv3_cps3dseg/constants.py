from __future__ import annotations

import numpy as np


CLASS_NAMES = ("Background", "Defect")
NUM_CLASSES = 2
CLASS_WEIGHTS = np.asarray([0.050259049, 1.949740951], dtype=np.float32)
COLORS = np.asarray([[155, 155, 155], [230, 55, 50]], dtype=np.uint8)

VOXEL_SIZE = 0.0025
TRAIN_POINT_MAX = 90_000
TRAIN_SAMPLE_RATE = 0.60
INFERENCE_POINT_MAX = 0
TRAIN_LOOP = 3
EPOCHS = 100
SEED = 42
DEFECT_CENTER_PROBABILITY = 0.0
JITTER_SIGMA = 0.000625
JITTER_CLIP = 0.0025

SPLIT_SHA256 = {
    "train.txt": "84a4f1ef4b4748932f292f7b53e16dc77e58c1b90890e9c4664f6d75b7cbd0ed",
    "val.txt": "c881f9a91efd3b531b49e66259b4196c348137cd5f2751ab3e8d0ce5a41221d8",
    "test.txt": "6bf589ae2a5ca4d1d439a7f54d9f26580719001b8c05ae9e13d4fd3d2ef8759b",
}
