from __future__ import annotations

import numpy as np


CLASS_NAMES = ("Background", "BumpPothole")
NUM_CLASSES = 2
CLASS_WEIGHTS = np.asarray([0.455090994, 1.544909006], dtype=np.float32)
COLORS = np.asarray([[155, 155, 155], [230, 55, 50]], dtype=np.uint8)

VOXEL_SIZE = 0.005
# Official PT-v2m2 S3DIS data flow uses a random SphereCrop capped at 100k
# points after voxelization.
TRAIN_POINT_MAX = 100_000
# Official validation/test do not apply an inference crop.
INFERENCE_POINT_MAX = 0
TRAIN_LOOP = 5
EPOCHS = 100
SEED = 42
DEFECT_CENTER_PROBABILITY = 0.0
JITTER_SIGMA = 0.000625
JITTER_CLIP = 0.0025

SPLIT_SHA256 = {
    "train.txt": "b8bac0f252e59e691b660bf50792066b43f5beb2f87c95d0dbab43ce296569c2",
    "val.txt": "951a6da73483049df743911665719861cd09a158e783841BFF00431E95F41110",
    "test.txt": "c153840ca8fe45a77535d8611cc67f5570133d3274787953661d3e918d251a23",
}
