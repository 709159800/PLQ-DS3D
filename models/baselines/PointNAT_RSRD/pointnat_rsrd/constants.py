from __future__ import annotations

import numpy as np

PROTOCOL_NAME = "rsrd_official90_v1"
CLASS_NAMES = ("Background", "BumpPothole")
NUM_CLASSES = len(CLASS_NAMES)
CLASS_WEIGHTS = np.asarray([0.455090994, 1.544909006], dtype=np.float32)
COLORS = np.asarray([[160, 160, 160], [230, 25, 75]], dtype=np.uint8)

EXPECTED_SPLIT_HASHES = {
    "train.txt": "b8bac0f252e59e691b660bf50792066b43f5beb2f87c95d0dbab43ce296569c2",
    "val.txt": "951a6da73483049df743911665719861cd09a158e783841bff00431e95f41110",
    "test.txt": "c153840ca8fe45a77535d8611cc67f5570133d3274787953661d3e918d251a23",
}

VOXEL_SIZE = 0.01
VOXEL_MAX = 8192
TRAIN_LOOP = 10
EPOCHS = 100
SEED = 1111
