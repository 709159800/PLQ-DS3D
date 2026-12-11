from __future__ import annotations

import numpy as np

CLASS_NAMES = ("Background", "Defect")
NUM_CLASSES = len(CLASS_NAMES)
CLASS_WEIGHTS = np.asarray([0.050259049, 1.949740951], dtype=np.float32)
COLORS = np.asarray([[170, 170, 170], [230, 70, 70]], dtype=np.uint8)

EXPECTED_SPLIT_HASHES = {
    "train.txt": "84a4f1ef4b4748932f292f7b53e16dc77e58c1b90890e9c4664f6d75b7cbd0ed",
    "val.txt": "c881f9a91efd3b531b49e66259b4196c348137cd5f2751ab3e8d0ce5a41221d8",
    "test.txt": "6bf589ae2a5ca4d1d439a7f54d9f26580719001b8c05ae9e13d4fd3d2ef8759b",
}

BLOCK_SIZE = 1.2
POINTS_PER_BLOCK = 4096
K_NEIGHBORS = 20
EPOCHS = 100
SEED = 1111

