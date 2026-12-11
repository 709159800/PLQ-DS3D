from __future__ import annotations

import numpy as np

CLASS_NAMES = ("Normal", "Burst", "Pit", "Stain", "Warpage", "Pinhole")
NUM_CLASSES = len(CLASS_NAMES)
DEFECT_INDICES = np.asarray([1, 2, 3, 4, 5], dtype=np.int64)
PIT_STAIN_INDICES = np.asarray([2, 3], dtype=np.int64)

RAW_TO_PAPER6 = np.asarray([0, 1, 2, 3, 4, 0, 1, 5], dtype=np.int64)
OPTIONAL_CLASS_WEIGHTS = np.asarray(
    [0.50, 1.00, 2.50, 4.00, 0.75, 1.00], dtype=np.float32
)

COLORS = np.asarray(
    [
        [170, 170, 170],
        [230, 70, 70],
        [245, 166, 35],
        [150, 75, 200],
        [55, 126, 184],
        [60, 180, 75],
    ],
    dtype=np.uint8,
)

EXPECTED_SPLIT_HASHES = {
    "train.txt": "291b765896768ead697ec722f41c2ef8541417ba55fd014a9ca12f70937eeb38",
    "val.txt": "a227b5f28f507ede75ab6783f4bc4c3fbe029b8a07c3dff0d4efaf90251edb4a",
    "test_unique.txt": "ba5835db482f010b1e95f5a3116350e166eacbd0ea802223258f4118e8f184c9",
}

BLOCK_SIZE_MM = 3.0
POINTS_PER_BLOCK = 4096
K_NEIGHBORS = 20
EPOCHS = 100
SEED = 1111

