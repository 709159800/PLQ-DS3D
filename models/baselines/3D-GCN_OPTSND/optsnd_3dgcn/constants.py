from __future__ import annotations

import numpy as np

CLASSES = ("Normal", "Burst", "Pit", "Stain", "Warpage", "Pinhole")
COLORS = np.asarray(
    [
        [160, 160, 160],
        [230, 25, 75],
        [60, 180, 75],
        [0, 130, 200],
        [245, 130, 48],
        [145, 30, 180],
    ],
    dtype=np.uint8,
)
RAW_TO_PAPER6 = np.asarray([0, 1, 2, 3, 4, 0, 1, 5], dtype=np.int64)
DEFECT_INDICES = np.asarray([1, 2, 3, 4, 5], dtype=np.int64)
PIT_STAIN_INDICES = np.asarray([2, 3], dtype=np.int64)

# Deliberately moderate rare-class emphasis. This is opt-in; baseline uses None.
RARE_CLASS_WEIGHTS = np.asarray([0.50, 1.00, 2.50, 4.00, 0.75, 1.00], dtype=np.float32)

EXPECTED_SPLIT_HASHES = {
    "train.txt": "b8c82c71c540805963804cee0353e3ac62c8d7d12931be3e4089c5fc7aa2a2b9",
    "val.txt": "8485e373eea02be9f5fef206463f1b872848908aa06eb35c32505895e83bcd73",
    "test_fixed_163.txt": "300f139894a1256a18f08f76bb2ff731be11684c190c5063b19316bfdae15923",
}
