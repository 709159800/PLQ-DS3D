from __future__ import annotations

import numpy as np

CLASSES = ("Background", "BumpPothole")
COLORS = np.asarray(((150, 150, 150), (230, 25, 75)), dtype=np.uint8)
EXPECTED_SPLIT_HASHES = {
    "train.txt": "b8bac0f252e59e691b660bf50792066b43f5beb2f87c95d0dbab43ce296569c2",
    "val.txt": "951a6da73483049df743911665719861cd09a158e783841bff00431e95f41110",
    "test.txt": "c153840ca8fe45a77535d8611cc67f5570133d3274787953661d3e918d251a23",
}
EXPECTED_SPLIT_COUNTS = {"train.txt": 496, "val.txt": 124, "test.txt": 90}
