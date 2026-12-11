from __future__ import annotations

import numpy as np

CLASSES = ("Background", "Defect")
COLORS = np.asarray(((150, 150, 150), (230, 25, 75)), dtype=np.uint8)
EXPECTED_SPLIT_HASHES = {
    "train.txt": "84a4f1ef4b4748932f292f7b53e16dc77e58c1b90890e9c4664f6d75b7cbd0ed",
    "val.txt": "c881f9a91efd3b531b49e66259b4196c348137cd5f2751ab3e8d0ce5a41221d8",
    "test.txt": "6bf589ae2a5ca4d1d439a7f54d9f26580719001b8c05ae9e13d4fd3d2ef8759b",
}
EXPECTED_SPLIT_COUNTS = {"train.txt": 910, "val.txt": 195, "test.txt": 195}
