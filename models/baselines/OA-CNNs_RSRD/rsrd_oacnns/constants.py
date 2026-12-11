from __future__ import annotations

import numpy as np


PROTOCOL_NAME = "rsrd_official90_v1"
CLASSES = ("Background", "BumpPothole")
COLORS = np.asarray([[160, 160, 160], [230, 25, 75]], dtype=np.uint8)

EXPECTED_HASHES = {
    "train.txt": "b8bac0f252e59e691b660bf50792066b43f5beb2f87c95d0dbab43ce296569c2",
    "val.txt": "951a6da73483049df743911665719861cd09a158e783841bff00431e95f41110",
    "test.txt": "c153840ca8fe45a77535d8611cc67f5570133d3274787953661d3e918d251a23",
    "manifest.csv": "fbc6faa37bc6a1d91909f46691b3cbcd6dd7a3884720c88fe90bc95695042893",
}

# Normalized inverse-frequency weights computed from the Train-496 labels after
# deterministic 0.01 m voxelization with defect-priority aggregation.
VOXEL_CLASS_WEIGHTS = np.asarray(
    [0.1596913318415594, 1.8403086681584406], dtype=np.float32
)
