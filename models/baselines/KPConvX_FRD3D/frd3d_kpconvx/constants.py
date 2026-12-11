from __future__ import annotations

import numpy as np

CLASSES = ("Background", "Scratch", "Pit", "Bump", "Stain")
NUM_CLASSES = len(CLASSES)
DEFECT_INDICES = np.asarray([1, 2, 3, 4], dtype=np.int64)
CLASS_COLORS = np.asarray(
    [[160, 160, 160], [230, 25, 75], [255, 165, 0], [0, 130, 255], [40, 200, 80]],
    dtype=np.uint8,
)
