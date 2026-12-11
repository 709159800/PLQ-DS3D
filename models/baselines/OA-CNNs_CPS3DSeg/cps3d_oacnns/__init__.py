"""CPS3D-Seg support for the official Pointcept OA-CNNs v1m1."""

from .constants import CLASSES, CLASS_WEIGHTS, COLORS
from .model import OACNNs

__all__ = ["CLASSES", "CLASS_WEIGHTS", "COLORS", "OACNNs"]
