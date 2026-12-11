"""CPS3D-Seg support for the official Pointcept SpUNet-v1m1."""

from .constants import CLASSES, CLASS_WEIGHTS, COLORS
from .model import SpUNetBase

__all__ = ["CLASSES", "CLASS_WEIGHTS", "COLORS", "SpUNetBase"]
