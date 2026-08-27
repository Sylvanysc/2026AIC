"""Competition label semantics and validated ID conversions."""

import numpy as np

RAW_IGNORE_ID = 0
MMSEG_IGNORE_ID = 255
CLASS_NAMES = (
    "background",
    "building",
    "road",
    "water",
    "barren",
    "forest",
    "agricultural",
    "vehicle",
)
CLASS_WEIGHTS = (0.4215, 0.5218, 0.7469, 0.8894, 1.6470, 0.4158, 0.8370, 2.5206)


def to_internal(mask: np.ndarray) -> np.ndarray:
    """Map raw IDs 0..8 to MMSeg IDs 255,0..7."""
    array = np.asarray(mask)
    if np.any((array < RAW_IGNORE_ID) | (array > len(CLASS_NAMES))):
        raise ValueError("raw labels must be in 0..8")
    return np.where(array == RAW_IGNORE_ID, MMSEG_IGNORE_ID, array - 1).astype(np.uint8)


def to_submission(mask: np.ndarray) -> np.ndarray:
    """Map internal model IDs 0..7 to submission IDs 1..8."""
    array = np.asarray(mask)
    if np.any((array < 0) | (array >= len(CLASS_NAMES))):
        raise ValueError("internal labels must be in 0..7")
    return (array + 1).astype(np.uint8)
