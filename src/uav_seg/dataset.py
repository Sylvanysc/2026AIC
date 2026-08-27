"""Strict validation for uavseg training and test image directories."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .labels import CLASS_NAMES, RAW_IGNORE_ID


@dataclass(frozen=True)
class DatasetSummary:
    image_count: int
    mask_count: int
    names: tuple[str, ...]


def _png_files(folder: Path) -> dict[str, Path]:
    if not folder.is_dir():
        raise FileNotFoundError(f"directory not found: {folder}")
    files = sorted(path for path in folder.iterdir() if path.is_file())
    if not files:
        raise ValueError(f"directory contains no files: {folder}")
    for path in files:
        if path.suffix.lower() != ".png":
            raise ValueError(f"{path}: expected a PNG file")
    return {path.stem: path for path in files}


def _check_image(
    path: Path,
    expected_mode: str,
    expected_size: tuple[int, int],
    *,
    check_labels: bool = False,
) -> None:
    with Image.open(path) as image:
        if image.mode != expected_mode:
            raise ValueError(f"{path}: expected mode {expected_mode}, got {image.mode}")
        if image.size != expected_size:
            expected = f"{expected_size[0]}x{expected_size[1]}"
            actual = f"{image.size[0]}x{image.size[1]}"
            raise ValueError(f"{path}: expected size {expected}, got {actual}")
        if check_labels:
            labels = np.asarray(image)
            if np.any((labels < RAW_IGNORE_ID) | (labels > len(CLASS_NAMES))):
                raise ValueError(f"{path}: label IDs must be in 0..8")


def validate_training_data(
    root: str | Path,
    expected_size: tuple[int, int] = (1024, 1024),
) -> DatasetSummary:
    root = Path(root)
    images = _png_files(root / "images")
    masks = _png_files(root / "masks")
    if images.keys() != masks.keys():
        raise ValueError(f"{root}: image and mask filename sets differ")
    for name in sorted(images):
        _check_image(images[name], "RGB", expected_size)
        _check_image(masks[name], "L", expected_size, check_labels=True)
    names = tuple(sorted(images))
    return DatasetSummary(len(images), len(masks), names)


def validate_test_data(
    image_dir: str | Path,
    expected_size: tuple[int, int] = (1024, 1024),
) -> DatasetSummary:
    images = _png_files(Path(image_dir))
    for path in images.values():
        _check_image(path, "RGB", expected_size)
    return DatasetSummary(len(images), 0, tuple(sorted(images)))
