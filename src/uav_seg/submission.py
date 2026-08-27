"""Validate and package competition prediction masks."""

from dataclasses import dataclass
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image

from .labels import CLASS_NAMES


@dataclass(frozen=True)
class SubmissionSummary:
    count: int
    names: tuple[str, ...]


def _root_pngs(folder: str | Path) -> dict[str, Path]:
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"directory not found: {folder}")
    entries = sorted(folder.iterdir())
    if not entries:
        raise ValueError(f"directory contains no files: {folder}")
    if any(not path.is_file() or path.suffix.lower() != ".png" for path in entries):
        raise ValueError(f"{folder}: expected only PNG files")
    return {path.name: path for path in entries}


def validate_submission(
    test_dir: str | Path,
    prediction_dir: str | Path,
    expected_size: tuple[int, int] = (1024, 1024),
) -> SubmissionSummary:
    """Require exact filenames and valid raw-ID grayscale masks."""
    test_files = _root_pngs(test_dir)
    predictions = _root_pngs(prediction_dir)
    if test_files.keys() != predictions.keys():
        raise ValueError("test and prediction filename sets differ")

    names = tuple(sorted(test_files))
    for name in names:
        path = predictions[name]
        with Image.open(path) as image:
            if image.mode != "L":
                raise ValueError(f"{path}: expected mode L, got {image.mode}")
            if image.size != expected_size:
                expected = f"{expected_size[0]}x{expected_size[1]}"
                actual = f"{image.width}x{image.height}"
                raise ValueError(f"{path}: expected size {expected}, got {actual}")
            labels = np.asarray(image)
        if np.any((labels < 1) | (labels > len(CLASS_NAMES))):
            raise ValueError(f"{path}: submission IDs must be in 1..8")
    return SubmissionSummary(len(names), names)


def package_submission(
    test_dir: str | Path,
    prediction_dir: str | Path,
    output_zip: str | Path,
    expected_size: tuple[int, int] = (1024, 1024),
) -> Path:
    """Create a root-only PNG archive after complete validation."""
    summary = validate_submission(test_dir, prediction_dir, expected_size)
    prediction_dir = Path(prediction_dir)
    output_zip = Path(output_zip)
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output_zip, "w", compression=ZIP_DEFLATED) as archive:
        for name in summary.names:
            archive.write(prediction_dir / name, arcname=name)
    return output_zip
