"""Deterministic multilabel-aware train/validation splitting."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .labels import CLASS_NAMES


@dataclass(frozen=True)
class SplitSummary:
    train_names: tuple[str, ...]
    val_names: tuple[str, ...]
    train_file: Path
    val_file: Path


def _presence_matrix(mask_dir: Path) -> tuple[tuple[str, ...], np.ndarray]:
    if not mask_dir.is_dir():
        raise FileNotFoundError(f"directory not found: {mask_dir}")
    paths = sorted(mask_dir.iterdir())
    if not paths:
        raise ValueError(f"directory contains no files: {mask_dir}")
    if any(not path.is_file() or path.suffix.lower() != ".png" for path in paths):
        raise ValueError(f"{mask_dir}: expected only PNG files")

    presence = np.zeros((len(paths), len(CLASS_NAMES)), dtype=bool)
    for row, path in enumerate(paths):
        with Image.open(path) as image:
            if image.mode != "L":
                raise ValueError(f"{path}: expected mode L, got {image.mode}")
            labels = np.unique(np.asarray(image))
        if np.any(labels > len(CLASS_NAMES)):
            raise ValueError(f"{path}: label IDs must be in 0..8")
        presence[row, labels[(labels > 0)] - 1] = True
    return tuple(path.stem for path in paths), presence


def _write_checked_split(
    names: tuple[str, ...],
    selected: list[int],
    output_dir: Path,
) -> SplitSummary:
    val_names = tuple(sorted(names[index] for index in selected))
    val_set = set(val_names)
    train_names = tuple(name for name in names if name not in val_set)
    if val_set & set(train_names) or len(train_names) + len(val_names) != len(names):
        raise RuntimeError("split is not disjoint and complete")

    output_dir.mkdir(parents=True, exist_ok=True)
    train_file = output_dir / "train.txt"
    val_file = output_dir / "val.txt"
    train_file.write_bytes(("\n".join(train_names) + "\n").encode())
    val_file.write_bytes(("\n".join(val_names) + "\n").encode())
    return SplitSummary(train_names, val_names, train_file, val_file)


def make_split(
    data_root: str | Path,
    output_dir: str | Path,
    val_ratio: float = 0.15,
    seed: int = 2026,
) -> SplitSummary:
    """Create deterministic train/validation lists while preserving rare labels."""
    names, presence = _presence_matrix(Path(data_root) / "masks")
    val_size = round(len(names) * val_ratio)
    if not 0 < val_ratio < 1 or not 0 < val_size < len(names):
        raise ValueError("val_ratio must leave both splits non-empty")

    order = np.random.default_rng(seed).permutation(len(names))
    rank = {int(index): position for position, index in enumerate(order)}
    target = presence.sum(axis=0) * val_ratio
    selected: list[int] = []
    remaining = set(order.tolist())
    while len(selected) < val_size:
        current = presence[selected].sum(axis=0) if selected else np.zeros(len(CLASS_NAMES))
        deficit = np.maximum(target - current, 0) / np.maximum(target, 1)
        best = max(
            remaining,
            key=lambda index: (float(presence[index] @ deficit), -rank[index]),
        )
        selected.append(best)
        remaining.remove(best)

    return _write_checked_split(names, selected, Path(output_dir))
