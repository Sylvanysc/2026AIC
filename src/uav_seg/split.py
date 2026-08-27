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


def _read_names(path: Path) -> tuple[str, ...]:
    if not path.is_file():
        raise FileNotFoundError(f"split file not found: {path}")
    names = tuple(line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    if not names or any(not name for name in names):
        raise ValueError(f"{path}: split must contain non-empty stems")
    if len(names) != len(set(names)):
        raise ValueError(f"{path}: duplicate split names")
    if any(Path(name).name != name or Path(name).suffix for name in names):
        raise ValueError(f"{path}: split entries must be filename stems")
    return names


def _dataset_stems(data_root: Path) -> set[str]:
    sets: list[set[str]] = []
    for folder in (data_root / "images", data_root / "masks"):
        if not folder.is_dir():
            raise FileNotFoundError(f"directory not found: {folder}")
        paths = tuple(folder.iterdir())
        if not paths or any(
            not path.is_file() or path.suffix.lower() != ".png" for path in paths
        ):
            raise ValueError(f"{folder}: expected only PNG files")
        sets.append({path.stem for path in paths})
    if sets[0] != sets[1]:
        raise ValueError(f"{data_root}: image and mask filename sets differ")
    return sets[0]


def _read_groups(path: Path, expected: set[str]) -> dict[str, str]:
    rows = [line.split(maxsplit=1) for line in path.read_text(encoding="utf-8").splitlines()]
    if not rows or any(len(row) != 2 for row in rows):
        raise ValueError(f"{path}: expected '<stem> <source_group>' per line")
    groups = {name: group for name, group in rows}
    if len(groups) != len(rows):
        raise ValueError(f"{path}: duplicate group mapping names")
    if groups.keys() != expected:
        raise ValueError(f"{path}: group mapping has missing or unknown names")
    return groups


def validate_split(
    data_root: str | Path,
    split_dir: str | Path,
    *,
    groups_file: str | Path | None = None,
) -> SplitSummary:
    """Validate the shared split without generating or changing it."""
    data_root = Path(data_root)
    split_dir = Path(split_dir)
    train_file = split_dir / "train.txt"
    val_file = split_dir / "val.txt"
    train_names = _read_names(train_file)
    val_names = _read_names(val_file)
    train_set, val_set = set(train_names), set(val_names)
    if train_set & val_set:
        raise ValueError(f"{split_dir}: train and val overlap")
    dataset_names = _dataset_stems(data_root)
    if train_set | val_set != dataset_names:
        raise ValueError(f"{split_dir}: split has missing or unknown names")
    if groups_file is not None:
        groups_file = Path(groups_file)
        if not groups_file.is_file():
            raise FileNotFoundError(f"groups file not found: {groups_file}")
        groups = _read_groups(groups_file, dataset_names)
        train_groups = {groups[name] for name in train_names}
        val_groups = {groups[name] for name in val_names}
        if train_groups & val_groups:
            raise ValueError(f"{split_dir}: source groups cross train and val")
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
