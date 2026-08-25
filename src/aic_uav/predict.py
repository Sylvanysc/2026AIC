"""Batch prediction through the official MMSegmentation inference API."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image

from .labels import to_submission


def _require_file(path: str | Path, kind: str) -> Path:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{kind} not found: {path}")
    return path


def _input_images(image_dir: str | Path) -> tuple[Path, ...]:
    image_dir = Path(image_dir)
    if not image_dir.is_dir():
        raise FileNotFoundError(f"directory not found: {image_dir}")
    paths = tuple(sorted(image_dir.iterdir()))
    if not paths:
        raise ValueError(f"directory contains no files: {image_dir}")
    if any(not path.is_file() or path.suffix.lower() != ".png" for path in paths):
        raise ValueError(f"{image_dir}: expected only PNG files")
    return paths


def predict_directory(
    config: str | Path,
    checkpoint: str | Path,
    image_dir: str | Path,
    output_dir: str | Path,
    *,
    device: str = "cuda:0",
    init_model_fn: Callable | None = None,
    inference_model_fn: Callable | None = None,
) -> tuple[Path, ...]:
    """Predict sorted PNGs and restore raw competition IDs 1..8."""
    config = _require_file(config, "config")
    checkpoint = _require_file(checkpoint, "checkpoint")
    sources = _input_images(image_dir)
    if init_model_fn is None or inference_model_fn is None:
        from mmseg.apis import inference_model, init_model

        init_model_fn = init_model_fn or init_model
        inference_model_fn = inference_model_fn or inference_model

    model = init_model_fn(str(config), str(checkpoint), device=device)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for source in sources:
        with Image.open(source) as image:
            expected_shape = (image.height, image.width)
        result = inference_model_fn(model, str(source))
        internal = np.asarray(result.pred_sem_seg.data.squeeze().cpu())
        if internal.ndim != 2:
            raise ValueError(f"{source}: prediction must be 2-D")
        if internal.shape != expected_shape:
            raise ValueError(f"{source}: prediction size does not match input")
        output = output_dir / source.name
        Image.fromarray(to_submission(internal)).save(output)
        written.append(output)
    return tuple(written)
