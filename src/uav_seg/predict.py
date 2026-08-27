"""Batch prediction through the official MMSegmentation inference API."""

import os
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

    variable = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    previous = os.environ.get(variable)
    os.environ[variable] = "1"
    try:
        model = init_model_fn(str(config), str(checkpoint), device=device)
    finally:
        if previous is None:
            os.environ.pop(variable, None)
        else:
            os.environ[variable] = previous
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


def _tta_logits(result, expected_shape: tuple[int, int], source: Path):
    """Extract CxHxW segmentation logits from an MMSeg result."""
    if not hasattr(result, "seg_logits"):
        raise ValueError(f"{source}: inference result has no seg_logits")

    logits = result.seg_logits.data

    if logits.ndim == 4 and logits.shape[0] == 1:
        logits = logits.squeeze(0)

    if logits.ndim != 3:
        raise ValueError(
            f"{source}: seg_logits must be CxHxW, got shape {tuple(logits.shape)}"
        )

    if tuple(logits.shape[-2:]) != expected_shape:
        raise ValueError(
            f"{source}: logits size {tuple(logits.shape[-2:])} "
            f"does not match input {expected_shape}"
        )

    return logits


def predict_directory_tta(
    config: str | Path,
    checkpoint: str | Path,
    image_dir: str | Path,
    output_dir: str | Path,
    *,
    device: str = "cuda:0",
    init_model_fn: Callable | None = None,
    inference_model_fn: Callable | None = None,
) -> tuple[Path, ...]:
    """Predict PNGs with original + horizontal-flip logit averaging."""
    config = _require_file(config, "config")
    checkpoint = _require_file(checkpoint, "checkpoint")
    sources = _input_images(image_dir)

    if init_model_fn is None or inference_model_fn is None:
        from mmseg.apis import inference_model, init_model

        init_model_fn = init_model_fn or init_model
        inference_model_fn = inference_model_fn or inference_model

    variable = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    previous = os.environ.get(variable)
    os.environ[variable] = "1"

    try:
        model = init_model_fn(
            str(config),
            str(checkpoint),
            device=device,
        )
    finally:
        if previous is None:
            os.environ.pop(variable, None)
        else:
            os.environ[variable] = previous

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []

    for source in sources:
        # 原始分支继续直接传文件路径，
        # 确保与现有 baseline 的输入行为完全一致。
        with Image.open(source) as image:
            rgb = np.asarray(image.convert("RGB"))
            expected_shape = (image.height, image.width)

        # MMSeg/MMCV ndarray 推理使用 BGR。
        # 两个TTA分支统一使用 ndarray，避免 inference pipeline
        # 在 LoadImageFromFile / LoadImageFromNDArray 之间切换。
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        flipped_bgr = np.ascontiguousarray(bgr[:, ::-1, :])

        original_result = inference_model_fn(model, bgr)
        flipped_result = inference_model_fn(model, flipped_bgr)

        original_logits = _tta_logits(
            original_result,
            expected_shape,
            source,
        )
        flipped_logits = _tta_logits(
            flipped_result,
            expected_shape,
            source,
        )

        if original_logits.shape != flipped_logits.shape:
            raise ValueError(
                f"{source}: original and flipped logits shapes differ: "
                f"{tuple(original_logits.shape)} vs "
                f"{tuple(flipped_logits.shape)}"
            )

        # 将翻转图预测翻回原图坐标。
        flipped_logits = flipped_logits.flip(-1)

        # 两次预测在 logits 层融合。
        merged_logits = (original_logits + flipped_logits) * 0.5

        internal = (
            merged_logits.argmax(dim=0)
            .detach()
            .cpu()
            .numpy()
        )

        if internal.ndim != 2:
            raise ValueError(f"{source}: TTA prediction must be 2-D")

        output = output_dir / source.name
        Image.fromarray(to_submission(internal)).save(output)
        written.append(output)

    return tuple(written)
