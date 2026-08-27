from pathlib import Path
from types import SimpleNamespace

import pytest

from uav_seg.framework import (
    check_config_file,
    ensure_config_runtime,
    requires_mask2former_runtime,
)


def test_segformer_config_does_not_require_mask2former_runtime() -> None:
    config = {
        "model": {"decode_head": {"type": "SegformerHead"}},
        "custom_imports": None,
    }

    assert requires_mask2former_runtime(config) is False
    ensure_config_runtime(config, importer=lambda name: pytest.fail(name))


def test_mask2former_config_is_detected_from_mmdet_components() -> None:
    config = {
        "model": {
            "decode_head": {
                "pixel_decoder": {"type": "mmdet.MSDeformAttnPixelDecoder"}
            }
        }
    }

    assert requires_mask2former_runtime(config) is True


def test_complete_mask2former_runtime_passes() -> None:
    requested: list[str] = []

    def importer(name: str):
        requested.append(name)
        if name == "mmcv.ops":
            return SimpleNamespace(MultiScaleDeformableAttention=object())
        return SimpleNamespace()

    ensure_config_runtime(
        {"custom_imports": {"imports": ["mmdet.models"]}},
        importer=importer,
    )

    assert requested == ["mmdet", "mmdet.models", "mmcv._ext", "mmcv.ops"]


@pytest.mark.parametrize("missing", ["mmdet", "mmcv._ext"])
def test_incomplete_mask2former_runtime_fails_before_training(missing: str) -> None:
    def importer(name: str):
        if name == missing:
            raise ModuleNotFoundError(name)
        if name == "mmcv.ops":
            return SimpleNamespace(MultiScaleDeformableAttention=object())
        return SimpleNamespace()

    with pytest.raises(RuntimeError, match=r"Mask2Former runtime is incomplete") as error:
        ensure_config_runtime(
            {"custom_imports": {"imports": ["mmdet.models"]}},
            importer=importer,
        )

    assert missing in str(error.value)


def test_check_config_file_uses_loader_and_preflight(tmp_path: Path) -> None:
    config_path = tmp_path / "config.py"
    config_path.touch()
    loaded: list[str] = []

    def loader(path: str):
        loaded.append(path)
        return {"model": {"type": "EncoderDecoder"}}

    check_config_file(config_path, loader=loader)

    assert loaded == [str(config_path)]
