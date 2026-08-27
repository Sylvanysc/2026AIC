import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from uav_seg.predict import predict_directory


class FakeTensor:
    def __init__(self, array: np.ndarray) -> None:
        self.array = array

    def squeeze(self) -> "FakeTensor":
        return FakeTensor(np.squeeze(self.array))

    def cpu(self) -> "FakeTensor":
        return self

    def __array__(self, dtype=None) -> np.ndarray:
        return np.asarray(self.array, dtype=dtype)


def _result(array: np.ndarray) -> SimpleNamespace:
    return SimpleNamespace(pred_sem_seg=SimpleNamespace(data=FakeTensor(array)))


def _model_files(tmp_path: Path) -> tuple[Path, Path]:
    config = tmp_path / "config.py"
    checkpoint = tmp_path / "model.pth"
    config.touch()
    checkpoint.touch()
    return config, checkpoint


def test_predict_directory_restores_raw_ids_and_writes_l_png(
    test_images: Path,
    tmp_path: Path,
) -> None:
    config, checkpoint = _model_files(tmp_path)
    prediction = np.zeros((1, 16, 16), dtype=np.uint8)
    prediction[:, :, 8:] = 7
    calls: list[tuple[str, str, str]] = []

    def init_model(config_path: str, checkpoint_path: str, device: str):
        calls.append((config_path, checkpoint_path, device))
        return object()

    written = predict_directory(
        config,
        checkpoint,
        test_images,
        tmp_path / "predictions",
        init_model_fn=init_model,
        inference_model_fn=lambda _model, _path: _result(prediction),
    )

    assert [path.name for path in written] == ["test1_1.png", "test1_2.png"]
    assert calls == [(str(config), str(checkpoint), "cuda:0")]
    with Image.open(written[0]) as image:
        assert image.mode == "L"
        assert image.size == (16, 16)
        assert set(np.asarray(image).ravel()) == {1, 8}


@pytest.mark.parametrize("initial_value", [None, "yes"])
def test_predict_directory_scopes_trusted_checkpoint_compatibility(
    test_images: Path,
    tmp_path: Path,
    monkeypatch,
    initial_value: str | None,
) -> None:
    config, checkpoint = _model_files(tmp_path)
    variable = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    if initial_value is None:
        monkeypatch.delenv(variable, raising=False)
    else:
        monkeypatch.setenv(variable, initial_value)
    observed: list[str | None] = []

    def init_model(*_args, **_kwargs):
        observed.append(os.environ.get(variable))
        return object()

    predict_directory(
        config,
        checkpoint,
        test_images,
        tmp_path / "predictions",
        init_model_fn=init_model,
        inference_model_fn=lambda _model, _path: _result(
            np.zeros((1, 16, 16), dtype=np.uint8)
        ),
    )

    assert observed == ["1"]
    assert os.environ.get(variable) == initial_value


def test_predict_directory_rejects_missing_checkpoint(
    test_images: Path,
    tmp_path: Path,
) -> None:
    config = tmp_path / "config.py"
    config.touch()

    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        predict_directory(config, tmp_path / "missing.pth", test_images, tmp_path / "out")


@pytest.mark.parametrize(
    ("prediction", "message"),
    [
        (np.zeros((2, 16, 16), dtype=np.uint8), "2-D"),
        (np.zeros((15, 16), dtype=np.uint8), "prediction size"),
        (np.full((16, 16), 8, dtype=np.uint8), "internal labels"),
    ],
)
def test_predict_directory_rejects_invalid_model_output(
    test_images: Path,
    tmp_path: Path,
    prediction: np.ndarray,
    message: str,
) -> None:
    config, checkpoint = _model_files(tmp_path)

    with pytest.raises(ValueError, match=message):
        predict_directory(
            config,
            checkpoint,
            test_images,
            tmp_path / "out",
            init_model_fn=lambda *_args, **_kwargs: object(),
            inference_model_fn=lambda _model, _path: _result(prediction),
        )
