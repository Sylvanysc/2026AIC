import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from uav_seg.cli import main

TESTED_COMMANDS = {
    "validate-data",
    "validate-split",
    "train",
    "predict",
    "validate-submission",
    "package",
}


class FakeTensor:
    def __init__(self, array: np.ndarray) -> None:
        self.array = array

    def squeeze(self) -> "FakeTensor":
        return FakeTensor(np.squeeze(self.array))

    def cpu(self) -> "FakeTensor":
        return self

    def __array__(self, dtype=None) -> np.ndarray:
        return np.asarray(self.array, dtype=dtype)


def test_cli_runs_cpu_data_to_submission_workflow(
    training_tree: Path,
    test_images: Path,
    tmp_path: Path,
    monkeypatch,
) -> None:
    assert (
        main(
            [
                "validate-data",
                str(training_tree),
                str(test_images),
                "--size",
                "16",
                "16",
            ]
        )
        == 0
    )

    split_dir = tmp_path / "splits"
    assert (
        main(
            [
                "make-split",
                str(training_tree),
                str(split_dir),
                "--val-ratio",
                str(1 / 3),
                "--allow-ungrouped",
            ]
        )
        == 0
    )
    assert (split_dir / "train.txt").is_file()
    assert main(["validate-split", str(training_tree), str(split_dir)]) == 0

    config = tmp_path / "config.py"
    checkpoint = tmp_path / "model.pth"
    config.touch()
    checkpoint.touch()
    prediction = np.zeros((1, 16, 16), dtype=np.uint8)
    prediction[:, :, 8:] = 7
    apis = ModuleType("mmseg.apis")
    apis.init_model = lambda *_args, **_kwargs: object()
    apis.inference_model = lambda _model, _path: SimpleNamespace(
        pred_sem_seg=SimpleNamespace(data=FakeTensor(prediction))
    )
    monkeypatch.setitem(sys.modules, "mmseg", ModuleType("mmseg"))
    monkeypatch.setitem(sys.modules, "mmseg.apis", apis)
    prediction_dir = tmp_path / "predictions"
    assert (
        main(
            [
                "predict",
                str(config),
                str(checkpoint),
                str(test_images),
                str(prediction_dir),
                "--device",
                "cpu",
            ]
        )
        == 0
    )

    size = ["--size", "16", "16"]
    assert main(["validate-submission", str(test_images), str(prediction_dir), *size]) == 0
    archive = tmp_path / "submit.zip"
    assert main(["package", str(test_images), str(prediction_dir), str(archive), *size]) == 0
    with ZipFile(archive) as bundle:
        assert bundle.namelist() == ["test1_1.png", "test1_2.png"]


def test_train_subcommand_merges_options_and_calls_runner(
    tmp_path: Path,
    monkeypatch,
) -> None:
    config_path = tmp_path / "config.py"
    config_path.touch()
    trained: list[dict] = []

    class Config(dict):
        @classmethod
        def fromfile(cls, _path: str, **kwargs):
            assert kwargs == {"import_custom_modules": False}
            return cls()

        def merge_from_dict(self, options: dict) -> None:
            self.update(options)

    class Runner:
        @classmethod
        def from_cfg(cls, cfg: dict):
            return cls(cfg)

        def __init__(self, cfg: dict) -> None:
            self.cfg = cfg

        def train(self) -> None:
            trained.append(self.cfg)

    config_module = ModuleType("mmengine.config")
    config_module.Config = Config
    runner_module = ModuleType("mmengine.runner")
    runner_module.Runner = Runner
    monkeypatch.setitem(sys.modules, "mmengine", ModuleType("mmengine"))
    monkeypatch.setitem(sys.modules, "mmengine.config", config_module)
    monkeypatch.setitem(sys.modules, "mmengine.runner", runner_module)

    assert (
        main(
            [
                "train",
                str(config_path),
                "--work-dir",
                "/tmp/uavseg-work",
                "--resume",
            ]
        )
        == 0
    )
    assert trained == [{"work_dir": "/tmp/uavseg-work", "resume": True}]

    assert (
        main(
            [
                "train",
                str(config_path),
                "--work-dir",
                "/tmp/uavseg-smoke",
                "--smoke-iters",
                "10",
            ]
        )
        == 0
    )
    assert trained[1] == {
        "work_dir": "/tmp/uavseg-smoke",
        "train_cfg.max_iters": 10,
        "train_cfg.val_interval": 10,
        "default_hooks.checkpoint.interval": 10,
    }


@pytest.mark.parametrize("iterations", [4, 21])
def test_train_subcommand_rejects_smoke_count_outside_rule_range(
    tmp_path: Path,
    iterations: int,
    capsys,
) -> None:
    config = tmp_path / "config.py"
    config.touch()

    with pytest.raises(SystemExit) as error:
        main(["train", str(config), "--smoke-iters", str(iterations)])

    assert error.value.code == 2
    assert "between 5 and 20" in capsys.readouterr().err


def test_train_subcommand_requires_separate_smoke_work_dir(
    tmp_path: Path,
    capsys,
) -> None:
    config = tmp_path / "config.py"
    config.touch()

    with pytest.raises(SystemExit) as error:
        main(["train", str(config), "--smoke-iters", "5"])

    assert error.value.code == 2
    assert "--work-dir is required" in capsys.readouterr().err


def test_cli_turns_expected_validation_failure_into_usage_error(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as error:
        main(["make-split", str(tmp_path / "missing"), str(tmp_path / "out")])

    assert error.value.code == 2


def test_cli_requires_explicit_acknowledgement_for_ungrouped_split(
    training_tree: Path,
    tmp_path: Path,
) -> None:
    with pytest.raises(SystemExit) as error:
        main(["make-split", str(training_tree), str(tmp_path / "out")])

    assert error.value.code == 2
