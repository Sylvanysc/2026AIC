import os
import sys
from pathlib import Path
from types import ModuleType

import pytest

from uav_seg.train import run_training


def test_run_training_loads_merges_and_trains_once(
    tmp_path: Path,
    monkeypatch,
) -> None:
    config_path = tmp_path / "config.py"
    config_path.touch()
    loaded: list[str] = []

    class RecordingConfig(dict):
        @classmethod
        def fromfile(cls, path: str, **kwargs):
            loaded.append(path)
            assert kwargs == {"import_custom_modules": False}
            return cls(work_dir="original")

        def merge_from_dict(self, options: dict) -> None:
            self.update(options)

    class RecordingRunner:
        def __init__(self, cfg: dict) -> None:
            self.cfg = cfg
            self.calls = 0

        def train(self) -> str:
            self.calls += 1
            return "trained"

    runner_module = ModuleType("mmengine.runner")
    runner_module.Runner = object
    config_module = ModuleType("mmengine.config")
    config_module.Config = RecordingConfig
    monkeypatch.setitem(sys.modules, "mmengine", ModuleType("mmengine"))
    monkeypatch.setitem(sys.modules, "mmengine.config", config_module)
    monkeypatch.setitem(sys.modules, "mmengine.runner", runner_module)
    runners: list[RecordingRunner] = []

    def factory(cfg: dict) -> RecordingRunner:
        runner = RecordingRunner(cfg)
        runners.append(runner)
        return runner

    result = run_training(
        config_path,
        {"work_dir": "override", "resume": True},
        runner_factory=factory,
    )

    assert loaded == [str(config_path)]
    assert runners[0].cfg == {"work_dir": "override", "resume": True}
    assert runners[0].calls == 1
    assert result == "trained"


@pytest.mark.parametrize("initial_value", [None, "yes"])
def test_run_training_scopes_trusted_checkpoint_compatibility(
    tmp_path: Path, monkeypatch, initial_value: str | None
) -> None:
    config_path = tmp_path / "config.py"
    config_path.touch()
    variable = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    if initial_value is None:
        monkeypatch.delenv(variable, raising=False)
    else:
        monkeypatch.setenv(variable, initial_value)
    observed: list[str | None] = []

    class RecordingConfig(dict):
        @classmethod
        def fromfile(cls, _path: str, **kwargs):
            assert kwargs == {"import_custom_modules": False}
            return cls()

    class RecordingRunner:
        def train(self) -> None:
            observed.append(os.environ.get(variable))

    runner_module = ModuleType("mmengine.runner")
    runner_module.Runner = object
    config_module = ModuleType("mmengine.config")
    config_module.Config = RecordingConfig
    monkeypatch.setitem(sys.modules, "mmengine", ModuleType("mmengine"))
    monkeypatch.setitem(sys.modules, "mmengine.config", config_module)
    monkeypatch.setitem(sys.modules, "mmengine.runner", runner_module)

    run_training(config_path, runner_factory=lambda _cfg: RecordingRunner())

    assert observed == ["1"]
    assert os.environ.get(variable) == initial_value


def test_run_training_preflight_fails_before_runner_construction(
    tmp_path: Path, monkeypatch
) -> None:
    config_path = tmp_path / "mask2former.py"
    config_path.touch()

    class RecordingConfig(dict):
        @classmethod
        def fromfile(cls, _path: str, **kwargs):
            assert kwargs == {"import_custom_modules": False}
            return cls(custom_imports={"imports": ["mmdet.models"]})

    runner_module = ModuleType("mmengine.runner")
    runner_module.Runner = object
    config_module = ModuleType("mmengine.config")
    config_module.Config = RecordingConfig
    monkeypatch.setitem(sys.modules, "mmengine", ModuleType("mmengine"))
    monkeypatch.setitem(sys.modules, "mmengine.config", config_module)
    monkeypatch.setitem(sys.modules, "mmengine.runner", runner_module)
    monkeypatch.setattr(
        "uav_seg.train.ensure_config_runtime",
        lambda _cfg: (_ for _ in ()).throw(RuntimeError("missing compiled ops")),
    )

    with pytest.raises(RuntimeError, match="missing compiled ops"):
        run_training(
            config_path,
            runner_factory=lambda _cfg: pytest.fail("runner must not be constructed"),
        )
