import sys
from pathlib import Path
from types import ModuleType

from aic_uav.train import run_training


def test_run_training_loads_merges_and_trains_once(
    tmp_path: Path,
    monkeypatch,
) -> None:
    config_path = tmp_path / "config.py"
    config_path.touch()
    loaded: list[str] = []

    class RecordingConfig(dict):
        @classmethod
        def fromfile(cls, path: str):
            loaded.append(path)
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
