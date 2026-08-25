"""Thin MMEngine training launcher."""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any


def run_training(
    config_path: str | Path,
    cfg_options: Mapping[str, Any] | None = None,
    runner_factory: Callable | None = None,
) -> Any:
    """Load a config, merge explicit overrides, and start one training run."""
    config_path = Path(config_path)
    if not config_path.is_file():
        raise FileNotFoundError(f"config not found: {config_path}")

    from mmengine.config import Config
    from mmengine.runner import Runner

    cfg = Config.fromfile(str(config_path))
    if cfg_options:
        cfg.merge_from_dict(dict(cfg_options))
    runner = (runner_factory or Runner.from_cfg)(cfg)
    return runner.train()
