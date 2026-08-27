"""Thin MMEngine training launcher."""

import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from .framework import ensure_config_runtime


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

    cfg = Config.fromfile(str(config_path), import_custom_modules=False)
    if cfg_options:
        cfg.merge_from_dict(dict(cfg_options))
    ensure_config_runtime(cfg)
    if cfg.get("custom_imports"):
        from mmengine.utils import import_modules_from_strings

        import_modules_from_strings(**cfg["custom_imports"])
    runner = (runner_factory or Runner.from_cfg)(cfg)
    variable = "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"
    previous = os.environ.get(variable)
    os.environ[variable] = "1"
    try:
        return runner.train()
    finally:
        if previous is None:
            os.environ.pop(variable, None)
        else:
            os.environ[variable] = previous
