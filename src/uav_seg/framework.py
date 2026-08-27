"""Framework preflight checks for optional model families."""

from __future__ import annotations

import argparse
import importlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any


def _contains_mmdet(value: Any) -> bool:
    if isinstance(value, str):
        return value == "mmdet" or value.startswith("mmdet.")
    if isinstance(value, Mapping):
        return any(_contains_mmdet(key) or _contains_mmdet(item) for key, item in value.items())
    if isinstance(value, (list, tuple, set)):
        return any(_contains_mmdet(item) for item in value)
    return False


def requires_mask2former_runtime(config: Mapping[str, Any]) -> bool:
    """Return whether a merged config references MMDetection components."""
    return _contains_mmdet(config.get("custom_imports")) or _contains_mmdet(
        config.get("model")
    )


def ensure_config_runtime(
    config: Mapping[str, Any],
    importer: Callable[[str], Any] = importlib.import_module,
) -> None:
    """Fail early when Mask2Former dependencies or compiled ops are absent."""
    if not requires_mask2former_runtime(config):
        return

    failures: list[str] = []
    for module_name in ("mmdet", "mmdet.models", "mmcv._ext"):
        try:
            importer(module_name)
        except Exception as error:  # import failures vary across platform builds
            failures.append(f"{module_name}: {error}")
    try:
        ops = importer("mmcv.ops")
        attention_type = ops.MultiScaleDeformableAttention
        if attention_type is None:
            raise AttributeError("operator is not registered")
    except Exception as error:
        failures.append(f"mmcv.ops.MultiScaleDeformableAttention: {error}")

    if failures:
        details = "; ".join(failures)
        raise RuntimeError(
            "Mask2Former runtime is incomplete. Install a PyTorch/CUDA-compatible "
            "compiled mmcv build and MMDetection before training. "
            f"Checks: {details}"
        )


def check_config_file(
    path: str | Path,
    loader: Callable[[str], Mapping[str, Any]] | None = None,
) -> None:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"config not found: {path}")
    if loader is None:
        from mmengine.config import Config

        def load_without_custom_imports(filename: str) -> Mapping[str, Any]:
            return Config.fromfile(filename, import_custom_modules=False)

        loader = load_without_custom_imports
    config = loader(str(path))
    ensure_config_runtime(config)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate optional compiled framework dependencies."
    )
    parser.add_argument("config")
    args = parser.parse_args(argv)
    try:
        check_config_file(args.config)
    except (OSError, RuntimeError, ValueError) as error:
        parser.error(str(error))
    print("framework_runtime: valid")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
