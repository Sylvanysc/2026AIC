import runpy
import tomllib
from pathlib import Path

from uav_seg.labels import CLASS_NAMES

CONFIG = Path(__file__).parents[1] / "configs" / "segformer_b4_uav.py"
PYPROJECT = Path(__file__).parents[1] / "pyproject.toml"


def test_segformer_b4_model_and_loss_contract() -> None:
    cfg = runpy.run_path(CONFIG)
    model = cfg["model"]
    losses = model["decode_head"]["loss_decode"]

    assert model["backbone"]["embed_dims"] == 64
    assert model["backbone"]["num_layers"] == [3, 8, 27, 3]
    assert model["backbone"]["init_cfg"]["checkpoint"].endswith(
        "mit_b4_20220624-d588d980.pth"
    )
    assert model["decode_head"]["num_classes"] == len(CLASS_NAMES) == 8
    assert losses[0].get("class_weight") is None
    assert losses[0]["avg_non_ignore"] is True
    assert losses[1]["type"] == "LovaszLoss"
    assert losses[1]["loss_weight"] == 0.5
    assert model["test_cfg"] == {"mode": "whole"}


def test_config_preserves_label_and_optimization_contract() -> None:
    cfg = runpy.run_path(CONFIG)

    assert cfg["crop_size"] == (1024, 1024)
    assert cfg["train_dataloader"]["dataset"]["reduce_zero_label"] is True
    assert cfg["val_dataloader"]["dataset"]["reduce_zero_label"] is True
    assert cfg["optim_wrapper"]["type"] == "AmpOptimWrapper"
    assert cfg["optim_wrapper"]["accumulative_counts"] == 4
    assert cfg["train_cfg"]["max_iters"] == 120_000
    assert cfg["train_cfg"]["val_interval"] == 2_000
    assert cfg["val_evaluator"]["iou_metrics"] == ["mIoU"]


def test_config_exposes_unlabelled_inference_pipeline() -> None:
    cfg = runpy.run_path(CONFIG)

    assert [step["type"] for step in cfg["test_pipeline"]] == [
        "LoadImageFromFile",
        "PackSegInputs",
    ]


def test_config_uses_environment_driven_paths_and_split_lists() -> None:
    cfg = runpy.run_path(CONFIG)
    train = cfg["train_dataloader"]["dataset"]
    val = cfg["val_dataloader"]["dataset"]

    assert cfg["data_root"] == "{{$UAV_SEG_DATA_ROOT:data}}"
    assert cfg["workspace_root"] == "{{$UAV_SEG_WORKSPACE_ROOT:.}}"
    assert cfg["split_root"] == "{{$UAV_SEG_SPLIT_ROOT:splits}}"
    assert cfg["work_dir"] == cfg["workspace_root"] + "/work_dirs/segformer_b4"
    assert train["ann_file"] == cfg["split_root"] + "/train.txt"
    assert val["ann_file"] == cfg["split_root"] + "/val.txt"
    assert train["img_suffix"] == train["seg_map_suffix"] == ".png"


def test_config_keeps_only_best_and_latest_periodic_checkpoint() -> None:
    cfg = runpy.run_path(CONFIG)
    checkpoint = cfg["default_hooks"]["checkpoint"]

    assert checkpoint["save_best"] == "mIoU"
    assert checkpoint["max_keep_ckpts"] == 1


def test_framework_extra_installs_mmcv_compiled_ops() -> None:
    metadata = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    framework = metadata["project"]["optional-dependencies"]["framework"]

    assert "mmcv==2.1.0" in framework
    assert all(not requirement.startswith("mmcv-lite") for requirement in framework)
