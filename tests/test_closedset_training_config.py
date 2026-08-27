import os
from pathlib import Path

import pytest
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmseg.registry import DATASETS

PROJECT = Path(__file__).parents[1]
CONFIG = PROJECT / "configs" / "segformer_b4_uav_02_beta_closedset.py"


def test_closedset_config_uses_target_dataset_and_loss() -> None:
    cfg = Config.fromfile(CONFIG)
    train = cfg.train_dataloader.dataset
    val = cfg.val_dataloader.dataset
    test = cfg.test_dataloader.dataset
    losses = cfg.model.decode_head.loss_decode
    types = [step["type"] for step in train.pipeline]

    assert train.ann_file == val.ann_file == test.ann_file
    assert train.data_prefix == val.data_prefix == test.data_prefix
    assert types == [
        "LoadImageFromFile",
        "LoadAnnotations",
        "Resize",
        "RandomFlip",
        "PackSegInputs",
    ]
    assert "class_weight" not in losses[0]
    assert losses[0].avg_non_ignore is True
    assert losses[1].type == "LovaszLoss"
    assert losses[1].loss_weight == 0.75
    assert cfg.train_cfg.max_iters == 12_000
    assert cfg.train_cfg.val_interval == 500
    assert cfg.default_hooks.checkpoint.interval == 500
    assert cfg.default_hooks.checkpoint.save_best == "mIoU"
    assert cfg.load_from == cfg._checkpoint


@pytest.mark.skipif(
    "UAV_SEG_DATA_ROOT" not in os.environ,
    reason="requires the private training dataset",
)
def test_closedset_config_builds_exactly_500_pairs() -> None:
    cfg = Config.fromfile(CONFIG)
    init_default_scope(cfg.default_scope)
    dataset = DATASETS.build(cfg.train_dataloader.dataset)
    dataset.full_init()
