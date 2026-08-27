from pathlib import Path

from mmengine.config import Config

PROJECT = Path(__file__).parents[1]
CONFIG = PROJECT / "configs" / "segformer_b4_uav_02_beta_closedset_continue.py"


def test_continuation_config_starts_a_fresh_low_lr_stage() -> None:
    cfg = Config.fromfile(CONFIG)
    scheduler = cfg.param_scheduler[0]

    assert cfg.load_from == cfg._continue_checkpoint
    assert cfg.resume is False
    assert cfg.train_cfg.max_iters == 4_000
    assert cfg.train_cfg.val_interval == 250
    assert cfg.default_hooks.checkpoint.interval == 250
    assert cfg.default_hooks.checkpoint.save_best == "mIoU"
    assert cfg.optim_wrapper.optimizer.lr == 1e-6
    assert scheduler.type == "PolyLR"
    assert scheduler.begin == 0
    assert scheduler.end == 4_000
    assert scheduler.eta_min == 1e-7
    assert cfg.train_dataloader.dataset.ann_file == cfg.val_dataloader.dataset.ann_file
    assert cfg.train_dataloader.dataset.data_prefix == cfg.val_dataloader.dataset.data_prefix
    assert cfg.work_dir.endswith("/work_dirs/02_beta_closedset_continue")
