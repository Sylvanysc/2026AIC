from pathlib import Path

from mmengine.config import Config

PROJECT = Path(__file__).parents[1]
ADAPT_CONFIG = PROJECT / "configs" / "mask2former_swin_b_uav_test1_adapt.py"
CONTINUE_CONFIG = PROJECT / "configs" / "mask2former_swin_b_uav_test1_adapt_continue.py"


def test_test1_adapt_fits_and_evaluates_the_same_image_set(monkeypatch) -> None:
    monkeypatch.delenv("UAV_SEG_MASK2FORMER_CHECKPOINT", raising=False)
    cfg = Config.fromfile(ADAPT_CONFIG, import_custom_modules=False)

    train = cfg.train_dataloader.dataset
    val = cfg.val_dataloader.dataset
    assert train.ann_file == val.ann_file
    assert train.data_prefix.img_path == val.data_prefix.img_path
    assert train.data_prefix.seg_map_path == val.data_prefix.seg_map_path
    assert train.reduce_zero_label is True
    assert cfg.load_from == "checkpoints/mask2former_swin_b_best.pth"
    assert cfg.resume is False
    assert cfg.optim_wrapper.optimizer.lr == 4e-6
    assert cfg.train_cfg.max_iters == 6_000


def test_test1_adapt_paths_come_from_the_environment(monkeypatch) -> None:
    monkeypatch.setenv("UAV_SEG_TEST_IMAGE_DIR", "/data/test1/images")
    monkeypatch.setenv("UAV_SEG_TEST_MASK_DIR", "/data/test1/masks")
    monkeypatch.setenv("UAV_SEG_TEST_ANN_FILE", "/data/splits/test1_all.txt")

    cfg = Config.fromfile(ADAPT_CONFIG, import_custom_modules=False)

    dataset = cfg.train_dataloader.dataset
    assert dataset.data_prefix.img_path == "/data/test1/images"
    assert dataset.data_prefix.seg_map_path == "/data/test1/masks"
    assert dataset.ann_file == "/data/splits/test1_all.txt"


def test_test1_continuation_loads_weights_without_resuming(monkeypatch) -> None:
    monkeypatch.delenv("UAV_SEG_TEST1_ADAPT_CHECKPOINT", raising=False)
    cfg = Config.fromfile(CONTINUE_CONFIG, import_custom_modules=False)

    assert cfg.load_from == "checkpoints/mask2former_swin_b_test1_adapt.pth"
    assert cfg.resume is False
    assert cfg.train_cfg.max_iters == 12_000
    assert cfg.param_scheduler[0].end == 12_000
