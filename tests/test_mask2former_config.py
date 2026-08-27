import tomllib
from pathlib import Path

from mmengine.config import Config

from uav_seg.labels import CLASS_NAMES

PROJECT = Path(__file__).parents[1]
CONFIG = PROJECT / "configs" / "mask2former_swin_b_uav.py"
CLOSEDSET_CONFIG = PROJECT / "configs" / "mask2former_swin_b_uav_closedset.py"
PYPROJECT = PROJECT / "pyproject.toml"


def test_mask2former_uses_full_swin_b_and_official_decoder_shape(monkeypatch) -> None:
    # The checkpoint is environment-overridable, so assert the built-in default.
    monkeypatch.delenv("UAV_SEG_SWIN_CHECKPOINT", raising=False)
    cfg = Config.fromfile(CONFIG, import_custom_modules=False)
    backbone = cfg.model.backbone
    head = cfg.model.decode_head

    assert backbone.embed_dims == 128
    assert backbone.depths == [2, 2, 18, 2]
    assert backbone.num_heads == [4, 8, 16, 32]
    assert backbone.window_size == 12
    assert (
        "swin_base_patch4_window12_384_20220317-55b0104a.pth"
        in backbone.init_cfg.checkpoint
    )
    assert backbone.init_cfg.checkpoint.startswith("https://")
    assert "{{$" not in backbone.init_cfg.checkpoint
    assert head.type == "Mask2FormerHead"
    assert head.num_classes == len(CLASS_NAMES) == 8
    assert head.num_queries == 100
    assert head.pixel_decoder.type == "mmdet.MSDeformAttnPixelDecoder"
    assert head.transformer_decoder.num_layers == 9
    assert head.train_cfg.assigner.type == "mmdet.HungarianAssigner"
    assert len(head.loss_cls.class_weight) == len(CLASS_NAMES) + 1


def test_mask2former_preserves_labels_and_memory_budget() -> None:
    cfg = Config.fromfile(CONFIG, import_custom_modules=False)
    pipeline = cfg.train_dataloader.dataset.pipeline

    assert cfg.crop_size == (1024, 1024)
    assert pipeline[1].type == "LoadAnnotations"
    assert pipeline[1].reduce_zero_label is True
    assert cfg.train_dataloader.dataset.reduce_zero_label is True
    assert cfg.val_dataloader.dataset.reduce_zero_label is True
    assert cfg.model.decode_head.ignore_index == 255
    assert cfg.train_dataloader.batch_size == 1
    assert cfg.optim_wrapper.type == "OptimWrapper"
    assert "loss_scale" not in cfg.optim_wrapper
    assert cfg.optim_wrapper.accumulative_counts == 4
    assert cfg.optim_wrapper.paramwise_cfg.custom_keys.backbone.lr_mult == 0.1
    assert cfg.train_cfg.max_iters == 120_000


def test_closedset_mask2former_loads_only_compatible_checkpoint(monkeypatch) -> None:
    monkeypatch.delenv("UAV_SEG_MASK2FORMER_CHECKPOINT", raising=False)
    cfg = Config.fromfile(CLOSEDSET_CONFIG, import_custom_modules=False)

    assert cfg.load_from == "checkpoints/mask2former_swin_b_best.pth"
    assert "UAV_SEG_BETA_CHECKPOINT" not in cfg.load_from
    assert cfg.resume is False
    assert cfg.train_dataloader.dataset.ann_file.endswith("/02_beta_train.txt")
    assert cfg.train_dataloader.dataset.data_prefix.img_path == "beta/images"
    assert cfg.optim_wrapper.optimizer.lr == 4e-6
    assert cfg.train_cfg.max_iters == 12_000
    assert cfg.train_cfg.val_interval == 500


def test_mask2former_checkpoint_environment_overrides_are_resolved(monkeypatch) -> None:
    swin_checkpoint = "/models/swin-base.pth"
    model_checkpoint = "/models/mask2former.pth"
    monkeypatch.setenv("UAV_SEG_SWIN_CHECKPOINT", swin_checkpoint)
    monkeypatch.setenv("UAV_SEG_MASK2FORMER_CHECKPOINT", model_checkpoint)

    cfg = Config.fromfile(CLOSEDSET_CONFIG, import_custom_modules=False)

    assert cfg.model.backbone.init_cfg.checkpoint == swin_checkpoint
    assert cfg.load_from == model_checkpoint


def test_mask2former_extra_pins_mmdetection() -> None:
    metadata = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))

    assert metadata["project"]["optional-dependencies"]["mask2former"] == [
        "mmdet==3.3.0"
    ]
