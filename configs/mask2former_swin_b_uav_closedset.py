"""Closed-set adaptation of a trained UAV Mask2Former + Swin-B model."""

_base_ = "./mask2former_swin_b_uav.py"

data_root = "{{$UAV_SEG_DATA_ROOT:data}}"
workspace_root = "{{$UAV_SEG_WORKSPACE_ROOT:.}}"
split_root = "{{$UAV_SEG_SPLIT_ROOT:splits}}"
checkpoint = (
    "{{$UAV_SEG_MASK2FORMER_CHECKPOINT:"
    "checkpoints/mask2former_swin_b_best.pth}}"
)
ann_file = split_root + "/02_beta_train.txt"
work_dir = workspace_root + "/work_dirs/mask2former_swin_b_closedset"

closedset_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="LoadAnnotations"),
    dict(type="Resize", scale=(1024, 1024), keep_ratio=True),
    dict(type="RandomFlip", prob=0.5),
    dict(type="PackSegInputs"),
]
closedset_eval_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="LoadAnnotations"),
    dict(type="PackSegInputs"),
]

train_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        data_prefix=dict(img_path="beta/images", seg_map_path="beta/masks"),
        ann_file=ann_file,
        pipeline=closedset_pipeline,
    )
)
val_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        data_prefix=dict(img_path="beta/images", seg_map_path="beta/masks"),
        ann_file=ann_file,
        pipeline=closedset_eval_pipeline,
    )
)
test_dataloader = val_dataloader

optim_wrapper = dict(optimizer=dict(lr=4e-6))
param_scheduler = [
    dict(
        type="PolyLR",
        eta_min=4e-7,
        power=0.9,
        begin=0,
        end=12_000,
        by_epoch=False,
    )
]
train_cfg = dict(type="IterBasedTrainLoop", max_iters=12_000, val_interval=500)
default_hooks = dict(
    checkpoint=dict(
        interval=500,
        save_best="mIoU",
        rule="greater",
        max_keep_ckpts=2,
    )
)
load_from = checkpoint
resume = False
