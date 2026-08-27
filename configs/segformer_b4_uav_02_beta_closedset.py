"""Closed-set fine-tuning of 02 beta on the fixed 500 labeled images."""

_base_ = "./segformer_b4_uav.py"

_data_root = "{{$UAV_SEG_DATA_ROOT:data}}"
_workspace = "{{$UAV_SEG_WORKSPACE_ROOT:.}}"
_split_root = "{{$UAV_SEG_SPLIT_ROOT:splits}}"
_checkpoint = "{{$UAV_SEG_BETA_CHECKPOINT:checkpoints/02_beta.pth}}"
_ann_file = _split_root + "/02_beta_train.txt"

work_dir = _workspace + "/checkpoints/02_beta_closedset"

closedset_train_pipeline = [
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
        data_root=_data_root,
        data_prefix=dict(img_path="beta/images", seg_map_path="beta/masks"),
        ann_file=_ann_file,
        pipeline=closedset_train_pipeline,
    )
)
val_dataloader = dict(
    dataset=dict(
        data_root=_data_root,
        data_prefix=dict(img_path="beta/images", seg_map_path="beta/masks"),
        ann_file=_ann_file,
        pipeline=closedset_eval_pipeline,
    )
)
test_dataloader = dict(
    dataset=dict(
        data_root=_data_root,
        data_prefix=dict(img_path="beta/images", seg_map_path="beta/masks"),
        ann_file=_ann_file,
        pipeline=closedset_eval_pipeline,
    )
)

model = dict(
    decode_head=dict(
        loss_decode=[
            dict(
                type="CrossEntropyLoss",
                use_sigmoid=False,
                avg_non_ignore=True,
                loss_weight=1.0,
            ),
            dict(
                type="LovaszLoss",
                loss_type="multi_class",
                per_image=True,
                reduction="mean",
                loss_weight=0.75,
            ),
        ]
    )
)

optim_wrapper = dict(optimizer=dict(lr=4e-6))
param_scheduler = [
    dict(
        type="PolyLR",
        eta_min=4e-7,
        power=1.0,
        by_epoch=False,
        begin=0,
        end=12_000,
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
load_from = _checkpoint
resume = False
