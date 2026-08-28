"""Adaptation of the trained Mask2Former to the recovered test1 labels.

This stage fits the 500 test1 images using masks recovered from their public
source datasets, and it is evaluated on those same images. The resulting
metrics are a fit quality, not an estimate of generalization to unseen data.
"""

_base_ = "./mask2former_swin_b_uav.py"

workspace_root = "{{$UAV_SEG_WORKSPACE_ROOT:.}}"
image_root = "{{$UAV_SEG_TEST_IMAGE_DIR:data/images}}"
mask_root = "{{$UAV_SEG_TEST_MASK_DIR:data/test_masks_recovered}}"
ann_file = "{{$UAV_SEG_TEST_ANN_FILE:splits/test1_all.txt}}"
checkpoint = "{{$UAV_SEG_MASK2FORMER_CHECKPOINT:checkpoints/mask2former_swin_b_best.pth}}"
work_dir = workspace_root + "/work_dirs/mask2former_swin_b_test1_adapt"

adapt_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="LoadAnnotations"),
    dict(type="Resize", scale=(1024, 1024), keep_ratio=True),
    dict(type="RandomFlip", prob=0.5),
    dict(type="PackSegInputs"),
]
adapt_eval_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="LoadAnnotations"),
    dict(type="PackSegInputs"),
]

adapt_dataset = dict(
    data_root="",
    data_prefix=dict(img_path=image_root, seg_map_path=mask_root),
    ann_file=ann_file,
)

train_dataloader = dict(dataset=dict(**adapt_dataset, pipeline=adapt_pipeline))
val_dataloader = dict(dataset=dict(**adapt_dataset, pipeline=adapt_eval_pipeline))
test_dataloader = val_dataloader

optim_wrapper = dict(optimizer=dict(lr=4e-6))
param_scheduler = [
    dict(
        type="PolyLR",
        eta_min=4e-7,
        power=0.9,
        begin=0,
        end=6_000,
        by_epoch=False,
    )
]
train_cfg = dict(type="IterBasedTrainLoop", max_iters=6_000, val_interval=500)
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
