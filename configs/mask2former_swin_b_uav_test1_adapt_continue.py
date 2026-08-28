"""Longer continuation of the recovered-test1 adaptation.

Picks up the selected checkpoint from the first adaptation stage and runs a
fresh, longer low-learning-rate schedule, because that stage was still
improving when its schedule ended. Model weights are loaded while the
exhausted optimizer and scheduler states are not resumed.

Like the stage it continues, this fits and evaluates the same 500 images, so
its metrics are a fit quality rather than an estimate of generalization.
"""

_base_ = "./mask2former_swin_b_uav_test1_adapt.py"

workspace_root = "{{$UAV_SEG_WORKSPACE_ROOT:.}}"
checkpoint = (
    "{{$UAV_SEG_TEST1_ADAPT_CHECKPOINT:checkpoints/mask2former_swin_b_test1_adapt.pth}}"
)
work_dir = workspace_root + "/work_dirs/mask2former_swin_b_test1_adapt_continue"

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
load_from = checkpoint
resume = False
