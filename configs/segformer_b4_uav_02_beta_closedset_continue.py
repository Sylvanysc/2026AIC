"""Low-learning-rate continuation from the 02 beta closed-set checkpoint."""

_base_ = "./segformer_b4_uav_02_beta_closedset.py"

_workspace = "{{$UAV_SEG_WORKSPACE_ROOT:.}}"
_continue_checkpoint = (
    "{{$UAV_SEG_CONTINUE_CHECKPOINT:checkpoints/02_beta_closedset_best.pth}}"
)

work_dir = _workspace + "/work_dirs/02_beta_closedset_continue"

optim_wrapper = dict(optimizer=dict(lr=1e-6))
param_scheduler = [
    dict(
        type="PolyLR",
        eta_min=1e-7,
        power=1.0,
        by_epoch=False,
        begin=0,
        end=4_000,
    )
]
train_cfg = dict(type="IterBasedTrainLoop", max_iters=4_000, val_interval=250)
default_hooks = dict(
    checkpoint=dict(
        interval=250,
        save_best="mIoU",
        rule="greater",
        max_keep_ckpts=2,
    )
)
load_from = _continue_checkpoint
resume = False
