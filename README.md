# 2026Vision UAV Segmentation

A compact UAV semantic-segmentation workflow built on MMSegmentation 1.2.2 and MMEngine 0.10.7. It keeps the tested SegFormer-B4 baseline and adds a resource-conscious Mask2Former + Swin-B training path. The `uav-seg` CLI covers data checks, training, inference, submission validation, and ZIP packaging.

## Scope and labels

The closed-set workflow uses the same fixed collection of 500 labeled 1024×1024 PNG images for training and evaluation. Raw masks use `0` as Ignore and `1..8` as semantic classes. Internally, training maps classes to `0..7`; inference restores submission IDs `1..8`.

| ID | Class |
|---:|---|
| 0 | Ignore |
| 1 | Background |
| 2 | Building |
| 3 | Road |
| 4 | Water |
| 5 | Barren |
| 6 | Vegetation |
| 7 | Agricultural |
| 8 | Vehicle |

## Recorded closed-set results

These metrics were calculated on the same 500 images used for fitting and therefore do not measure generalization to unseen images.

| Model stage | mIoU | aAcc | mAcc |
|---|---:|---:|---:|
| 01ysc best checkpoint | 64.08% | 80.13% | 74.88% |
| 02beta closed-set, 12k iterations | 75.18% | 87.62% | 85.19% |
| 02beta low-LR continuation, best at +3k | **75.68%** | **87.84%** | 85.80% |

The continuation stage runs for at most 4,000 additional iterations and selects the checkpoint with the highest mIoU. The recorded best occurred after 3,000 additional iterations.

## Installation

```bash
python -m venv .venv
python -m pip install -e ".[test]"
pytest -q
ruff check src tests configs
```

Install framework dependencies only in an environment with a compatible PyTorch and CUDA stack:

```bash
python -m pip install -e ".[framework]"
```

Mask2Former additionally requires MMDetection and the compiled MMCV operators. Install an `mmcv==2.1.0` wheel built for the exact PyTorch/CUDA stack before installing the project extra; a generic PyPI install is not sufficient when it lacks `mmcv._ext`.

```bash
python -m pip install /path/to/compatible/mmcv-2.1.0-wheel.whl
python -m pip install -e ".[framework,mask2former]"
python -m uav_seg.framework configs/mask2former_swin_b_uav.py
```

The preflight command must print `framework_runtime: valid`. The inspected target training environment currently lacks MMDetection and loadable compiled MMCV operators, so it must be repaired before a Mask2Former smoke test or training run. The training launcher performs the same check before constructing a runner.

## Private runtime configuration

The repository contains no machine-specific paths or credentials. Export private locations in the shell that launches training or inference:

```bash
export UAV_SEG_DATA_ROOT=/path/to/data
export UAV_SEG_WORKSPACE_ROOT=/path/to/workspace
export UAV_SEG_SPLIT_ROOT=/path/to/splits
export UAV_SEG_BETA_CHECKPOINT=/path/to/beta-checkpoint.pth
export UAV_SEG_CONTINUE_CHECKPOINT=/path/to/closedset-best-checkpoint.pth
export UAV_SEG_SWIN_CHECKPOINT=/path/to/swin-base-pretrained.pth
export UAV_SEG_MASK2FORMER_CHECKPOINT=/path/to/mask2former-best-checkpoint.pth
```

Expected closed-set layout:

```text
data/
└── beta/
    ├── images/
    │   └── *.png
    └── masks/
        └── *.png
splits/
└── 02_beta_train.txt
```

## CLI workflow

Validate source data and a prepared split:

```bash
uav-seg validate-data data/train data/images
uav-seg validate-split data/train splits
```

Run a 10-iteration GPU smoke test:

```bash
uav-seg train configs/segformer_b4_uav_02_beta_closedset.py --work-dir work_dirs/smoke --smoke-iters 10
```

Run closed-set fine-tuning:

```bash
uav-seg train configs/segformer_b4_uav_02_beta_closedset.py --work-dir work_dirs/02_beta_closedset
```

Continue from the selected closed-set checkpoint with a fresh low-learning-rate schedule:

```bash
uav-seg train configs/segformer_b4_uav_02_beta_closedset_continue.py --work-dir work_dirs/02_beta_continue
```

This continuation intentionally uses `load_from` with `resume=False`: model weights are loaded, while the exhausted optimizer and scheduler states are not resumed.

## Mask2Former + Swin-B workflow

The Mask2Former configuration keeps the official Swin-B topology and Mask2Former decoder, while limiting per-device memory with a 1024×1024 batch size of 1, AMP, and four-step gradient accumulation. It is a separate model family: a SegFormer checkpoint is not shape-compatible with it.

After the dependency preflight succeeds, run a 10-iteration smoke test on the ordinary source split:

```bash
uav-seg train configs/mask2former_swin_b_uav.py --work-dir work_dirs/mask2former_smoke --smoke-iters 10
```

Run the full Mask2Former + Swin-B training schedule:

```bash
uav-seg train configs/mask2former_swin_b_uav.py --work-dir work_dirs/mask2former_swin_b
```

Select the best compatible Mask2Former checkpoint, export it as `UAV_SEG_MASK2FORMER_CHECKPOINT`, and only then run the 500-image closed-set adaptation:

```bash
uav-seg train configs/mask2former_swin_b_uav_closedset.py --work-dir work_dirs/mask2former_swin_b_closedset
```

The closed-set stage uses `load_from` with `resume=False`, a fresh low-learning-rate schedule, and the existing `02_beta_train.txt` split. It must not load `UAV_SEG_BETA_CHECKPOINT` or any other SegFormer checkpoint.

Generate predictions with an explicitly selected checkpoint:

```bash
uav-seg predict configs/segformer_b4_uav_02_beta_closedset_continue.py checkpoints/best.pth data/images predictions/02_beta
```

Validate and package predictions:

```bash
uav-seg validate-submission data/images predictions/02_beta
uav-seg package data/images predictions/02_beta submissions/02_beta.zip
```

## Submission contract

The validator requires:

- exactly the same filenames as the input image directory;
- one root-level prediction per input image;
- single-channel 8-bit grayscale PNG (`L` mode), never RGB or palette-indexed PNG;
- the same 1024×1024 dimensions as the source image;
- raw semantic IDs `1..8` only.

Datasets, masks, split files, checkpoints, predictions, logs, archives, environments, endpoints, and credentials must remain outside Git.
