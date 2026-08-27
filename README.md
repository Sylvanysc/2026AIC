# 2026Vision UAV Segmentation

A compact SegFormer-B4 semantic-segmentation workflow built on MMSegmentation 1.2.2 and MMEngine 0.10.7. The `uav-seg` CLI covers data checks, training, inference, submission validation, and ZIP packaging.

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

## Private runtime configuration

The repository contains no machine-specific paths or credentials. Export private locations in the shell that launches training or inference:

```bash
export UAV_SEG_DATA_ROOT=/path/to/data
export UAV_SEG_WORKSPACE_ROOT=/path/to/workspace
export UAV_SEG_SPLIT_ROOT=/path/to/splits
export UAV_SEG_BETA_CHECKPOINT=/path/to/beta-checkpoint.pth
export UAV_SEG_CONTINUE_CHECKPOINT=/path/to/closedset-best-checkpoint.pth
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
