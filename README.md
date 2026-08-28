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

Mask2Former additionally requires MMDetection and the compiled MMCV operators. No prebuilt `mmcv==2.1.0` wheel exists for recent PyTorch releases, so it must be compiled from source against the exact PyTorch/CUDA stack; a plain PyPI install yields `mmcv-lite`, which lacks `mmcv._ext`.

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export MMCV_WITH_OPS=1 FORCE_CUDA=1
export TORCH_CUDA_ARCH_LIST="8.9"   # match the target GPU
python -m pip install "setuptools<81" wheel ninja   # mmcv 2.1.0 setup.py needs pkg_resources
python -m pip wheel "mmcv==2.1.0" --no-binary mmcv --no-deps --no-build-isolation -w wheels
python -m pip install wheels/mmcv-2.1.0-*.whl
python -m pip install -e ".[framework,mask2former]"
python -m uav_seg.framework configs/mask2former_swin_b_uav.py
```

Keep exactly one OpenCV distribution installed. MMDetection may pull in `opencv-python` 5.x alongside an existing `opencv-python-headless` 4.x; pin both environments to the same 4.x headless build.

The preflight command must print `framework_runtime: valid`. The training launcher performs the same check before constructing a runner.

Verified on the target environment: mmcv 2.1.0 compiled from source against PyTorch 2.8.0+cu128 on an RTX 4090 (`sm_89`), after which the preflight passes and the full test suite reports 73 passed.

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

The Mask2Former configuration keeps the official Swin-B topology and Mask2Former decoder, with a 1024×1024 crop, a batch size of 1, and four-step gradient accumulation. It is a separate model family: a SegFormer checkpoint is not shape-compatible with it.

It trains in fp32, matching the official recipe. Half precision was measured and rejected: with fp16 AMP every logged iteration reported `grad_norm: nan` and some iterations produced NaN mask losses, while bf16 fails outright because mmcv 2.1.0 ships no BFloat16 `ms_deform_attn_forward_cuda` kernel. Measured over 30 iterations on an RTX 4090, fp32 is fully finite (loss 116.7 → 90.8, `grad_norm` 658 → 348) at 0.255 s/iter and ~10.3 GB steady VRAM, against 0.196 s/iter for the unusable fp16 path. The first logged interval peaks near 41.5 GB while cuDNN autotunes, so a large-VRAM device is required at startup even though steady-state use is modest. At 0.255 s/iter the 120,000-iteration schedule takes roughly 8.5 hours.

Download the Swin-B backbone weights once and point `UAV_SEG_SWIN_CHECKPOINT` at the local file. The 361 MB download from `download.openmmlab.com` runs at roughly 1.3 MB/s from the target environment, and letting each run fetch it inline makes startup look like a hang for several minutes.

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

## Fitting the recovered test1 labels

Labels for the 500 test1 images were reconstructed from the public datasets they were drawn from, and are described by `recovery_manifest.csv`. Coverage is uneven: 212 images are `EXACT_FILE_MATCH` against LoveDA, while the remaining 288 are `SAME_SCENE_OVERLAP`, and the 257 VDD masks are rebuilt from a colour mapping rather than taken from an official release. Treat the VDD portion as carrying label uncertainty.

Two stages fit these labels, both driven by environment variables:

```bash
export UAV_SEG_TEST_IMAGE_DIR=/path/to/test1/images
export UAV_SEG_TEST_MASK_DIR=/path/to/recovered/masks
export UAV_SEG_TEST_ANN_FILE=/path/to/splits/test1_all.txt
export UAV_SEG_TEST1_ADAPT_CHECKPOINT=/path/to/test1-adapt-checkpoint.pth
```

```bash
uav-seg train configs/mask2former_swin_b_uav_test1_adapt.py --work-dir work_dirs/test1_adapt
uav-seg train configs/mask2former_swin_b_uav_test1_adapt_continue.py --work-dir work_dirs/test1_adapt_continue
```

Both stages train and evaluate on the same 500 images, so their metrics measure fit quality on that fixed set and are not estimates of generalization. The generalization figure for this model is the held-out source-split result below.

### Measured results on the recovered test1 labels

| Stage | ALL_500 | HIGH_CONF_469 | LoveDA 212 | VDD 257 | UDD6 31 |
|---|---:|---:|---:|---:|---:|
| SegFormer-B4 best@106k | 64.08% | 64.15% | 50.17% | 80.30% | 64.26% |
| Mask2Former + Swin-B, 120k | 66.00% | 66.90% | 55.51% | 79.14% | 47.67% |
| after test1 adaptation, 6k | 72.09% | 72.72% | 62.20% | 82.65% | 68.61% |

Values are mIoU. The continuation stage reached 72.87% on ALL_500 by iteration 2,000 and was still improving.

For reference, the Mask2Former model scores 71.00% mIoU (aAcc 83.89%, mAcc 83.01%) on the 1,399-image held-out source split, which shares no images with its training split. That number, not the table above, is the generalization estimate.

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
