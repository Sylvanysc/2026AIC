# 02 Beta Closed-Set Fine-Tuning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fine-tune SegFormer-B4 on the fixed 500 labeled images until the same-set evaluation reaches mIoU >= 78% and aAcc >= 80%, then publish a sanitized, reproducible source snapshot.

**Architecture:** Keep the existing MMSegmentation and `uav-seg` flow. Add one environment-driven closed-set config that uses the same 500-item dataset for training, validation, and testing, starts from the 02 beta checkpoint, weakens augmentation, and emphasizes the low-IoU classes. Do not add Optuna or another orchestration subsystem.

**Tech Stack:** Python 3.12, PyTorch 2.8, MMSegmentation 1.2.2, MMEngine 0.10.7, pytest, Ruff, Git.

**Spec:** `docs/superpowers/specs/2026-08-26-02-beta-closed-set-finetuning-design.md`

## Global Constraints

- Train and evaluate on exactly the same 500 labeled images.
- Acceptance is mIoU >= 78% and aAcc >= 80%; mIoU >= 80% is the stretch target.
- Do not read answer masks during prediction or copy masks into prediction output.
- Do not add Optuna, a tuning database, or a scheduler service.
- Never commit datasets, recovered masks, splits containing private locations, checkpoints, predictions, logs, archives, environment files, hostnames, ports, usernames, passwords, tokens, or absolute server paths.
- All public configuration uses environment variables with repository-relative defaults.
- Preserve the existing `uav-seg` CLI output contract and label mapping.

## File Map

- Create `configs/segformer_b4_uav_02_beta_closedset.py`: one closed-set training/validation/test configuration.
- Create `tests/test_closedset_training_config.py`: static config contract plus optional 500-pair integration check.
- Modify `configs/segformer_b4_uav.py`: replace private absolute locations with environment-driven, repository-relative defaults before publication.
- Modify `README.md`: document generic environment variables and closed-set metric limitations without infrastructure details.
- Modify `tests/test_repository_safety.py`: reject absolute server paths in addition to endpoints and credentials.
- Delete obsolete experiment configs, backup source files, caches, generated metadata, and the server-only activation test from the publication snapshot.
- Create `docs/results/02-beta-closedset.md`: sanitized final metrics, configuration summary, and closed-set limitation.

---

### Task 1: Add the Closed-Set Config Contract

**Files:**
- Create: `tests/test_closedset_training_config.py`
- Create: `configs/segformer_b4_uav_02_beta_closedset.py`

**Interfaces:**
- Consumes: the existing `configs/segformer_b4_uav.py` model and dataloader schema.
- Produces: a config loadable by `mmengine.config.Config.fromfile()` and the existing `uav-seg train` command.

- [ ] **Step 1: Write the failing static contract test**

```python
from pathlib import Path

from mmengine.config import Config

PROJECT = Path(__file__).parents[1]
CONFIG = PROJECT / "configs" / "segformer_b4_uav_02_beta_closedset.py"


def test_closedset_config_uses_one_dataset_for_train_val_and_test() -> None:
    cfg = Config.fromfile(CONFIG)
    train = cfg.train_dataloader.dataset
    val = cfg.val_dataloader.dataset
    test = cfg.test_dataloader.dataset

    assert train.ann_file == val.ann_file == test.ann_file
    assert train.data_prefix == val.data_prefix == test.data_prefix
    assert cfg.train_cfg.max_iters == 12_000
    assert cfg.train_cfg.val_interval == 500
    assert cfg.default_hooks.checkpoint.interval == 500
    assert cfg.default_hooks.checkpoint.save_best == "mIoU"
    assert cfg.load_from.endswith("best_mIoU_iter_2000.pth")


def test_closedset_config_reduces_augmentation_and_weights_weak_classes() -> None:
    cfg = Config.fromfile(CONFIG)
    types = [step["type"] for step in cfg.train_dataloader.dataset.pipeline]
    losses = cfg.model.decode_head.loss_decode

    assert "PhotoMetricDistortion" not in types
    assert "RandomCrop" not in types
    assert types == [
        "LoadImageFromFile",
        "LoadAnnotations",
        "Resize",
        "RandomFlip",
        "PackSegInputs",
    ]
    assert losses[0].type == "CrossEntropyLoss"
    assert losses[0].class_weight == [1.25, 0.8, 1.1, 0.8, 2.0, 0.8, 1.5, 1.25]
    assert losses[1].type == "LovaszLoss"
    assert losses[1].loss_weight == 0.75
```

- [ ] **Step 2: Run the test and verify the new config is missing**

Run: `pytest tests/test_closedset_training_config.py -q`

Expected: collection or config-load failure naming `segformer_b4_uav_02_beta_closedset.py`.

- [ ] **Step 3: Add the minimal closed-set config**

```python
"""Closed-set fine-tuning of 02 beta on the fixed 500 labeled images."""

import os
from pathlib import Path

_base_ = "./segformer_b4_uav.py"

_project = Path(__file__).resolve().parents[1]
_data_root = os.getenv("UAV_SEG_DATA_ROOT", str(_project / "data"))
_workspace = Path(os.getenv("UAV_SEG_WORKSPACE_ROOT", str(_project)))
_split_root = Path(os.getenv("UAV_SEG_SPLIT_ROOT", str(_workspace / "splits")))
_checkpoint = os.getenv(
    "UAV_SEG_BETA_CHECKPOINT",
    str(_workspace / "checkpoints" / "02_beta_segformer_b4" / "best_mIoU_iter_2000.pth"),
)
_ann_file = str(_split_root / "02_beta_train.txt")

work_dir = str(_workspace / "checkpoints" / "02_beta_closedset")

train_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="LoadAnnotations"),
    dict(type="Resize", scale=(1024, 1024), keep_ratio=True),
    dict(type="RandomFlip", prob=0.5),
    dict(type="PackSegInputs"),
]
eval_pipeline = [
    dict(type="LoadImageFromFile"),
    dict(type="LoadAnnotations"),
    dict(type="PackSegInputs"),
]

closedset_dataset = dict(
    data_root=_data_root,
    data_prefix=dict(img_path="beta/images", seg_map_path="beta/masks"),
    ann_file=_ann_file,
)
train_dataloader = dict(dataset=dict(**closedset_dataset, pipeline=train_pipeline))
val_dataloader = dict(dataset=dict(**closedset_dataset, pipeline=eval_pipeline))
test_dataloader = dict(dataset=dict(**closedset_dataset, pipeline=eval_pipeline))

model = dict(
    decode_head=dict(
        loss_decode=[
            dict(
                type="CrossEntropyLoss",
                use_sigmoid=False,
                avg_non_ignore=True,
                class_weight=[1.25, 0.8, 1.1, 0.8, 2.0, 0.8, 1.5, 1.25],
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
```

- [ ] **Step 4: Run the static contract test**

Run: `pytest tests/test_closedset_training_config.py -q`

Expected: both tests pass.

- [ ] **Step 5: Add the optional real-data integration check**

```python
import os

import pytest
from mmengine.registry import init_default_scope
from mmseg.registry import DATASETS


@pytest.mark.skipif(
    "UAV_SEG_DATA_ROOT" not in os.environ,
    reason="requires the private training dataset",
)
def test_closedset_config_builds_exactly_500_pairs() -> None:
    cfg = Config.fromfile(CONFIG)
    init_default_scope(cfg.default_scope)
    dataset = DATASETS.build(cfg.train_dataloader.dataset)
    dataset.full_init()

    assert len(dataset) == 500
    assert all(
        Path(dataset.get_data_info(i)["seg_map_path"]).is_file()
        for i in range(len(dataset))
    )
```

- [ ] **Step 6: Run the unit and integration checks**

Run: `pytest tests/test_closedset_training_config.py -q`

Expected on the training server: three tests pass and the dataset length is 500.

---

### Task 2: Smoke-Test and Run the Full Fine-Tune

**Files:**
- Modify: `configs/segformer_b4_uav_02_beta_closedset.py` only if the smoke test exposes a config incompatibility.
- Generate privately: checkpoint and log files under `$UAV_SEG_WORKSPACE_ROOT`; these remain ignored and untracked.

**Interfaces:**
- Consumes: the config from Task 1 and four private environment variables: `UAV_SEG_DATA_ROOT`, `UAV_SEG_WORKSPACE_ROOT`, `UAV_SEG_SPLIT_ROOT`, and `UAV_SEG_BETA_CHECKPOINT`.
- Produces: `best_mIoU_*.pth`, periodic checkpoints, and training metrics.

- [ ] **Step 1: Verify private inputs without printing their values**

Run:

```bash
test -d "$UAV_SEG_DATA_ROOT"
test -d "$UAV_SEG_WORKSPACE_ROOT"
test -f "$UAV_SEG_SPLIT_ROOT/02_beta_train.txt"
test -f "$UAV_SEG_BETA_CHECKPOINT"
test "$(wc -l < "$UAV_SEG_SPLIT_ROOT/02_beta_train.txt")" -eq 500
```

Expected: exit code zero and no output.

- [ ] **Step 2: Run the full regression suite before GPU work**

Run:

```bash
pytest -q
ruff check src tests configs
```

Expected: all tests and lint checks pass.

- [ ] **Step 3: Run a 10-iteration GPU smoke test**

Run:

```bash
uav-seg train configs/segformer_b4_uav_02_beta_closedset.py \
  --work-dir "$UAV_SEG_WORKSPACE_ROOT/checkpoints/02_beta_closedset_smoke" \
  --smoke-iters 10
```

Expected: checkpoint load succeeds, loss is finite, iteration 10 validates on 500 images, and the command exits zero.

- [ ] **Step 4: Start the full run with a private log**

Run:

```bash
mkdir -p "$UAV_SEG_WORKSPACE_ROOT/checkpoints/02_beta_closedset"
uav-seg train configs/segformer_b4_uav_02_beta_closedset.py \
  --work-dir "$UAV_SEG_WORKSPACE_ROOT/checkpoints/02_beta_closedset" \
  2>&1 | tee "$UAV_SEG_WORKSPACE_ROOT/checkpoints/02_beta_closedset/train.log"
```

Expected: validation metrics appear every 500 iterations. Based on the prior 2,000-iteration runtime, the 12,000-iteration ceiling is approximately 40–60 minutes.

- [ ] **Step 5: Stop only at a validated terminal condition**

Inspect the latest validation block after each 500 iterations. Stop the process when both mIoU >= 78.0 and aAcc >= 80.0, or allow it to finish at 12,000 iterations. Do not select a checkpoint from training loss alone.

- [ ] **Step 6: Record the winning checkpoint and metrics**

Run:

```bash
find "$UAV_SEG_WORKSPACE_ROOT/checkpoints/02_beta_closedset" \
  -maxdepth 1 -type f -name 'best_mIoU_*.pth' -printf '%f\n'
grep -E 'mIoU|aAcc' "$UAV_SEG_WORKSPACE_ROOT/checkpoints/02_beta_closedset/train.log" | tail -n 20
```

Expected: at least one best checkpoint and a validation block showing its mIoU and aAcc.

---

### Task 3: Reproduce Metrics and Run CLI Regression

**Files:**
- Create: `docs/results/02-beta-closedset.md`
- Generate privately: normal and optional TTA prediction directories.

**Interfaces:**
- Consumes: the best checkpoint from Task 2.
- Produces: reproducible test-loop metrics, exactly 500 CLI predictions, and a sanitized result report.

- [ ] **Step 1: Re-run MMSeg test on the same 500 items**

Run:

```bash
python - "$UAV_SEG_BEST_CHECKPOINT" <<'PY'
import sys
from mmengine.config import Config
from mmengine.runner import Runner

cfg = Config.fromfile("configs/segformer_b4_uav_02_beta_closedset.py")
cfg.load_from = sys.argv[1]
cfg.work_dir = None
metrics = Runner.from_cfg(cfg).test()
print(metrics)
PY
```

Expected: metrics reproduce the selected checkpoint's mIoU and aAcc within normal floating-point tolerance.

- [ ] **Step 2: Generate exactly 500 normal predictions**

Run:

```bash
uav-seg predict \
  configs/segformer_b4_uav_02_beta_closedset.py \
  "$UAV_SEG_BEST_CHECKPOINT" \
  "$UAV_SEG_DATA_ROOT/images" \
  "$UAV_SEG_WORKSPACE_ROOT/predictions/02_beta_closedset"
test "$(find "$UAV_SEG_WORKSPACE_ROOT/predictions/02_beta_closedset" -maxdepth 1 -name '*.png' | wc -l)" -eq 500
```

Expected: CLI exit code zero and exactly 500 PNG files.

- [ ] **Step 3: Try horizontal-flip TTA only if normal inference is below the target**

Run:

```bash
uav-seg predict-tta \
  configs/segformer_b4_uav_02_beta_closedset.py \
  "$UAV_SEG_BEST_CHECKPOINT" \
  "$UAV_SEG_DATA_ROOT/images" \
  "$UAV_SEG_WORKSPACE_ROOT/predictions/02_beta_closedset_tta"
```

Expected: exactly 500 PNG files. Keep TTA only if scoring those predictions increases mIoU and preserves aAcc >= 80%.

- [ ] **Step 4: Run the complete code regression suite**

Run:

```bash
pytest -q
ruff check src tests configs
uav-seg validate-submission \
  "$UAV_SEG_DATA_ROOT/images" \
  "$UAV_SEG_WORKSPACE_ROOT/predictions/02_beta_closedset"
```

Expected: tests and Ruff pass, and submission validation reports 500 valid predictions.

- [ ] **Step 5: Write the sanitized result note**

Create `docs/results/02-beta-closedset.md` with the model name, iteration, mIoU, mAcc, aAcc, per-class IoU, whether TTA was retained, and this exact limitation:

```markdown
These metrics were measured on the same 500 labeled images used for fine-tuning. They demonstrate closed-set fitting only and must not be interpreted as performance on unseen images.
```

Do not include machine paths, endpoint information, credentials, raw logs, or checkpoint filenames containing private directory components.

---

### Task 4: Replace and Publish the Sanitized Git Repository

**Files:**
- Modify: `configs/segformer_b4_uav.py`
- Modify: `README.md`
- Modify: `tests/test_repository_safety.py`
- Delete from publication: obsolete experimental configs, `*.before_tta`, `test_server_activation.py`, caches, virtual environments, generated metadata, datasets, splits, masks, checkpoints, predictions, logs, and archives.
- Publish: `.gitignore`, `pyproject.toml`, `README.md`, `src/uav_seg/`, `configs/segformer_b4_uav.py`, `configs/segformer_b4_uav_02_beta_closedset.py`, `tests/`, `docs/`.

**Interfaces:**
- Consumes: the verified source and sanitized result note from Tasks 1–3.
- Produces: a clean `main` commit in the user-authorized GitHub repository.

- [ ] **Step 1: Clone into a new temporary publication directory**

Run from the verified source project root:

```bash
SOURCE_TREE="$PWD"
PUBLISH_PARENT="$(mktemp -d)"
REPO_TREE="$PUBLISH_PARENT/2026Vision"
git clone https://github.com/Sylvanysc/2026Vision.git "$REPO_TREE"
```

Expected: clone succeeds into a newly created directory and leaves the source project untouched.

- [ ] **Step 2: Resolve and verify the replacement target before deleting tracked files**

Run:

```bash
cd "$REPO_TREE"
test "$(realpath "$REPO_TREE")" = "$(realpath "$PUBLISH_PARENT/2026Vision")"
git rev-parse --show-toplevel
git remote get-url origin
git status --short
```

Expected: the top-level path is the explicitly created repository clone, `origin` is the authorized repository, and there are no unrelated local changes. Stop if any check differs.

- [ ] **Step 3: Remove old tracked content through Git**

Run:

```bash
git rm -r -- .
```

Expected: only files tracked by this repository are staged for deletion. Recovery remains possible from the parent commit.

- [ ] **Step 4: Copy only the publication whitelist**

Run:

```bash
mkdir -p src configs tests docs
cp -R "$SOURCE_TREE/src/uav_seg" src/
cp "$SOURCE_TREE/configs/segformer_b4_uav.py" configs/
cp "$SOURCE_TREE/configs/segformer_b4_uav_02_beta_closedset.py" configs/
cp -R "$SOURCE_TREE/tests/." tests/
cp -R "$SOURCE_TREE/docs/." docs/
cp "$SOURCE_TREE/.gitignore" "$SOURCE_TREE/pyproject.toml" "$SOURCE_TREE/README.md" .
rm -f tests/test_server_activation.py
find src configs tests docs -type d -name '__pycache__' -prune -exec rm -rf -- {} +
find src -type d -name '*.egg-info' -prune -exec rm -rf -- {} +
find src -type f -name '*.before_tta' -delete
```

Expected: only the publication whitelist is present outside `.git`. The recursive removals are restricted to the freshly cloned publication tree and validated source subdirectories; do not run them if `pwd` is not `$REPO_TREE`.

- [ ] **Step 5: Replace private locations with environment-driven defaults**

In `configs/segformer_b4_uav.py`, derive all roots from `UAV_SEG_DATA_ROOT`, `UAV_SEG_WORKSPACE_ROOT`, and `UAV_SEG_SPLIT_ROOT`, falling back only to repository-relative `data/`, `work_dirs/`, and `splits/`. In `README.md`, document only those variable names and generic relative examples; remove infrastructure-specific setup and historical machine inventory.

- [ ] **Step 6: Strengthen the safety test**

Add private absolute filesystem prefixes, provider-specific workspace identifiers, IPv4 endpoint assignments, and URL credential syntax to the forbidden patterns in `tests/test_repository_safety.py`. Construct private-prefix test fixtures from harmless string fragments so the repository itself does not publish an infrastructure location. Keep the existing rules forbidding endpoint and credential assignments and sensitive artifact suffixes.

- [ ] **Step 7: Stage, test, and scan every candidate file before commit**

Run:

```bash
git add -A
pytest -q
ruff check src tests configs
git diff --cached --check
git grep -nEi 'ssh[[:space:]]+-p|(password|passwd|token|secret)[[:space:]]*[:=][[:space:]]*[^[:space:]]+|BEGIN .*PRIVATE KEY' -- ':!tests/test_repository_safety.py'
git status --short
```

Expected: tests and Ruff pass; `git diff --cached --check` passes; the secret scan returns no infrastructure or credential assignments.

- [ ] **Step 8: Verify no large or sensitive files are staged**

Run:

```bash
git diff --cached --name-only | grep -Ei '\.(pth|pt|ckpt|zip|pem|key|png|jpg|jpeg|log|env)$' && exit 1 || true
git diff --cached --numstat
```

Expected: no data, images, weights, credentials, archives, environment files, or logs are staged.

- [ ] **Step 9: Commit the replacement snapshot**

Run:

```bash
git add .
git commit -m "feat: publish closed-set UAV segmentation pipeline"
```

Expected: one commit containing the old tracked-file removals and the new sanitized source snapshot.

- [ ] **Step 10: Re-run the safety checks against tracked files**

Run:

```bash
pytest tests/test_repository_safety.py -q
git status --short
git show --stat --oneline HEAD
```

Expected: safety tests pass, worktree is clean, and the commit contains only the intended source, configs, tests, and docs.

- [ ] **Step 11: Push only after authentication succeeds without embedding credentials**

Run:

```bash
git push origin HEAD:main
```

Expected: push succeeds using an existing credential manager or interactive authorization. Never place a token in a remote URL, command argument, file, commit, or transcript. If authorization is unavailable, stop and request user authentication rather than weakening this rule.
