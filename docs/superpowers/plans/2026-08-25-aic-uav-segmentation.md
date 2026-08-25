# AIC UAV Segmentation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a concise, tested local codebase for validating AIC UAV data, training SegFormer-B4, predicting the preliminary test set, and packaging a rule-compliant submission.

**Architecture:** Keep competition-specific behavior in a small `aic_uav` package and delegate model training/inference to MMSegmentation 1.2.2 and MMEngine 0.10.7. Centralize label semantics, fail fast on invalid data, and expose one argparse CLI whose documented commands are exercised by tests.

**Tech Stack:** Python 3.12, NumPy, Pillow, PyTorch 2.8, MMCV 2.1, MMEngine 0.10.7, MMSegmentation 1.2.2, pytest, Ruff.

**Spec:** `docs/superpowers/specs/2026-08-25-aic-uav-segmentation-design.md`

## Global Constraints

- Target server paths default to `/root/autodl-tmp/aic_data` and `/root/autodl-tmp/aic_work_dirs`.
- Raw label 0 is ignored; raw labels 1–8 map to internal model labels 0–7.
- Submission masks are 1024×1024 mode `L` PNG files with IDs 1–8 and exact test filenames.
- Do not store credentials, datasets, weights, checkpoints, logs, predictions, ZIP files, registration materials, or competition attachments in Git.
- No production function is added without first observing its focused test fail for the expected missing behavior.
- README commands are documented only after their CLI tests pass.
- References use original papers, official registries, official documentation, or official author repositories.

---

### Task 1: Project Safety and Label Semantics

**Files:**
- Create: `.gitignore`
- Create: `pyproject.toml`
- Create: `src/aic_uav/__init__.py`
- Create: `src/aic_uav/labels.py`
- Test: `tests/test_labels.py`

**Interfaces:**
- Produces: `RAW_IGNORE_ID`, `MMSEG_IGNORE_ID`, `CLASS_NAMES`, `CLASS_WEIGHTS`, `to_internal(mask)`, and `to_submission(mask)`.

- [ ] **Step 1: Add a failing label contract test**

```python
import numpy as np
import pytest

from aic_uav.labels import to_internal, to_submission


def test_label_round_trip_preserves_valid_classes_and_ignores_zero():
    raw = np.array([[0, 1, 8]], dtype=np.uint8)
    internal = to_internal(raw)
    assert internal.tolist() == [[255, 0, 7]]
    assert to_submission(internal[:, 1:]).tolist() == [[1, 8]]


def test_submission_mapping_rejects_ignore_pixels():
    with pytest.raises(ValueError, match="internal labels"):
        to_submission(np.array([[255]], dtype=np.uint8))
```

- [ ] **Step 2: Run the focused test and verify RED**

Run: `pytest tests/test_labels.py -q`
Expected: FAIL because `aic_uav.labels` does not exist.

- [ ] **Step 3: Implement the minimal vectorized mapping**

```python
RAW_IGNORE_ID = 0
MMSEG_IGNORE_ID = 255
CLASS_NAMES = ("background", "building", "road", "water", "barren", "forest", "agricultural", "vehicle")
CLASS_WEIGHTS = (0.4215, 0.5218, 0.7469, 0.8894, 1.6470, 0.4158, 0.8370, 2.5206)


def to_internal(mask):
    array = np.asarray(mask, dtype=np.uint8)
    if np.any(array > 8):
        raise ValueError("raw labels must be in 0..8")
    return np.where(array == 0, 255, array - 1).astype(np.uint8)


def to_submission(mask):
    array = np.asarray(mask)
    if np.any((array < 0) | (array > 7)):
        raise ValueError("internal labels must be in 0..7")
    return (array + 1).astype(np.uint8)
```

- [ ] **Step 4: Add packaging and ignore rules, then verify GREEN**

Run: `pytest tests/test_labels.py -q`
Expected: 2 passed.

Run: `ruff check src tests`
Expected: no errors.

- [ ] **Step 5: Commit**

```bash
git add .gitignore pyproject.toml src/aic_uav tests/test_labels.py
git commit -m "feat: define AIC label semantics"
```

### Task 2: Dataset Validation

**Files:**
- Create: `src/aic_uav/dataset.py`
- Create: `tests/conftest.py`
- Test: `tests/test_dataset.py`

**Interfaces:**
- Consumes: raw label constraints from `aic_uav.labels`.
- Produces: `DatasetSummary`, `validate_training_data(root, expected_size)`, and `validate_test_data(root, expected_size)`.

- [ ] **Step 1: Write failing tests for valid and invalid pairs**

```python
def test_validate_training_data_reports_matching_pairs(training_tree):
    summary = validate_training_data(training_tree, expected_size=(16, 16))
    assert summary.image_count == 3
    assert summary.mask_count == 3


def test_validate_training_data_rejects_unmatched_names(training_tree):
    (training_tree / "masks" / "0002.png").unlink()
    with pytest.raises(ValueError, match="filename sets differ"):
        validate_training_data(training_tree, expected_size=(16, 16))
```

- [ ] **Step 2: Run the focused tests and verify RED**

Run: `pytest tests/test_dataset.py -q`
Expected: FAIL because `validate_training_data` is missing.

- [ ] **Step 3: Implement exact scanning and image checks**

Implement one private `_png_files`, one private `_check_image`, and public validators. Open every PNG with Pillow; require RGB images, L masks, exact size, paired stems, and raw mask IDs contained in 0–8. Return counts and sorted names in an immutable dataclass.

```python
@dataclass(frozen=True)
class DatasetSummary:
    image_count: int
    mask_count: int
    names: tuple[str, ...]


def validate_training_data(root: Path, expected_size=(1024, 1024)) -> DatasetSummary:
    images = _png_files(root / "images")
    masks = _png_files(root / "masks")
    if images.keys() != masks.keys():
        raise ValueError("image and mask filename sets differ")
    for name in sorted(images):
        _check_image(images[name], "RGB", expected_size)
        _check_image(masks[name], "L", expected_size, check_labels=True)
    names = tuple(sorted(images))
    return DatasetSummary(len(images), len(masks), names)
```

- [ ] **Step 4: Add focused failures for wrong mode, size, suffix, and ID**

Run: `pytest tests/test_dataset.py -q`
Expected: all dataset tests pass and each error includes the offending path.

- [ ] **Step 5: Commit**

```bash
git add src/aic_uav/dataset.py tests/conftest.py tests/test_dataset.py
git commit -m "feat: validate AIC image datasets"
```

### Task 3: Deterministic Multilabel Split

**Files:**
- Create: `src/aic_uav/split.py`
- Test: `tests/test_split.py`

**Interfaces:**
- Consumes: validated training root and raw masks.
- Produces: `SplitSummary` and `make_split(data_root, output_dir, val_ratio=0.15, seed=2026)`.

- [ ] **Step 1: Write the failing deterministic split test**

```python
def test_make_split_is_disjoint_complete_and_deterministic(training_tree, tmp_path):
    first = make_split(training_tree, tmp_path / "a", val_ratio=1 / 3, seed=2026)
    second = make_split(training_tree, tmp_path / "b", val_ratio=1 / 3, seed=2026)
    assert first.train_names == second.train_names
    assert first.val_names == second.val_names
    assert set(first.train_names).isdisjoint(first.val_names)
    assert set(first.train_names) | set(first.val_names) == {"0000", "0001", "0002"}
```

- [ ] **Step 2: Run and verify RED**

Run: `pytest tests/test_split.py -q`
Expected: FAIL because `make_split` is missing.

- [ ] **Step 3: Implement a concise rare-label-first greedy split**

Build an `N×8` boolean presence matrix. Compute desired validation counts per class, repeatedly select the unassigned image that most reduces positive normalized class deficits, break ties with a seeded permutation, and fill remaining validation slots from that permutation. Write newline-terminated stems to `train.txt` and `val.txt` only after checking completeness, disjointness, and requested size.

```python
def make_split(data_root: Path, output_dir: Path, val_ratio=0.15, seed=2026) -> SplitSummary:
    names, presence = _presence_matrix(data_root / "masks")
    val_size = round(len(names) * val_ratio)
    if not 0 < val_size < len(names):
        raise ValueError("val_ratio must leave both splits non-empty")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(names))
    target = presence.sum(axis=0) * val_ratio
    selected: list[int] = []
    remaining = set(order.tolist())
    while remaining and len(selected) < val_size:
        current = presence[selected].sum(axis=0) if selected else np.zeros(8)
        deficit = np.maximum(target - current, 0) / np.maximum(target, 1)
        rank = {int(index): position for position, index in enumerate(order)}
        best = max(remaining, key=lambda index: (float(presence[index] @ deficit), -rank[index]))
        selected.append(best)
        remaining.remove(best)
    return _write_checked_split(names, selected, output_dir)
```

- [ ] **Step 4: Add balance and invalid-ratio tests, then verify GREEN**

Run: `pytest tests/test_split.py -q`
Expected: all split tests pass; repeated seeds produce byte-identical files.

- [ ] **Step 5: Commit**

```bash
git add src/aic_uav/split.py tests/test_split.py
git commit -m "feat: create deterministic multilabel splits"
```

### Task 4: Prediction and Submission Mapping

**Files:**
- Create: `src/aic_uav/predict.py`
- Test: `tests/test_predict.py`

**Interfaces:**
- Consumes: config path, checkpoint path, test image directory, output directory.
- Produces: `predict_directory(...) -> tuple[Path, ...]`.

- [ ] **Step 1: Write a failing test with injected official-API substitutes**

```python
def test_predict_directory_restores_raw_ids_and_writes_l_png(test_images, tmp_path):
    written = predict_directory(
        config=Path("config.py"),
        checkpoint=tmp_path / "model.pth",
        image_dir=test_images,
        output_dir=tmp_path / "predictions",
        init_model_fn=fake_init_model,
        inference_model_fn=fake_inference_model,
    )
    with Image.open(written[0]) as image:
        assert image.mode == "L"
        assert set(np.asarray(image).ravel()) == {1, 8}
```

- [ ] **Step 2: Run and verify RED**

Run: `pytest tests/test_predict.py -q`
Expected: FAIL because `predict_directory` is missing.

- [ ] **Step 3: Implement lazy MMSeg imports and deterministic batch prediction**

Validate paths, default the injected functions to `mmseg.apis.init_model` and `mmseg.apis.inference_model`, sort input PNGs, extract `result.pred_sem_seg.data`, require a 2-D 0–7 array matching input size, call `to_submission`, and save with `Image.fromarray(..., mode="L")`.

```python
def predict_directory(config, checkpoint, image_dir, output_dir, *, device="cuda:0", init_model_fn=None, inference_model_fn=None):
    if init_model_fn is None or inference_model_fn is None:
        from mmseg.apis import inference_model, init_model
        init_model_fn = init_model_fn or init_model
        inference_model_fn = inference_model_fn or inference_model
    checkpoint = Path(checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")
    model = init_model_fn(str(config), str(checkpoint), device=device)
    written = []
    for source in sorted(Path(image_dir).glob("*.png")):
        result = inference_model_fn(model, str(source))
        internal = np.asarray(result.pred_sem_seg.data.squeeze().cpu())
        output = Path(output_dir) / source.name
        Image.fromarray(to_submission(internal), mode="L").save(output)
        written.append(output)
    return tuple(written)
```

- [ ] **Step 4: Add tests for missing checkpoint, bad shape, and invalid prediction IDs**

Run: `pytest tests/test_predict.py -q`
Expected: all prediction tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/aic_uav/predict.py tests/test_predict.py
git commit -m "feat: add SegFormer batch prediction"
```

### Task 5: Submission Validation and Packaging

**Files:**
- Create: `src/aic_uav/submission.py`
- Test: `tests/test_submission.py`

**Interfaces:**
- Produces: `SubmissionSummary`, `validate_submission(test_dir, prediction_dir, expected_size)`, and `package_submission(test_dir, prediction_dir, output_zip, expected_size)`.

- [ ] **Step 1: Write failing validation and ZIP tests**

```python
def test_package_submission_contains_only_root_png_files(test_images, predictions, tmp_path):
    archive = package_submission(test_images, predictions, tmp_path / "submit.zip", expected_size=(16, 16))
    with ZipFile(archive) as bundle:
        assert bundle.namelist() == ["test1_1.png", "test1_2.png"]
```

- [ ] **Step 2: Run and verify RED**

Run: `pytest tests/test_submission.py -q`
Expected: FAIL because `package_submission` is missing.

- [ ] **Step 3: Implement validation before writing the archive**

Require exact filename equality, mode L, exact dimensions, no palette, and IDs 1–8. Sort names and write each file with its basename as `arcname`; do not create the ZIP when validation fails.

```python
def package_submission(test_dir, prediction_dir, output_zip, expected_size=(1024, 1024)):
    summary = validate_submission(test_dir, prediction_dir, expected_size)
    output_zip = Path(output_zip)
    with ZipFile(output_zip, "w", compression=ZIP_DEFLATED) as archive:
        for name in summary.names:
            archive.write(Path(prediction_dir) / name, arcname=name)
    return output_zip
```

- [ ] **Step 4: Add failure tests and verify GREEN**

Cover missing, extra, palette, RGB, wrong-size, ID 0, ID 9, and nested output paths.

Run: `pytest tests/test_submission.py -q`
Expected: all submission tests pass.

- [ ] **Step 5: Commit**

```bash
git add src/aic_uav/submission.py tests/test_submission.py
git commit -m "feat: validate and package submissions"
```

### Task 6: SegFormer-B4 Config and Training Launcher

**Files:**
- Create: `configs/segformer_b4_aic.py`
- Create: `src/aic_uav/train.py`
- Test: `tests/test_config.py`
- Test: `tests/test_train.py`

**Interfaces:**
- Produces: standalone MMEngine config and `run_training(config_path, cfg_options=None, runner_factory=None)`.

- [ ] **Step 1: Write failing config invariant tests**

Load the config with `runpy.run_path` and assert `num_classes == 8`, crop size 1024, `reduce_zero_label is True`, CE weights equal `CLASS_WEIGHTS`, Lovász weight 0.5, `AmpOptimWrapper`, accumulation 4, max iterations 120000, and whole-image inference.

- [ ] **Step 2: Run and verify RED**

Run: `pytest tests/test_config.py tests/test_train.py -q`
Expected: FAIL because config and launcher do not exist.

- [ ] **Step 3: Implement the standalone config and thin launcher**

The config defines MixVisionTransformer B4, SegFormerHead, `BaseSegDataset`, official ImageNet normalization, official B4 checkpoint URL, weighted CE plus Lovász, AdamW, warmup plus PolyLR, IoUMetric, and fixed default server paths. `run_training` loads `mmengine.Config`, merges explicit overrides, creates `Runner.from_cfg`, and calls `train()`.

```python
def run_training(config_path, cfg_options=None, runner_factory=None):
    from mmengine.config import Config
    from mmengine.runner import Runner

    cfg = Config.fromfile(str(config_path))
    if cfg_options:
        cfg.merge_from_dict(cfg_options)
    factory = runner_factory or Runner.from_cfg
    runner = factory(cfg)
    return runner.train()
```

```python
model = dict(
    type="EncoderDecoder",
    backbone=dict(type="MixVisionTransformer", embed_dims=64, num_layers=[3, 8, 27, 3]),
    decode_head=dict(type="SegformerHead", in_channels=[64, 128, 320, 512], num_classes=8),
    test_cfg=dict(mode="whole"),
)
optim_wrapper = dict(type="AmpOptimWrapper", accumulative_counts=4, clip_grad=dict(max_norm=1.0))
train_cfg = dict(type="IterBasedTrainLoop", max_iters=120000, val_interval=2000)
```

- [ ] **Step 4: Test launcher behavior with a recording runner factory**

Assert the exact config path is loaded, overrides are merged, and `train()` is called once. Run: `pytest tests/test_config.py tests/test_train.py -q`. Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add configs/segformer_b4_aic.py src/aic_uav/train.py tests/test_config.py tests/test_train.py
git commit -m "feat: configure SegFormer-B4 training"
```

### Task 7: Unified CLI and CPU End-to-End Test

**Files:**
- Create: `src/aic_uav/cli.py`
- Create: `tests/test_cli_e2e.py`
- Modify: `pyproject.toml`

**Interfaces:**
- Produces console script `aic-uav` and `main(argv=None) -> int`.

- [ ] **Step 1: Write a failing end-to-end CLI test**

Create synthetic train/test trees, invoke `main` for `validate-data`, `make-split`, injected test prediction, `validate-submission`, and `package`; assert return code 0 and a valid ZIP. Add a lightweight recording Runner test for the `train` subcommand.

- [ ] **Step 2: Run and verify RED**

Run: `pytest tests/test_cli_e2e.py -q`
Expected: FAIL because CLI parser is missing.

- [ ] **Step 3: Implement argparse subcommands without duplicated business logic**

Each handler parses paths and delegates once to the corresponding public function. Convert expected validation errors into `parser.error` messages and nonzero status; do not catch unexpected exceptions.

```python
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aic-uav")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("validate-data")
    commands.add_parser("make-split")
    commands.add_parser("train")
    commands.add_parser("predict")
    commands.add_parser("validate-submission")
    commands.add_parser("package")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return _HANDLERS[args.command](args)
```

- [ ] **Step 4: Run CLI and full test suites**

Run: `pytest tests/test_cli_e2e.py -q`
Expected: PASS.

Run: `pytest -q`
Expected: all tests pass.

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml src/aic_uav/cli.py tests/test_cli_e2e.py
git commit -m "feat: expose tested competition CLI"
```

### Task 8: Verified References and User Documentation

**Files:**
- Create: `README.md`
- Create: `docs/references.md`
- Test: `tests/test_documented_commands.py`

**Interfaces:**
- Consumes: stable CLI commands from Task 7.
- Produces: tested operator instructions and verified primary-source bibliography.

- [ ] **Step 1: Verify bibliography metadata against primary sources**

Record SegFormer, Lovász-Softmax, MMSegmentation 1.2.2, MMEngine optimizer wrapper, and the competition guide. Include author/title/venue/year plus DOI or arXiv link where applicable; do not cite blogs or search snippets.

- [ ] **Step 2: Write a failing documentation-command test**

Parse fenced `aic-uav` commands from README, replace documented paths with fixtures, and assert each command is recognized by `build_parser()` and has a matching CLI end-to-end test marker.

- [ ] **Step 3: Run and verify RED**

Run: `pytest tests/test_documented_commands.py -q`
Expected: FAIL because README and the command inventory are absent.

- [ ] **Step 4: Write only verified commands and explicit evidence labels**

Document local setup, data validation, split creation, training, prediction, validation, packaging, testing, fixed server defaults, and the distinction between local automated verification and pending GPU/platform results.

- [ ] **Step 5: Verify and commit**

Run: `pytest -q`
Expected: all tests pass.

Run: `ruff check src tests configs`
Expected: no errors.

```bash
git add README.md docs/references.md tests/test_documented_commands.py
git commit -m "docs: add tested workflow and references"
```

### Task 9: Final Local Verification and GitHub Publication

**Files:**
- Modify only files required by failures reproduced with a new failing regression test.

- [ ] **Step 1: Run the complete clean verification gate**

Run: `pytest -q`
Expected: all tests pass with no warnings.

Run: `ruff check src tests configs`
Expected: no errors.

Run: `python -m build`
Expected: sdist and wheel build successfully; `dist/` remains ignored.

- [ ] **Step 2: Inspect repository safety**

Run: `git status --short` and `git ls-files`.
Expected: no registration material, competition attachments, `.docx_review`, credentials, data, checkpoints, predictions, archives, environments, or caches are tracked.

- [ ] **Step 3: Add and verify the GitHub remote**

Run: `git remote add origin https://github.com/Sylvanysc/2026AIC.git` if absent, otherwise verify the existing URL exactly matches.

- [ ] **Step 4: Push only after every preceding gate passes**

Run: `git push -u origin main`.
Expected: the tested local `main` branch is published without excluded files.
