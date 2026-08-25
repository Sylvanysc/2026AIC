from pathlib import Path

import pytest

from aic_uav.split import make_split, validate_split


def test_make_split_is_disjoint_complete_and_deterministic(
    training_tree: Path,
    tmp_path: Path,
) -> None:
    first = make_split(training_tree, tmp_path / "a", val_ratio=1 / 3, seed=2026)
    second = make_split(training_tree, tmp_path / "b", val_ratio=1 / 3, seed=2026)

    assert first.train_names == second.train_names
    assert first.val_names == second.val_names
    assert set(first.train_names).isdisjoint(first.val_names)
    assert set(first.train_names) | set(first.val_names) == {"0000", "0001", "0002"}
    assert first.train_file.read_bytes() == second.train_file.read_bytes()
    assert first.val_file.read_bytes() == second.val_file.read_bytes()


def test_make_split_prefers_sample_covering_more_rare_labels(
    training_tree: Path,
    tmp_path: Path,
) -> None:
    summary = make_split(training_tree, tmp_path / "split", val_ratio=1 / 3)

    assert summary.val_names == ("0002",)
    assert summary.val_file.read_text(encoding="utf-8") == "0002\n"


@pytest.mark.parametrize("ratio", [0, 0.01, 1, 1.1])
def test_make_split_rejects_ratio_that_leaves_an_empty_split(
    training_tree: Path,
    tmp_path: Path,
    ratio: float,
) -> None:
    output = tmp_path / "split"

    with pytest.raises(ValueError, match="both splits non-empty"):
        make_split(training_tree, output, val_ratio=ratio)

    assert not output.exists()


def test_validate_split_accepts_exact_shared_lists(
    training_tree: Path,
    tmp_path: Path,
) -> None:
    split_dir = tmp_path / "shared"
    split_dir.mkdir()
    (split_dir / "train.txt").write_text("0000\n0001\n", encoding="utf-8")
    (split_dir / "val.txt").write_text("0002\n", encoding="utf-8")

    summary = validate_split(training_tree, split_dir)

    assert summary.train_names == ("0000", "0001")
    assert summary.val_names == ("0002",)


@pytest.mark.parametrize(
    ("train", "val", "message"),
    [
        ("0000\n0001\n", "0001\n0002\n", "overlap"),
        ("0000\n", "0002\n", "missing or unknown"),
        ("0000\n0001\n", "0002\n9999\n", "missing or unknown"),
        ("0000\n0000\n0001\n", "0002\n", "duplicate"),
    ],
)
def test_validate_split_rejects_invalid_shared_lists(
    training_tree: Path,
    tmp_path: Path,
    train: str,
    val: str,
    message: str,
) -> None:
    split_dir = tmp_path / "shared"
    split_dir.mkdir()
    (split_dir / "train.txt").write_text(train, encoding="utf-8")
    (split_dir / "val.txt").write_text(val, encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        validate_split(training_tree, split_dir)


def test_validate_split_rejects_source_group_leakage(
    training_tree: Path,
    tmp_path: Path,
) -> None:
    split_dir = tmp_path / "shared"
    split_dir.mkdir()
    (split_dir / "train.txt").write_text("0000\n0001\n", encoding="utf-8")
    (split_dir / "val.txt").write_text("0002\n", encoding="utf-8")
    groups = tmp_path / "groups.txt"
    groups.write_text("0000 scene_a\n0001 scene_b\n0002 scene_a\n", encoding="utf-8")

    with pytest.raises(ValueError, match="source groups cross"):
        validate_split(training_tree, split_dir, groups_file=groups)
