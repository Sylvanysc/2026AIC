from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from aic_uav.submission import package_submission, validate_submission


@pytest.fixture
def predictions(test_images: Path, tmp_path: Path) -> Path:
    root = tmp_path / "predictions"
    root.mkdir()
    array = np.ones((16, 16), dtype=np.uint8)
    array[:, 8:] = 8
    for source in test_images.iterdir():
        Image.fromarray(array).save(root / source.name)
    return root


def test_validate_submission_reports_exact_valid_files(
    test_images: Path,
    predictions: Path,
) -> None:
    summary = validate_submission(test_images, predictions, expected_size=(16, 16))

    assert summary.count == 2
    assert summary.names == ("test1_1.png", "test1_2.png")


def test_package_submission_contains_only_sorted_root_png_files(
    test_images: Path,
    predictions: Path,
    tmp_path: Path,
) -> None:
    output = tmp_path / "nested" / "submit.zip"
    archive = package_submission(
        test_images,
        predictions,
        output,
        expected_size=(16, 16),
    )

    assert archive == output
    with ZipFile(archive) as bundle:
        assert bundle.namelist() == ["test1_1.png", "test1_2.png"]


@pytest.mark.parametrize("problem", ["missing", "extra", "nested"])
def test_submission_rejects_filename_set_mismatches(
    test_images: Path,
    predictions: Path,
    tmp_path: Path,
    problem: str,
) -> None:
    if problem == "missing":
        (predictions / "test1_1.png").unlink()
    elif problem == "extra":
        Image.new("L", (16, 16), color=1).save(predictions / "extra.png")
    else:
        (predictions / "nested").mkdir()
    output = tmp_path / "submit.zip"

    with pytest.raises(ValueError, match="filename sets differ|only PNG files"):
        package_submission(test_images, predictions, output, expected_size=(16, 16))

    assert not output.exists()


@pytest.mark.parametrize(
    ("mode", "size", "value", "message"),
    [
        ("RGB", (16, 16), 1, "mode L"),
        ("P", (16, 16), 1, "mode L"),
        ("L", (15, 16), 1, "size 16x16"),
        ("L", (16, 16), 0, "IDs must be in 1..8"),
        ("L", (16, 16), 9, "IDs must be in 1..8"),
    ],
)
def test_submission_rejects_invalid_prediction_png(
    test_images: Path,
    predictions: Path,
    tmp_path: Path,
    mode: str,
    size: tuple[int, int],
    value: int,
    message: str,
) -> None:
    Image.new(mode, size, color=value).save(predictions / "test1_1.png")
    output = tmp_path / "submit.zip"

    with pytest.raises(ValueError, match=message):
        package_submission(test_images, predictions, output, expected_size=(16, 16))

    assert not output.exists()
