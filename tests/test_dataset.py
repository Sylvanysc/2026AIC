from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from aic_uav.dataset import validate_test_data, validate_training_data


def test_validate_training_data_reports_matching_pairs(training_tree: Path):
    summary = validate_training_data(training_tree, expected_size=(16, 16))

    assert summary.image_count == 3
    assert summary.mask_count == 3
    assert summary.names == ("0000", "0001", "0002")


def test_validate_training_data_rejects_unmatched_names(training_tree: Path):
    (training_tree / "masks" / "0002.png").unlink()

    with pytest.raises(ValueError, match="filename sets differ"):
        validate_training_data(training_tree, expected_size=(16, 16))


def test_validate_training_data_rejects_wrong_image_mode(training_tree: Path):
    Image.new("L", (16, 16)).save(training_tree / "images" / "0000.png")

    with pytest.raises(ValueError, match=r"0000\.png.*RGB"):
        validate_training_data(training_tree, expected_size=(16, 16))


def test_validate_training_data_rejects_wrong_mask_size(training_tree: Path):
    Image.new("L", (8, 8), color=1).save(training_tree / "masks" / "0001.png")

    with pytest.raises(ValueError, match=r"0001\.png.*16x16"):
        validate_training_data(training_tree, expected_size=(16, 16))


def test_validate_training_data_rejects_illegal_mask_id(training_tree: Path):
    invalid = np.full((16, 16), 9, dtype=np.uint8)
    Image.fromarray(invalid, mode="L").save(training_tree / "masks" / "0002.png")

    with pytest.raises(ValueError, match=r"0002\.png.*0\.\.8"):
        validate_training_data(training_tree, expected_size=(16, 16))


def test_validate_test_data_rejects_non_png_file(test_images: Path):
    (test_images / "notes.txt").write_text("unexpected", encoding="utf-8")

    with pytest.raises(ValueError, match=r"notes\.txt.*PNG"):
        validate_test_data(test_images, expected_size=(16, 16))
