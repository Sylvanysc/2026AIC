from pathlib import Path

import numpy as np
import pytest
from PIL import Image


def save_rgb(path: Path, size: tuple[int, int] = (16, 16)) -> None:
    Image.new("RGB", size, color=(16, 32, 64)).save(path)


def save_mask(path: Path, values: tuple[int, ...] = (0, 1, 8), size=(16, 16)) -> None:
    array = np.ones((size[1], size[0]), dtype=np.uint8)
    for column, value in enumerate(values):
        array[:, column] = value
    Image.fromarray(array, mode="L").save(path)


@pytest.fixture
def training_tree(tmp_path: Path) -> Path:
    root = tmp_path / "train"
    images = root / "images"
    masks = root / "masks"
    images.mkdir(parents=True)
    masks.mkdir()
    for index, values in enumerate(((1, 2), (3, 4), (5, 7, 8))):
        name = f"{index:04d}.png"
        save_rgb(images / name)
        save_mask(masks / name, values)
    return root


@pytest.fixture
def test_images(tmp_path: Path) -> Path:
    root = tmp_path / "test_images"
    root.mkdir()
    save_rgb(root / "test1_1.png")
    save_rgb(root / "test1_2.png")
    return root

