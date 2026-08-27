from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from uav_seg.predict import predict_directory_tta


def test_predict_directory_tta_flip_logits_are_unflipped_and_averaged(tmp_path):
    image_dir = tmp_path / "images"
    output_dir = tmp_path / "out"
    image_dir.mkdir()

    # 非对称图像，方便确认水平翻转确实发生
    rgb = np.array(
        [
            [[10, 20, 30], [40, 50, 60], [70, 80, 90]],
            [[11, 21, 31], [41, 51, 61], [71, 81, 91]],
        ],
        dtype=np.uint8,
    )
    Image.fromarray(rgb).save(image_dir / "test1_1.png")

    config = tmp_path / "config.py"
    checkpoint = tmp_path / "model.pth"
    config.write_text("# test")
    checkpoint.write_bytes(b"test")

    # 希望最终内部类别为：
    # 0 1 2
    # 3 4 5
    target = torch.tensor(
        [[0, 1, 2], [3, 4, 5]],
        dtype=torch.long,
    )

    logits = torch.zeros((8, 2, 3), dtype=torch.float32)
    for cls in range(8):
        logits[cls][target == cls] = 10.0

    calls = []

    def fake_init_model(config_path, checkpoint_path, device):
        return object()

    def fake_inference(model, image):
        calls.append(image)

        if len(calls) == 1:
            # 原图分支
            return SimpleNamespace(
                seg_logits=SimpleNamespace(data=logits.clone())
            )

        # 翻转图分支的输出坐标也是翻转后的，
        # TTA代码必须把它翻回原图坐标。
        return SimpleNamespace(
            seg_logits=SimpleNamespace(
                data=torch.flip(logits, dims=(-1,))
            )
        )

    written = predict_directory_tta(
        config,
        checkpoint,
        image_dir,
        output_dir,
        init_model_fn=fake_init_model,
        inference_model_fn=fake_inference,
    )

    assert len(calls) == 2
    # 两个分支必须统一使用 ndarray，避免 MMSeg pipeline
    # 在文件输入和 ndarray 输入之间切换。
    assert isinstance(calls[0], np.ndarray)
    assert isinstance(calls[1], np.ndarray)

    expected_bgr = rgb[:, :, ::-1]
    expected_flipped = expected_bgr[:, ::-1, :]

    assert np.array_equal(calls[0], expected_bgr)
    assert np.array_equal(calls[1], expected_flipped)

    result = np.array(Image.open(written[0]))

    # internal 0..7 -> submission 1..8
    assert np.array_equal(result, target.numpy() + 1)
