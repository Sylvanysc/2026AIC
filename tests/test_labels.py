import numpy as np
import pytest

from uav_seg.labels import to_internal, to_submission


def test_label_round_trip_preserves_valid_classes_and_ignores_zero():
    raw = np.array([[0, 1, 8]], dtype=np.uint8)

    internal = to_internal(raw)

    assert internal.tolist() == [[255, 0, 7]]
    assert to_submission(internal[:, 1:]).tolist() == [[1, 8]]


def test_submission_mapping_rejects_ignore_pixels():
    with pytest.raises(ValueError, match="internal labels"):
        to_submission(np.array([[255]], dtype=np.uint8))
