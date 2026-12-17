import numpy as np
import pytest

from face_engine import best_match, cosine_similarity, preprocess_frame


def test_preprocess_frame_preserves_shape_and_type() -> None:
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    result = preprocess_frame(frame)

    assert result.shape == frame.shape
    assert result.dtype == np.uint8


def test_preprocess_frame_rejects_invalid_image() -> None:
    with pytest.raises(ValueError, match="BGR image"):
        preprocess_frame(np.zeros((10, 10), dtype=np.uint8))


def test_cosine_similarity_handles_zero_vectors() -> None:
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)


def test_best_match_returns_closest_identity_and_similarity() -> None:
    name, score = best_match(
        [1.0, 0.0],
        {"Ada": [[0.0, 1.0]], "Grace": [[0.9, 0.1]]},
    )

    assert name == "Grace"
    assert score > 0.99


def test_best_match_handles_empty_gallery() -> None:
    assert best_match([1.0, 0.0], {}) == (None, 0.0)


def test_cosine_similarity_rejects_different_dimensions() -> None:
    with pytest.raises(ValueError, match="same non-zero length"):
        cosine_similarity([1.0], [1.0, 0.0])
