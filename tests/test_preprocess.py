import numpy as np
import pytest

from graph_dr.frontend.preprocess import (
    PreprocessingPathError,
    assert_raw_input_path,
    preprocess_array,
)


def test_raw_path_assertion_accepts_raw_and_rejects_processed():
    p = assert_raw_input_path("/content/drive/MyDrive/DiabeticRetinopathy/datasets/IDRiD/raw/img_01.jpg")
    assert "raw" in [part.lower() for part in p.parts]

    with pytest.raises(PreprocessingPathError):
        assert_raw_input_path("/content/drive/MyDrive/DiabeticRetinopathy/datasets/IDRiD/processed/img_01.png")

    with pytest.raises(PreprocessingPathError):
        assert_raw_input_path("/content/drive/MyDrive/GraphDR/cache/img_01.png")


def test_preprocess_array_deterministic_shape_and_values():
    rng = np.random.default_rng(42)
    img = np.zeros((600, 800, 3), dtype=np.uint8)
    # Create a lit circular fundus region in the center
    yy, xx = np.ogrid[:600, :800]
    mask = (yy - 300) ** 2 + (xx - 400) ** 2 <= 220 ** 2
    img[mask] = rng.integers(30, 220, size=(mask.sum(), 3), dtype=np.uint8)

    out1 = preprocess_array(img)
    out2 = preprocess_array(img)

    assert out1.shape == (512, 512, 3)
    assert out1.dtype == np.uint8
    assert np.array_equal(out1, out2)
