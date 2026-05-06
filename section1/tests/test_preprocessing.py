from __future__ import annotations

import cv2
import numpy as np

from section1.preprocessing import preprocess_image


def _write_image(path, image: np.ndarray) -> None:
    ok = cv2.imwrite(str(path), image)
    if not ok:
        raise RuntimeError("Failed to write test image")


def _base_image(text: str, background: int = 255, color: int = 0) -> np.ndarray:
    image = np.full((200, 400, 3), background, dtype=np.uint8)
    cv2.putText(image, text, (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (color, color, color), 2)
    return image


def _rotate_image(image: np.ndarray, angle: float) -> np.ndarray:
    height, width = image.shape[:2]
    center = (width // 2, height // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE)


def test_preprocess_image_returns_array(tmp_path) -> None:
    path = tmp_path / "clean.png"
    _write_image(path, _base_image("Hello"))
    result = preprocess_image(str(path))
    assert isinstance(result, np.ndarray)
    assert result.ndim == 2


def test_preprocess_image_handles_clean_image(tmp_path) -> None:
    path = tmp_path / "clean.png"
    _write_image(path, _base_image("Clean"))
    result = preprocess_image(str(path))
    unique_vals = set(np.unique(result))
    assert unique_vals.issubset({0, 255})


def test_preprocess_image_handles_skewed_image(tmp_path) -> None:
    path = tmp_path / "skewed.png"
    skewed = _rotate_image(_base_image("Skew"), angle=10)
    _write_image(path, skewed)
    result = preprocess_image(str(path))
    assert isinstance(result, np.ndarray)
    assert result.shape == (200, 400)


def test_preprocess_image_handles_low_contrast_image(tmp_path) -> None:
    path = tmp_path / "low_contrast.png"
    low_contrast = _base_image("Faint", background=200, color=80)
    _write_image(path, low_contrast)
    result = preprocess_image(str(path))
    unique_vals = set(np.unique(result))
    assert len(unique_vals) > 1
