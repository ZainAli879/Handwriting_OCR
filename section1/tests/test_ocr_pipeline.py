from __future__ import annotations

import cv2
import numpy as np

from section1.ocr_pipeline import (
    _parse_paddle_ocr_results,
    extract_text_and_sentences,
    remove_page_metadata,
    segment_sentences,
)


def test_segment_sentences_normal_text() -> None:
    text = "This is a test. Another one!"
    sentences = segment_sentences(text)
    assert sentences == ["This is a test.", "Another one!"]


def test_segment_sentences_preserves_spelling() -> None:
    text = "I luv teh speling."
    sentences = segment_sentences(text)
    assert "luv" in sentences[0]
    assert "speling" in sentences[0]


def test_metadata_removal_excludes_page_metadata() -> None:
    ocr_regions = [
        {
            "text": "Name: Jane",
            "confidence": 0.9,
            "bbox": [[0, 5], [100, 5], [100, 25], [0, 25]],
        },
        {
            "text": "This is body text.",
            "confidence": 0.9,
            "bbox": [[0, 200], [200, 200], [200, 220], [0, 220]],
        },
    ]
    filtered = remove_page_metadata(ocr_regions)
    assert len(filtered) == 1
    assert filtered[0]["text"].startswith("This is")


def test_low_confidence_region_filtering(tmp_path, monkeypatch) -> None:
    image = np.full((50, 50, 3), 255, dtype=np.uint8)
    path = tmp_path / "dummy.png"
    cv2.imwrite(str(path), image)

    fake_regions = [
        {"text": "Hello", "confidence": 0.9, "bbox": [[0, 40], [10, 40], [10, 45], [0, 45]]},
        {"text": "blargh", "confidence": 0.2, "bbox": [[0, 20], [10, 20], [10, 25], [0, 25]]},
    ]

    monkeypatch.setattr("section1.ocr_pipeline.run_easyocr", lambda img: fake_regions)

    result = extract_text_and_sentences(str(path))
    assert len(result["low_confidence_regions"]) == 1
    assert result["low_confidence_regions"][0]["text"] == "blargh"
    assert "blargh" in result["raw_text"]


def test_extract_text_excludes_page_metadata_from_sentences(tmp_path, monkeypatch) -> None:
    image = np.full((120, 240, 3), 255, dtype=np.uint8)
    path = tmp_path / "metadata.png"
    cv2.imwrite(str(path), image)

    fake_regions = [
        {
            "text": "Name: Jane",
            "confidence": 0.95,
            "bbox": [[0, 5], [100, 5], [100, 25], [0, 25]],
        },
        {
            "text": "This is body text.",
            "confidence": 0.92,
            "bbox": [[0, 90], [180, 90], [180, 120], [0, 120]],
        },
    ]

    monkeypatch.setattr("section1.ocr_pipeline._run_easyocr_on_lines", lambda gray, binary: fake_regions)
    monkeypatch.setattr("section1.ocr_pipeline.run_easyocr", lambda img: fake_regions)
    monkeypatch.setattr("section1.ocr_pipeline._run_tesseract", lambda img: [])
    monkeypatch.setattr("section1.ocr_pipeline.run_paddleocr", lambda img: [])

    result = extract_text_and_sentences(str(path))

    assert "Name: Jane" in result["raw_text"]
    assert result["sentences"] == ["This is body text."]
    assert "Name: Jane" not in result["usable_text"]


def test_parse_paddleocr_legacy_results() -> None:
    results = [
        [
            [
                [[1, 2], [11, 2], [11, 12], [1, 12]],
                ("Hello", 0.87),
            ]
        ]
    ]

    regions = _parse_paddle_ocr_results(results)

    assert regions == [
        {
            "text": "Hello",
            "confidence": 0.87,
            "bbox": [[1, 2], [11, 2], [11, 12], [1, 12]],
        }
    ]
