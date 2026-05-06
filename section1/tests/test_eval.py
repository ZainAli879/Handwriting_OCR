from __future__ import annotations

import json

from section1.eval import (
    character_error_rate,
    composite_score,
    evaluate_file,
    sentence_f1,
    word_error_rate,
)


def test_cer_exact_match() -> None:
    assert character_error_rate("abc", "abc") == 0.0


def test_wer_exact_match() -> None:
    assert word_error_rate("a b c", "a b c") == 0.0


def test_cer_non_match() -> None:
    assert character_error_rate("abc", "abd") > 0.0


def test_sentence_f1_exact_match() -> None:
    assert sentence_f1("Hello world.", "Hello world.") == 1.0


def test_composite_score_clamped() -> None:
    assert composite_score(2.0, 2.0, 2.0) == 0.0
    assert composite_score(-1.0, -1.0, 2.0) == 1.0


def test_evaluate_file_handles_json(tmp_path) -> None:
    data = [
        {
            "sample_id": "s1",
            "ground_truth": "Hello world.",
            "predicted": "Hello world.",
        }
    ]
    path = tmp_path / "eval.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    result = evaluate_file(str(path))
    assert "per_sample" in result
    assert "summary" in result
