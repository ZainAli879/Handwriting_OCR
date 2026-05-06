from __future__ import annotations

from section4.source_fidelity import sfs


def test_sfs_exact_match_is_one() -> None:
    assert sfs("I SAID noo!!!", "I SAID noo!!!") == 1.0


def test_sfs_penalizes_silent_normalization() -> None:
    score = sfs("I SAID noo!!!", "i said noo")
    assert score < 1.0


def test_sfs_empty_ground_truth() -> None:
    assert sfs("", "") == 1.0
    assert sfs("", "text") == 0.0
