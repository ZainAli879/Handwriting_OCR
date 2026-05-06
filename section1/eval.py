from __future__ import annotations

import json
import os
import sys
from typing import Any

import Levenshtein
from tabulate import tabulate

from section1.ocr_pipeline import segment_sentences


def character_error_rate(ground_truth: str, predicted: str) -> float:
    if len(ground_truth) == 0:
        return 0.0 if predicted == "" else 1.0
    distance = Levenshtein.distance(ground_truth, predicted)
    return distance / len(ground_truth)


def _levenshtein_distance_tokens(a: list[str], b: list[str]) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)

    prev_row = list(range(len(b) + 1))
    for i, token_a in enumerate(a, start=1):
        current_row = [i]
        for j, token_b in enumerate(b, start=1):
            insert_cost = current_row[j - 1] + 1
            delete_cost = prev_row[j] + 1
            replace_cost = prev_row[j - 1] + (0 if token_a == token_b else 1)
            current_row.append(min(insert_cost, delete_cost, replace_cost))
        prev_row = current_row
    return prev_row[-1]


def word_error_rate(ground_truth: str, predicted: str) -> float:
    gt_tokens = ground_truth.split()
    pred_tokens = predicted.split()
    if len(gt_tokens) == 0:
        return 0.0 if len(pred_tokens) == 0 else 1.0
    distance = _levenshtein_distance_tokens(gt_tokens, pred_tokens)
    return distance / len(gt_tokens)


def _token_overlap_ratio(a_tokens: list[str], b_tokens: list[str]) -> float:
    if not a_tokens or not b_tokens:
        return 0.0
    a_counts: dict[str, int] = {}
    b_counts: dict[str, int] = {}
    for token in a_tokens:
        a_counts[token] = a_counts.get(token, 0) + 1
    for token in b_tokens:
        b_counts[token] = b_counts.get(token, 0) + 1

    overlap = 0
    for token, count in a_counts.items():
        overlap += min(count, b_counts.get(token, 0))

    return overlap / max(len(a_tokens), len(b_tokens))


def sentence_f1(ground_truth: str, predicted: str) -> float:
    gt_sentences = segment_sentences(ground_truth)
    pred_sentences = segment_sentences(predicted)

    if not gt_sentences and not pred_sentences:
        return 1.0
    if not gt_sentences or not pred_sentences:
        return 0.0

    matched_gt = set()
    matches = 0

    for pred in pred_sentences:
        pred_tokens = [token.lower() for token in pred.split()]
        best_idx = None
        best_overlap = 0.0
        for idx, gt in enumerate(gt_sentences):
            if idx in matched_gt:
                continue
            gt_tokens = [token.lower() for token in gt.split()]
            overlap = _token_overlap_ratio(pred_tokens, gt_tokens)
            if overlap >= 0.5 and overlap > best_overlap:
                best_overlap = overlap
                best_idx = idx
        if best_idx is not None:
            matched_gt.add(best_idx)
            matches += 1

    precision = matches / len(pred_sentences) if pred_sentences else 0.0
    recall = matches / len(gt_sentences) if gt_sentences else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def source_fidelity_error_rate(ground_truth: str, predicted: str) -> float:
    """
    Calculate the Source Fidelity Error Rate (SFER).

    SFER measures the proportion of tokens where the prediction silently
    normalizes or corrects non-standard source forms. This metric penalizes
    OCR outputs that "clean up" the text by correcting unusual spellings,
    changing capitalization, or normalizing invented words - even when the
    prediction is linguistically "better."

    For verbatim transcription, preserving the original form matters:
    - Ground truth "teh" should not be "corrected" to "the"
    - Ground truth "LOUD" should not be lowercased to "loud"
    - Ground truth " colour " should not be normalized to "color"

    SFER compares tokens at the character level and flags cases where the
    prediction deviates from the ground truth in ways that suggest
    normalization rather than raw OCR error.

    Returns a value between 0.0 (perfect fidelity) and 1.0 (complete fidelity loss).
    """
    if not ground_truth and not predicted:
        return 0.0
    if not ground_truth or not predicted:
        return 1.0

    gt_tokens = ground_truth.split()
    pred_tokens = predicted.split()

    if not gt_tokens:
        return 0.0 if not pred_tokens else 1.0

    fidelity_violations = 0
    total_tokens = len(gt_tokens)

    # Compare tokens positionally up to the length of the shorter sequence
    min_len = min(len(gt_tokens), len(pred_tokens))
    for i in range(min_len):
        gt_tok = gt_tokens[i]
        pred_tok = pred_tokens[i]

        # Exact match = perfect fidelity
        if gt_tok == pred_tok:
            continue

        # Check for silent normalization patterns
        gt_lower = gt_tok.lower()
        pred_lower = pred_tok.lower()

        # Case 1: Character-level Levenshtein distance is small but not exact
        # This catches minor "corrections" that OCR might make
        char_dist = Levenshtein.distance(gt_tok, pred_tok)
        if char_dist > 0:
            # Distinguish between raw OCR errors and silent corrections
            # If the lowercase versions match, it's a case normalization
            if gt_lower == pred_lower:
                # Case change detected (e.g., "LOUD" -> "loud")
                fidelity_violations += 0.5
            elif Levenshtein.distance(gt_lower, pred_lower) <= 1 and len(gt_tok) > 3:
                # Minor spelling "correction" detected (e.g., "teh" -> "the")
                fidelity_violations += 0.7
            else:
                # General character difference - count at reduced weight since
                # some character errors are genuine OCR mistakes, not fidelity issues
                fidelity_violations += 0.3

    # Penalize for extra or missing tokens ( structural changes)
    len_diff = abs(len(gt_tokens) - len(pred_tokens))
    fidelity_violations += len_diff * 0.5

    return min(1.0, fidelity_violations / total_tokens) if total_tokens > 0 else 0.0


def composite_score(cer: float, wer: float, sent_f1: float, sfer: float | None = None) -> float:
    """
    Compute a composite quality score combining multiple metrics.

    By default uses: 0.4 * (1 - CER) + 0.3 * (1 - WER) + 0.3 * sentence_F1

    When SFER is provided, the weighting adjusts to incorporate fidelity:
    0.35 * (1 - CER) + 0.25 * (1 - WER) + 0.25 * sentence_F1 + 0.15 * (1 - SFER)

    Parameters:
        cer: Character Error Rate (0-1, lower is better)
        wer: Word Error Rate (0-1, lower is better)
        sent_f1: Sentence F1 score (0-1, higher is better)
        sfer: Source Fidelity Error Rate (0-1, lower is better), optional

    Returns a score between 0.0 and 1.0 (higher is better).
    """
    if sfer is not None:
        score = 0.35 * (1 - cer) + 0.25 * (1 - wer) + 0.25 * sent_f1 + 0.15 * (1 - sfer)
    else:
        score = 0.4 * (1 - cer) + 0.3 * (1 - wer) + 0.3 * sent_f1
    return max(0.0, min(1.0, score))


def evaluate_file(json_path: str) -> dict:
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"JSON path does not exist: {json_path}")

    with open(json_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)

    if not isinstance(data, list):
        raise ValueError("Expected a list of evaluation samples")

    per_sample: list[dict[str, Any]] = []
    for item in data:
        sample_id = str(item.get("sample_id", ""))
        ground_truth = str(item.get("ground_truth", ""))
        predicted = str(item.get("predicted", ""))

        cer = character_error_rate(ground_truth, predicted)
        wer = word_error_rate(ground_truth, predicted)
        sent_f1 = sentence_f1(ground_truth, predicted)
        sfer = source_fidelity_error_rate(ground_truth, predicted)
        comp = composite_score(cer, wer, sent_f1, sfer)

        per_sample.append(
            {
                "sample_id": sample_id,
                "cer": cer,
                "wer": wer,
                "sentence_f1": sent_f1,
                "sfer": sfer,
                "composite": comp,
            }
        )

    avg_cer = sum(item["cer"] for item in per_sample) / len(per_sample) if per_sample else 0.0
    avg_wer = sum(item["wer"] for item in per_sample) / len(per_sample) if per_sample else 0.0
    avg_f1 = (
        sum(item["sentence_f1"] for item in per_sample) / len(per_sample) if per_sample else 0.0
    )
    avg_sfer = (
        sum(item["sfer"] for item in per_sample) / len(per_sample) if per_sample else 0.0
    )
    avg_comp = (
        sum(item["composite"] for item in per_sample) / len(per_sample) if per_sample else 0.0
    )

    sample_table = [
        [
            item["sample_id"],
            f"{item['cer']:.4f}",
            f"{item['wer']:.4f}",
            f"{item['sentence_f1']:.4f}",
            f"{item['sfer']:.4f}",
            f"{item['composite']:.4f}",
        ]
        for item in per_sample
    ]
    summary_table = [
        ["avg", f"{avg_cer:.4f}", f"{avg_wer:.4f}", f"{avg_f1:.4f}", f"{avg_sfer:.4f}", f"{avg_comp:.4f}"]
    ]

    print("Per-sample metrics")
    print(tabulate(sample_table, headers=["sample_id", "cer", "wer", "sentence_f1", "sfer", "composite"]))
    print("\nSummary")
    print(tabulate(summary_table, headers=["set", "cer", "wer", "sentence_f1", "sfer", "composite"]))

    return {
        "per_sample": per_sample,
        "summary": {
            "cer": avg_cer,
            "wer": avg_wer,
            "sentence_f1": avg_f1,
            "sfer": avg_sfer,
            "composite": avg_comp,
        },
    }


def _usage() -> None:
    print("Usage: python section1/eval.py path/to/eval_input.json")


def main() -> int:
    if len(sys.argv) != 2:
        _usage()
        return 1
    evaluate_file(sys.argv[1])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())