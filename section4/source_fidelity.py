from __future__ import annotations

import difflib
import re


_TOKEN_RE = re.compile(r"\S+")


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text)


def _normalize_token(token: str) -> str:
    token = token.lower().strip(".,!?;:\"'()[]{}")
    token = re.sub(r"(.)\1{2,}", r"\1\1", token)
    token = token.replace("0", "o").replace("1", "l")
    return token


def _silent_normalization_count(ground_truth_tokens: list[str], predicted_tokens: list[str]) -> int:
    matcher = difflib.SequenceMatcher(a=ground_truth_tokens, b=predicted_tokens)
    silent_changes = 0
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag != "replace":
            continue
        gt_slice = ground_truth_tokens[i1:i2]
        pred_slice = predicted_tokens[j1:j2]
        for gt_token, pred_token in zip(gt_slice, pred_slice):
            if gt_token == pred_token:
                continue
            if _normalize_token(gt_token) == _normalize_token(pred_token):
                silent_changes += 1
    return silent_changes


def sfs(ground_truth: str, predicted: str) -> float:
    """
    Source Fidelity Score.

    Measures how often the prediction preserves the exact token surface form
    from the source, penalizing aligned token substitutions whose normalized
    forms match even though the original forms do not.
    """

    gt_tokens = _tokens(ground_truth)
    pred_tokens = _tokens(predicted)
    if not gt_tokens:
        return 1.0 if not pred_tokens else 0.0

    silent_changes = _silent_normalization_count(gt_tokens, pred_tokens)
    return max(0.0, 1.0 - (silent_changes / len(gt_tokens)))
