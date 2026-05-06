# Section 4.1 Source-Fidelity Score

## Formal definition

Let `G = [g1 ... gn]` be the ground-truth token sequence and `P = [p1 ... pm]` the predicted token sequence. Align the sequences with token-level edit alignment. A `silent normalization event` occurs when an aligned replacement changes the exact token surface form (`gi != pj`) but preserves a conservative normalized form (`N(gi) == N(pj)`), where `N` lowercases, strips boundary punctuation, collapses repeated characters beyond length two, and normalizes common OCR digit-letter confusions. Then:

```text
SFS(G, P) = 1 - silent_normalization_events / max(1, |G|)
```

SFS is high when the pipeline preserves source surface forms and drops when it silently regularizes them.

## Worked examples

### Example 1

Ground truth:

```text
I SAID noo!!!
```

Prediction:

```text
i said noo
```

CER is moderate because only case and punctuation changed, but SFS drops because the prediction normalized the original surface form.

### Example 2

Ground truth:

```text
Room 101 is coool
```

Prediction:

```text
Room lOl is cool
```

CER can stay relatively small, but SFS drops because both the elongated spelling and the digit-letter surface form were normalized away.

## Misleading edge case

SFS can over-penalize a prediction when two different mistakes collapse to the same normalized token, for example if punctuation is stripped by accident rather than by a true language-model-style correction.
