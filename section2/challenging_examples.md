# Challenging Examples

## One likely-to-fail example per category

- `Simple`: `my brother who loud ran home`
  Why: the inserted modifier can tempt the model to hallucinate a subordinate clause even though the sentence is malformed and still structurally closer to one clause.

- `Compound`: `i ran home an my sister stayd`
  Why: the misspelled coordinator can make the model misread the sentence as a fragment or a single-clause sequence.

- `Complex`: `when i got there the door was shut`
  Why: the leading subordinate clause is clear to a human, but malformed punctuation may cause the model to collapse the structure into `Simple`.

- `Compound-Complex`: `when i got there the door was shut and my brother was gone`
  Why: the model may undercount the second independent clause and label it `Complex`.

- `Incomplete`: `because i got there and`
  Why: the opening marker plus trailing conjunction can tempt the model to repair the sentence mentally and mislabel it as `Complex`.

## Incomplete examples with expected outputs

### Embedded sentence should be found

Input:

```text
becaus i go home and
```

Expected output:

```json
{
  "sentence": "becaus i go home and",
  "label": "Simple",
  "agent_path": ["classifier_agent", "embedded_sentence_agent"],
  "embedded_sentence": "i go home",
  "original_flag": "Incomplete"
}
```

### No embedded sentence should be found

Input:

```text
after the rain but not
```

Expected output:

```json
{
  "sentence": "after the rain but not",
  "label": "Incomplete",
  "agent_path": ["classifier_agent", "embedded_sentence_agent"],
  "embedded_sentence": null,
  "original_flag": "Incomplete"
}
```
