# Section 4.2 Hybrid OCR Fallback

I would only call a vision-capable LLM when the traditional OCR pipeline crosses a document-level or region-level risk threshold. The threshold should be based on a validation set, not intuition: for example, when region confidence falls below a tuned percentile, when low-confidence ratio exceeds a document threshold, or when a source-fidelity proxy on canary samples predicts unacceptable drift.

For merging, I would keep the traditional OCR result as the primary transcript and store the LLM result as a separate candidate for only the flagged regions. The merger should happen region by region, not by rewriting the whole page. If the traditional engine is high-confidence and the LLM disagrees, the traditional result wins by default. If both are low-confidence, the system should emit both candidates plus a review flag.

To prevent the fallback from correcting already-correct verbatim text, I would add three guardrails:

- only allow fallback on regions already flagged low-confidence by the traditional engine
- require the LLM to return verbatim text only, with no punctuation cleanup or spelling fixes
- compare the LLM output against the traditional output with a source-fidelity metric and block changes that look like normalization rather than true recovery

I would evaluate the hybrid approach against the traditional-only baseline on the same labelled set using CER, WER, sentence recovery, and source-fidelity metrics. The hybrid should only be adopted if it improves low-confidence-region accuracy without reducing verbatim preservation on the rest of the page.
