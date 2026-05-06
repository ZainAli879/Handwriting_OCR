# Section 3.2 Classification Model Deprecation

## Step-by-step migration plan

1. Freeze a benchmark dataset that includes:
   - normal sentences
   - `Incomplete` sentences
   - cases that should trigger embedded-sentence recovery
   - malformed and misspelled text
2. Define acceptance metrics:
   - overall label accuracy
   - `Incomplete` precision and recall
   - embedded-recovery success rate
   - missing-item response rate
   - latency and cost per 1,000 sentences
3. Implement all three candidate models behind the same backend interface.
4. Run offline benchmarks on both agents independently.
5. Eliminate any model that fails the routing-sensitive metrics, even if its aggregate accuracy looks good.
6. Pick the best candidate per agent, not necessarily the same one for both roles.
7. Run shadow mode in staging using real traffic replays.
8. Compare disagreement sets against the current production model and review the highest-risk deltas manually.
9. Promote the replacement to a canary deployment.
10. Cut over fully only after stable quality, latency, and error-rate metrics across the migration window.

## Rollout strategy

I would use `shadow mode` first, then `canary deployment`.

Shadow mode is safest because the routing path is brittle: a small change in the Classifier Agent can materially change how often the Embedded Sentence Agent is invoked. Once the candidate is stable in shadow mode, I would canary live traffic gradually.

I would migrate the two agents `independently`, not simultaneously. The Classifier Agent has the larger blast radius because it determines routing volume. Changing both at once would make it hard to isolate whether regressions came from first-pass classification or embedded recovery.

## Minimum pre-cutover test suite

- batch classification returns one result per input sentence
- missing classifier items are recovered via single-item fallback
- rate-limit retries back off correctly
- `Incomplete` sentences trigger the Embedded Sentence Agent and only those do
- embedded-agent no-match case stays `Incomplete`
- embedded-agent positive case returns the embedded clause type as final output
- multiple embedded clauses choose the highest-complexity label
- malformed spelling is preserved verbatim through both prompts and outputs
