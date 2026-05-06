# Section 2.3 Error Analysis

## 1. Where is the classifier making the most mistakes?

The largest error block is between gold `Simple` and predicted `Compound / Complex` (`12` cases), followed closely by gold `Compound / Complex` and predicted `Simple` (`18` cases). The confusion is concentrated around clause-boundary detection: non-standard punctuation, dropped subjects, misspelled conjunctions, and run-on coordination can make one long clause look like multiple clauses, or hide a second clause that is really present.

## 2. Reducing `Incomplete -> Simple` errors

I would tighten the Classifier Agent prompt with an explicit rule: if a sentence ends in a dangling coordinator or subordinator, treat it as `Incomplete` unless a complete clause remains after removing the dangling material. The trade-off is lower recall for genuinely recoverable clauses, which means more sentences get routed to the Embedded Sentence Agent and latency increases.

## 3. Extra confusion-matrix column

Add an `Embedded Recovery` column that records whether the final label came from the Embedded Sentence Agent rather than the first-pass classifier. This makes it possible to separate base classifier accuracy from rescue-path accuracy.

## 4. Production-ready threshold for `Incomplete`

I would want `Incomplete` precision of at least `0.90` and recall of at least `0.85`. Precision matters because overusing `Incomplete` pushes too much traffic into the specialist path and hides real structure. Recall matters because missing truly incomplete fragments corrupts the routing logic and downstream analysis.
