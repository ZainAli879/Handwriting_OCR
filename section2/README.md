# Section 2 README

## Framework choice

This section uses a hand-rolled orchestrator over the OpenAI API instead of a larger agent framework. The routing logic is simple, fixed, and safety-critical, so explicit Python control flow is easier to test than a graph abstraction. The OpenAI backend is a thin adapter; the orchestrator owns batching, retries, and missing-item recovery.

## How routing is enforced

The `SentenceClassificationPipeline` always calls the classifier agent first for every sentence batch. It only calls the embedded-sentence agent when the classifier result is exactly `Incomplete`. That decision is made in code inside `_finalize_result()`, so the model never decides whether to route itself.

## How a third specialist agent would fit

Add a new backend method plus a new routing branch in the orchestrator after the current embedded-agent step. The same pattern would apply: a narrow trigger condition enforced in code, a dedicated prompt and JSON contract, and tests covering both the trigger and the no-trigger path.
