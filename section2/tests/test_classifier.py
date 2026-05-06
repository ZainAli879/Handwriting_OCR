from __future__ import annotations

from dataclasses import dataclass

from section2.classifier import (
    ClassifierAgentResult,
    ClassificationResult,
    EmbeddedAgentResult,
    SentenceClassificationPipeline,
)


@dataclass
class FakeRateLimitError(Exception):
    status_code: int = 429


class FakeBackend:
    def __init__(
        self,
        *,
        batch_results: dict[tuple[str, ...], list[ClassifierAgentResult]] | None = None,
        embedded_results: dict[str, EmbeddedAgentResult] | None = None,
        failures_before_success: int = 0,
    ) -> None:
        self.batch_results = batch_results or {}
        self.embedded_results = embedded_results or {}
        self.failures_before_success = failures_before_success
        self.batch_calls: list[tuple[str, ...]] = []
        self.embedded_calls: list[str] = []

    def classify_batch(self, sentences, system_prompt):
        self.batch_calls.append(tuple(sentences))
        if self.failures_before_success > 0:
            self.failures_before_success -= 1
            raise FakeRateLimitError()
        return self.batch_results.get(tuple(sentences), [])

    def classify_embedded(self, sentence, system_prompt):
        self.embedded_calls.append(sentence)
        return self.embedded_results[sentence]


def test_normal_batch_without_incomplete() -> None:
    backend = FakeBackend(
        batch_results={
            ("I ran home.", "She stayed late."): [
                ClassifierAgentResult("I ran home.", "Simple"),
                ClassifierAgentResult("She stayed late.", "Simple"),
            ]
        }
    )
    pipeline = SentenceClassificationPipeline(backend=backend, batch_size=10)

    results = pipeline.classify_sentences(["I ran home.", "She stayed late."])

    assert results == [
        ClassificationResult(
            sentence="I ran home.",
            label="Simple",
            reason="",
            agent_path=["classifier_agent"],
        ),
        ClassificationResult(
            sentence="She stayed late.",
            label="Simple",
            reason="",
            agent_path=["classifier_agent"],
        ),
    ]
    assert backend.embedded_calls == []


def test_batch_with_several_incomplete_sentences_triggers_embedded_agent() -> None:
    backend = FakeBackend(
        batch_results={
            ("becaus i go home and", "after the rain but not"): [
                ClassifierAgentResult("becaus i go home and", "Incomplete"),
                ClassifierAgentResult("after the rain but not", "Incomplete"),
            ]
        },
        embedded_results={
            "becaus i go home and": EmbeddedAgentResult(
                original_sentence="becaus i go home and",
                found_embedded_sentence=True,
                embedded_sentence="i go home",
                label="Simple",
            ),
            "after the rain but not": EmbeddedAgentResult(
                original_sentence="after the rain but not",
                found_embedded_sentence=False,
                embedded_sentence=None,
                label="Incomplete",
            ),
        },
    )
    pipeline = SentenceClassificationPipeline(backend=backend)

    results = pipeline.classify_sentences(["becaus i go home and", "after the rain but not"])

    assert results[0].label == "Simple"
    assert results[0].embedded_sentence == "i go home"
    assert results[0].agent_path == ["classifier_agent", "embedded_sentence_agent"]
    assert results[1].label == "Incomplete"
    assert backend.embedded_calls == ["becaus i go home and", "after the rain but not"]


def test_embedded_agent_finds_no_embedded_sentence() -> None:
    backend = FakeBackend(
        batch_results={
            ("after the rain but not",): [
                ClassifierAgentResult("after the rain but not", "Incomplete"),
            ]
        },
        embedded_results={
            "after the rain but not": EmbeddedAgentResult(
                original_sentence="after the rain but not",
                found_embedded_sentence=False,
                embedded_sentence=None,
                label="Incomplete",
            )
        },
    )
    pipeline = SentenceClassificationPipeline(backend=backend)

    results = pipeline.classify_sentences(["after the rain but not"])

    assert results == [
        ClassificationResult(
            sentence="after the rain but not",
            label="Incomplete",
            reason="",
            original_flag="Incomplete",
            embedded_sentence=None,
            agent_path=["classifier_agent", "embedded_sentence_agent"],
        )
    ]


def test_embedded_agent_returns_highest_complexity_sentence() -> None:
    backend = FakeBackend(
        batch_results={
            ("when i got there and my brother left because it rained",): [
                ClassifierAgentResult(
                    "when i got there and my brother left because it rained",
                    "Incomplete",
                ),
            ]
        },
        embedded_results={
            "when i got there and my brother left because it rained": EmbeddedAgentResult(
                original_sentence="when i got there and my brother left because it rained",
                found_embedded_sentence=True,
                embedded_sentence="i got there and my brother left because it rained",
                label="Compound-Complex",
            )
        },
    )
    pipeline = SentenceClassificationPipeline(backend=backend)

    results = pipeline.classify_sentences(
        ["when i got there and my brother left because it rained"]
    )

    assert results[0].label == "Compound-Complex"
    assert results[0].embedded_sentence == "i got there and my brother left because it rained"


def test_rate_limit_retry_uses_exponential_backoff() -> None:
    sleep_calls: list[float] = []
    backend = FakeBackend(
        batch_results={
            ("I ran home.",): [ClassifierAgentResult("I ran home.", "Simple")]
        },
        failures_before_success=2,
    )
    pipeline = SentenceClassificationPipeline(
        backend=backend,
        max_retries=3,
        base_delay_seconds=0.5,
        sleep_func=sleep_calls.append,
    )

    results = pipeline.classify_sentences(["I ran home."])

    assert results[0].label == "Simple"
    assert sleep_calls == [0.5, 1.0]


def test_missing_items_in_classifier_response_are_rerouted_individually() -> None:
    backend = FakeBackend(
        batch_results={
            ("a", "b"): [ClassifierAgentResult("a", "Simple")],
            ("b",): [ClassifierAgentResult("b", "Compound")],
        }
    )
    pipeline = SentenceClassificationPipeline(backend=backend, batch_size=10)

    results = pipeline.classify_sentences(["a", "b"])

    assert [result.label for result in results] == ["Simple", "Compound"]
    assert backend.batch_calls == [("a", "b"), ("b",)]
