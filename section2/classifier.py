from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol, Sequence


SECTION_DIR = Path(__file__).resolve().parent
INCOMPLETE_LABEL = "Incomplete"
LABELS = {"Simple", "Compound", "Complex", "Compound-Complex", INCOMPLETE_LABEL}
COMPLETE_LABELS = LABELS - {INCOMPLETE_LABEL}


def _load_prompt(filename: str) -> str:
    return (SECTION_DIR / filename).read_text(encoding="utf-8").strip()


@dataclass(frozen=True)
class ClassifierAgentResult:
    sentence: str
    label: str
    reason: str = ""


@dataclass(frozen=True)
class EmbeddedAgentResult:
    original_sentence: str
    found_embedded_sentence: bool
    embedded_sentence: str | None
    label: str
    reason: str = ""


@dataclass(frozen=True)
class ClassificationResult:
    sentence: str
    label: str
    agent_path: list[str]
    reason: str = ""
    embedded_sentence: str | None = None
    original_flag: str | None = None


class AgentBackend(Protocol):
    def classify_batch(
        self,
        sentences: Sequence[str],
        system_prompt: str,
    ) -> list[ClassifierAgentResult]:
        ...

    def classify_embedded(
        self,
        sentence: str,
        system_prompt: str,
    ) -> EmbeddedAgentResult:
        ...


class OpenAIBackend:
    """
    Thin OpenAI-backed adapter. The pipeline owns routing and retry logic; this
    backend only turns prompts plus sentences into parsed JSON responses.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

    def classify_batch(
        self,
        sentences: Sequence[str],
        system_prompt: str,
    ) -> list[ClassifierAgentResult]:
        payload = {"sentences": list(sentences)}
        data = self._request_json(system_prompt, payload)
        results = data.get("results", [])
        parsed: list[ClassifierAgentResult] = []
        for item in results:
            sentence = str(item.get("sentence", ""))
            label = str(item.get("label", ""))
            reason = str(item.get("reason", ""))
            parsed.append(ClassifierAgentResult(sentence=sentence, label=label, reason=reason))
        return parsed

    def classify_embedded(
        self,
        sentence: str,
        system_prompt: str,
    ) -> EmbeddedAgentResult:
        payload = {"sentence": sentence}
        data = self._request_json(system_prompt, payload)
        return EmbeddedAgentResult(
            original_sentence=str(data.get("original_sentence", sentence)),
            found_embedded_sentence=bool(data.get("found_embedded_sentence", False)),
            embedded_sentence=data.get("embedded_sentence"),
            label=str(data.get("label", INCOMPLETE_LABEL)),
            reason=str(data.get("reason", "")),
        )

    def _request_json(self, system_prompt: str, payload: dict) -> dict:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY is required to run the classification pipeline.")

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "The openai package is not installed. Add it to requirements.txt to run section2."
            ) from exc

        client = OpenAI(api_key=self.api_key)
        completion = client.chat.completions.create(
            model=self.model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=True)},
            ],
        )
        content = completion.choices[0].message.content or "{}"
        return json.loads(content)


def _chunked(items: Sequence[str], batch_size: int) -> list[list[str]]:
    return [list(items[index : index + batch_size]) for index in range(0, len(items), batch_size)]


def _is_rate_limit_error(error: Exception) -> bool:
    status_code = getattr(error, "status_code", None)
    if status_code == 429:
        return True
    response = getattr(error, "response", None)
    if getattr(response, "status_code", None) == 429:
        return True
    return error.__class__.__name__ == "RateLimitError"


class SentenceClassificationPipeline:
    def __init__(
        self,
        backend: AgentBackend | None = None,
        *,
        batch_size: int = 10,
        max_retries: int = 3,
        base_delay_seconds: float = 1.0,
        sleep_func: Callable[[float], None] = time.sleep,
        classifier_prompt: str | None = None,
        embedded_prompt: str | None = None,
    ) -> None:
        self.backend = backend or OpenAIBackend()
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.base_delay_seconds = base_delay_seconds
        self.sleep_func = sleep_func
        self.classifier_prompt = classifier_prompt or _load_prompt("classifier_prompt.md")
        self.embedded_prompt = embedded_prompt or _load_prompt("embedded_sentence_prompt.md")

    def classify_sentences(self, sentences: Sequence[str]) -> list[ClassificationResult]:
        results: list[ClassificationResult] = []
        for batch in _chunked([str(sentence) for sentence in sentences], self.batch_size):
            batch_results = self._call_with_retry(
                self.backend.classify_batch,
                batch,
                self.classifier_prompt,
            )
            ordered_results = self._recover_missing_results(batch, batch_results)
            for item in ordered_results:
                results.append(self._finalize_result(item))
        return results

    def _recover_missing_results(
        self,
        original_batch: Sequence[str],
        batch_results: Sequence[ClassifierAgentResult],
    ) -> list[ClassifierAgentResult]:
        seen: dict[str, ClassifierAgentResult] = {}
        for item in batch_results:
            if item.sentence in original_batch and item.sentence not in seen:
                seen[item.sentence] = item

        recovered: list[ClassifierAgentResult] = []
        for sentence in original_batch:
            item = seen.get(sentence)
            if item is None:
                rerun_results = self._call_with_retry(
                    self.backend.classify_batch,
                    [sentence],
                    self.classifier_prompt,
                )
                item = next((result for result in rerun_results if result.sentence == sentence), None)
                if item is None:
                    raise ValueError(f"Classifier agent did not return a result for: {sentence!r}")
            recovered.append(self._validate_classifier_label(item))
        return recovered

    def _finalize_result(self, item: ClassifierAgentResult) -> ClassificationResult:
        if item.label != INCOMPLETE_LABEL:
            return ClassificationResult(
                sentence=item.sentence,
                label=item.label,
                reason=item.reason,
                agent_path=["classifier_agent"],
            )

        embedded = self._call_with_retry(
            self.backend.classify_embedded,
            item.sentence,
            self.embedded_prompt,
        )
        embedded = self._validate_embedded_label(embedded, item.sentence)
        if (
            embedded.found_embedded_sentence
            and embedded.embedded_sentence
            and embedded.label in COMPLETE_LABELS
        ):
            return ClassificationResult(
                sentence=item.sentence,
                label=embedded.label,
                reason=embedded.reason,
                embedded_sentence=embedded.embedded_sentence,
                original_flag=INCOMPLETE_LABEL,
                agent_path=["classifier_agent", "embedded_sentence_agent"],
            )

        return ClassificationResult(
            sentence=item.sentence,
            label=INCOMPLETE_LABEL,
            reason=embedded.reason or item.reason,
            original_flag=INCOMPLETE_LABEL,
            agent_path=["classifier_agent", "embedded_sentence_agent"],
        )

    def _call_with_retry(self, func: Callable, *args):
        attempt = 0
        while True:
            try:
                return func(*args)
            except Exception as exc:
                attempt += 1
                if not _is_rate_limit_error(exc) or attempt > self.max_retries:
                    raise
                delay = self.base_delay_seconds * (2 ** (attempt - 1))
                self.sleep_func(delay)

    @staticmethod
    def _validate_classifier_label(item: ClassifierAgentResult) -> ClassifierAgentResult:
        if item.label not in LABELS:
            raise ValueError(f"Unsupported classifier label: {item.label!r}")
        return item

    @staticmethod
    def _validate_embedded_label(item: EmbeddedAgentResult, original_sentence: str) -> EmbeddedAgentResult:
        if item.label not in LABELS:
            raise ValueError(f"Unsupported embedded-agent label: {item.label!r}")
        if not item.original_sentence:
            item = EmbeddedAgentResult(
                original_sentence=original_sentence,
                found_embedded_sentence=item.found_embedded_sentence,
                embedded_sentence=item.embedded_sentence,
                label=item.label,
                reason=item.reason,
            )
        return item


def build_pipeline_from_env() -> SentenceClassificationPipeline:
    return SentenceClassificationPipeline()
