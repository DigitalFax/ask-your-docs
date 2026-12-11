"""Tests for retries, fallback models and logging. A fake client; no internet."""

from types import SimpleNamespace

import pytest
from google.genai import errors

import gemini
from rag import Passage

SECRET = "SECRET-KEY-MUST-NOT-BE-LOGGED"
PASSAGES = [Passage("Doc", "Section", "Some text.")]


def api_error(code: int) -> errors.APIError:
    return errors.APIError(code, {"error": {"status": "TEST", "message": SECRET}})


class FakeClient:
    """Fails with the listed error codes for a model, then succeeds."""

    def __init__(self, failures: dict[str, list[int]]):
        self.failures = failures
        self.calls = []  # (model, task_type) in the order they were made
        self.models = self

    def _maybe_fail(self, model):
        if self.failures.get(model):
            raise api_error(self.failures[model].pop(0))

    def generate_content(self, *, model, contents, config):
        self.calls.append((model, None))
        self._maybe_fail(model)
        return SimpleNamespace(text=f"answer from {model}")

    def embed_content(self, *, model, contents, config):
        self.calls.append((model, config.task_type))
        self._maybe_fail(model)
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0])] * len(contents))


@pytest.fixture
def waits(monkeypatch):
    """Record the waits instead of really sleeping."""
    seconds = []
    monkeypatch.setattr(gemini.time, "sleep", seconds.append)
    return seconds


@pytest.mark.parametrize("code", [429, 503])
def test_busy_errors_are_retried(waits, code):
    client = FakeClient({gemini.ANSWER_MODEL: [code, code]})
    assert gemini.answer(client, "q", PASSAGES) == f"answer from {gemini.ANSWER_MODEL}"
    assert len(client.calls) == 3
    assert waits == [1, 3]


def test_answer_falls_back_after_three_503s(waits):
    client = FakeClient({gemini.ANSWER_MODEL: [503] * 3})
    assert gemini.answer(client, "q", PASSAGES) == f"answer from {gemini.FALLBACK_ANSWER_MODEL}"
    assert [m for m, _ in client.calls] == [gemini.ANSWER_MODEL] * 3 + [gemini.FALLBACK_ANSWER_MODEL]


def test_no_fallback_for_429(waits):
    client = FakeClient({gemini.ANSWER_MODEL: [429] * 3})
    with pytest.raises(errors.APIError):
        gemini.answer(client, "q", PASSAGES)
    assert [m for m, _ in client.calls] == [gemini.ANSWER_MODEL] * 3


def test_other_errors_are_not_retried(waits):
    client = FakeClient({gemini.ANSWER_MODEL: [400]})
    with pytest.raises(errors.APIError):
        gemini.answer(client, "q", PASSAGES)
    assert len(client.calls) == 1
    assert waits == []


def test_embedding_calls_are_retried(waits):
    client = FakeClient({gemini.EMBEDDING_MODEL: [503]})
    assert gemini.embed_question(client, "q", gemini.EMBEDDING_MODEL) == [1.0]
    assert waits == [1]


def test_embedding_fallback_uses_one_model_for_documents_and_question(waits):
    client = FakeClient({gemini.EMBEDDING_MODEL: [503] * 3})

    def search(model):
        gemini.embed_passages(client, PASSAGES, model)
        gemini.embed_question(client, "q", model)
        return model

    used = gemini.with_fallback(gemini.EMBEDDING_MODEL, gemini.FALLBACK_EMBEDDING_MODEL, search)
    assert used == gemini.FALLBACK_EMBEDDING_MODEL
    assert client.calls[3:] == [
        (gemini.FALLBACK_EMBEDDING_MODEL, "RETRIEVAL_DOCUMENT"),
        (gemini.FALLBACK_EMBEDDING_MODEL, "RETRIEVAL_QUERY"),
    ]


def test_log_names_the_call_and_model_but_no_error_text(waits, capsys):
    client = FakeClient({gemini.EMBEDDING_MODEL: [400]})
    with pytest.raises(errors.APIError):
        gemini.embed_question(client, "q", gemini.EMBEDDING_MODEL)
    log = capsys.readouterr().out
    assert f"embedding call, model {gemini.EMBEDDING_MODEL}: 400" in log
    assert SECRET not in log
