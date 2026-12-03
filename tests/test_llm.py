"""Tests for the cache, pacing and retry logic, with a fake backend (no network, no key)."""

from pathlib import Path

import pytest

from summariser.llm import BackendReply, Gemini, QuotaExhaustedError, TransientError, cache_key


class FakeBackend:
    def __init__(self, *outcomes: BackendReply | Exception) -> None:
        self.outcomes = list(outcomes)
        self.calls = 0

    def __call__(self, _model: str, _system: str, prompt: str) -> BackendReply:
        self.calls += 1
        outcome = self.outcomes.pop(0) if self.outcomes else BackendReply(f"answer to {prompt}", 10, 5)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def make(tmp_path: Path, backend: FakeBackend, max_requests: int = 300) -> tuple[Gemini, list[float]]:
    sleeps: list[float] = []
    now = [0.0]

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    return Gemini(
        backend=backend, cache_path=tmp_path / "cache.jsonl", sleep=sleep, clock=lambda: now[0], max_requests=max_requests
    ), sleeps


def test_second_identical_call_comes_from_the_cache(tmp_path: Path) -> None:
    backend = FakeBackend()
    model, _ = make(tmp_path, backend)
    first = model.generate("hello", system="be brief")
    second = model.generate("hello", system="be brief")
    assert backend.calls == 1
    assert (first.cached, second.cached) == (False, True)
    assert first.text == second.text


def test_cache_survives_a_new_process(tmp_path: Path) -> None:
    make(tmp_path, FakeBackend())[0].generate("hello")
    backend = FakeBackend()
    reply = make(tmp_path, backend)[0].generate("hello")
    assert backend.calls == 0
    assert reply.cached


def test_repeat_number_and_prompt_change_the_key() -> None:
    keys = {cache_key("m", "s", "p", 0), cache_key("m", "s", "p", 1), cache_key("m", "s", "q", 0), cache_key("n", "s", "p", 0)}
    assert len(keys) == 4


def test_transient_errors_are_retried_then_succeed(tmp_path: Path) -> None:
    backend = FakeBackend(TransientError("503"), TransientError("503"))
    model, sleeps = make(tmp_path, backend)
    reply = model.generate("hello")
    assert backend.calls == 3
    assert reply.text == "answer to hello"
    assert 15.0 in sleeps
    assert 45.0 in sleeps


def test_persistent_transient_errors_are_not_cached(tmp_path: Path) -> None:
    backend = FakeBackend(*[TransientError("503")] * 4)
    model, _ = make(tmp_path, backend)
    with pytest.raises(TransientError):
        model.generate("hello")
    assert backend.calls == 4  # one try and three retries
    assert not (tmp_path / "cache.jsonl").exists()


def test_daily_quota_stops_without_retrying(tmp_path: Path) -> None:
    backend = FakeBackend(QuotaExhaustedError("daily"))
    model, _ = make(tmp_path, backend)
    with pytest.raises(QuotaExhaustedError):
        model.generate("hello")
    assert backend.calls == 1


def test_run_cap_stops_before_calling(tmp_path: Path) -> None:
    backend = FakeBackend()
    model, _ = make(tmp_path, backend, max_requests=2)
    model.generate("a")
    model.generate("b")
    with pytest.raises(QuotaExhaustedError):
        model.generate("c")
    assert backend.calls == 2
    assert model.generate("a").cached  # cached answers never count against the cap


def test_calls_are_paced_under_the_requests_per_minute_limit(tmp_path: Path) -> None:
    model, sleeps = make(tmp_path, FakeBackend())
    model.generate("a")
    model.generate("b")
    assert sleeps  # 15 requests a minute means at least 4 seconds between calls
    assert sleeps[0] >= 4.0
