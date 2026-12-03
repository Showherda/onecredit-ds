"""Calls the Gemini free tier with a response cache, pacing and careful retries.

Every response is saved to `responses/cache.jsonl`, so summaries can be scored again without calling the model again.
The key is read from `.env` (never printed or logged).
"""

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path

from google import genai
from google.genai import errors, types

ROOT = Path(__file__).resolve().parent.parent
CACHE_PATH = ROOT / "responses" / "cache.jsonl"
DEFAULT_MODEL = "gemini-3.5-flash-lite"

# Free-tier limits copied from the AI Studio console on 2 December 2026: requests per minute, tokens per minute.
LIMITS: dict[str, tuple[int, int]] = {
    "gemini-3.5-flash-lite": (15, 250_000),
    "gemma-4-31b-it": (30, 16_000),
    "gemini-3.1-flash-lite": (15, 250_000),
}
RETRY_WAITS = (15.0, 45.0, 90.0)  # seconds; "high demand" errors count against the daily allowance, so retry sparingly


class TransientError(RuntimeError):
    """The service was busy (HTTP 503) or rate limited per minute; worth retrying a few times."""


class QuotaExhaustedError(RuntimeError):
    """The daily allowance, or our own per-run request cap, is used up: stop cleanly."""


@dataclass(frozen=True)
class BackendReply:
    text: str
    input_tokens: int | None
    output_tokens: int | None


Backend = Callable[[str, str, str], BackendReply]  # (model, system, prompt) -> reply


@dataclass(frozen=True)
class Reply:
    text: str
    model: str
    cached: bool
    input_tokens: int | None
    output_tokens: int | None


def read_api_key(env_path: Path = ROOT / ".env") -> str:
    for line in env_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("GEMINI_API_KEY="):
            return line.split("=", 1)[1].strip().strip("\"'")
    raise KeyError("GEMINI_API_KEY is not set in .env")


def gemini_backend(api_key: str) -> Backend:
    client = genai.Client(api_key=api_key)

    def call(model: str, system: str, prompt: str) -> BackendReply:
        config = types.GenerateContentConfig(system_instruction=system) if system else None
        try:
            response = client.models.generate_content(model=model, contents=prompt, config=config)
        except errors.APIError as error:
            message = str(error).replace(api_key, "***")
            if error.code == 429 and "perday" in message.lower().replace(" ", "").replace("_", ""):
                raise QuotaExhaustedError(f"Daily quota used up for {model}") from None
            if error.code in (429, 500, 503):
                raise TransientError(f"{error.code} from {model}") from None
            raise RuntimeError(f"{type(error).__name__} {error.code}: {message[:300]}") from None
        if not response.text:
            raise TransientError(f"Empty response from {model}")
        usage = response.usage_metadata
        return BackendReply(
            text=response.text,
            input_tokens=usage.prompt_token_count if usage else None,
            output_tokens=usage.candidates_token_count if usage else None,
        )

    return call


def cache_key(model: str, system: str, prompt: str, repeat: int) -> str:
    payload = json.dumps({"model": model, "system": system, "prompt": prompt, "repeat": repeat}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Gemini:
    """One model, one cache. `repeat` lets you ask the same question again and keep both answers."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        backend: Backend | None = None,
        cache_path: Path = CACHE_PATH,
        max_requests: int = 300,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.model = model
        self.cache_path = cache_path
        self.max_requests = max_requests
        self.requests_made = 0
        self._backend = backend
        self._sleep = sleep
        self._clock = clock
        self._last_call: float | None = None
        self._cache: dict[str, Reply] = self._load()

    def _load(self) -> dict[str, Reply]:
        cache: dict[str, Reply] = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                row = json.loads(line)
                cache[row["key"]] = Reply(row["text"], row["model"], True, row.get("input_tokens"), row.get("output_tokens"))
        return cache

    def _pace(self, prompt_chars: int) -> None:
        """Wait so we stay under the requests-per-minute and tokens-per-minute limits (with a 10% margin)."""
        rpm, tpm = LIMITS.get(self.model, (5, 16_000))
        interval = max(60 / rpm, (prompt_chars / 3.5) * 60 / tpm) * 1.1
        if self._last_call is not None:
            wait = interval - (self._clock() - self._last_call)
            if wait > 0:
                self._sleep(wait)

    def generate(self, prompt: str, *, system: str = "", repeat: int = 0, tag: str = "") -> Reply:
        key = cache_key(self.model, system, prompt, repeat)
        if key in self._cache:
            return replace(self._cache[key], cached=True)
        if self.requests_made >= self.max_requests:
            raise QuotaExhaustedError(f"Stopped after {self.requests_made} requests (this run's cap)")
        if self._backend is None:
            self._backend = gemini_backend(read_api_key())
        reply: BackendReply | None = None
        for attempt in range(len(RETRY_WAITS) + 1):
            self._pace(len(system) + len(prompt))
            self.requests_made += 1
            self._last_call = self._clock()
            try:
                reply = self._backend(self.model, system, prompt)
                break
            except TransientError:
                if attempt == len(RETRY_WAITS) or self.requests_made >= self.max_requests:
                    raise
                self._sleep(RETRY_WAITS[attempt])
        assert reply is not None  # noqa: S101 - the loop either breaks with a reply or raises
        result = Reply(reply.text, self.model, False, reply.input_tokens, reply.output_tokens)
        self._cache[key] = result
        self._append(key, system, prompt, repeat, tag, reply)
        return result

    def _append(self, key: str, system: str, prompt: str, repeat: int, tag: str, reply: BackendReply) -> None:
        row = {
            "key": key,
            "model": self.model,
            "tag": tag,
            "repeat": repeat,
            "system": system,
            "prompt": prompt,
            "text": reply.text,
            "input_tokens": reply.input_tokens,
            "output_tokens": reply.output_tokens,
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
