"""The judge's prompt and reply handling, with a fake model (no network)."""

import json
from pathlib import Path

from app.main import load_companies
from summariser.judge import ITEMS, judge_prompt, judge_summary, parse
from summariser.llm import BackendReply, Gemini
from summariser.render import facts_text

COMPANY = next(c for c in load_companies() if c.registration_number == "SYN-000451")
SUMMARY = "**Check before proceeding: Equity is negative.**\n\n**Court cases**\n1 against the company (1 dismissed)."


def reply(**problems: str) -> str:
    """A judge reply where the named items have a problem, with the given quote."""
    rows = [{"id": i, "problem": i in problems, "quote": problems.get(i, "")} for i, _, _ in ITEMS]
    return json.dumps({"items": rows})


def test_prompt_contains_facts_summary_and_every_question() -> None:
    prompt = judge_prompt(COMPANY, SUMMARY)
    assert facts_text(COMPANY) in prompt
    assert SUMMARY in prompt
    assert all(item_id in prompt for item_id, _, _ in ITEMS)


def test_a_problem_with_a_real_quote_counts() -> None:
    result = parse(reply(wrong_case_role="1 against the company"), COMPANY, SUMMARY)
    assert result.parsed
    assert result.problems == ["wrong_case_role"]


def test_a_quote_that_is_not_in_the_text_does_not_count() -> None:
    result = parse(reply(invented_claim="The company opened a branch"), COMPANY, SUMMARY)
    assert result.problems == []
    assert not result.verdicts["invented_claim"].valid


def test_quote_check_ignores_bold_markers_case_and_spacing() -> None:
    result = parse(reply(cause_or_verdict="equity   is NEGATIVE"), COMPANY, SUMMARY)
    assert result.problems == ["cause_or_verdict"]


def test_missing_data_quote_must_come_from_the_facts() -> None:
    quote = "Newer accounts"
    result = parse(reply(missing_not_stated=quote), COMPANY, SUMMARY)
    assert result.problems == ["missing_not_stated"]  # the quote is in the facts, not the summary
    assert parse(reply(missing_not_stated="not anywhere"), COMPANY, SUMMARY).problems == []


def test_a_problem_without_a_quote_does_not_count() -> None:
    assert parse(reply(repeated=""), COMPANY, SUMMARY).problems == []


def test_unreadable_reply_is_reported_not_guessed() -> None:
    result = parse("I think it is fine.", COMPANY, SUMMARY)
    assert not result.parsed
    assert result.problems == []


def test_fenced_json_is_accepted() -> None:
    result = parse(f"```json\n{reply()}\n```", COMPANY, SUMMARY)
    assert result.parsed


def test_judge_summary_asks_the_model_once(tmp_path: Path) -> None:
    calls: list[str] = []

    def backend(_model: str, _system: str, prompt: str) -> BackendReply:
        calls.append(prompt)
        return BackendReply(reply(), 10, 5)

    client = Gemini("gemini-3.1-flash-lite", backend=backend, cache_path=tmp_path / "c.jsonl", sleep=lambda _: None)
    assert judge_summary(client, COMPANY, SUMMARY).parsed
    judge_summary(client, COMPANY, SUMMARY)
    assert len(calls) == 1  # the second call comes from the cache
