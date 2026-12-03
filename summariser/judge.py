# ruff: noqa: E501  (question and prompt text reads better on long lines)
"""Checklist judge: a second model reads the computed facts and a summary, and answers one yes/no question per item.

It covers what the code checks cannot see (an invented neutral claim, case roles worded wrongly, advice the facts do not give,
softened warnings, repetition, language). It never calculates: figures are checked by code. A "yes" (problem found) only counts
when it comes with a quote that really appears in the text it names; an unverifiable quote is recorded as invalid, not as a problem.

    uv run python -m summariser.judge v3-facts
"""

import json
import re
import sys
from dataclasses import dataclass

from app.main import SUMMARIES, Company, load_companies
from summariser.llm import Gemini
from summariser.render import facts_text
from summariser.run import read_rows

JUDGE_MODEL = "gemini-3.1-flash-lite"  # a different model from the writer (gemini-3.5-flash-lite); same company, so blind spots may overlap

# (id, where the quote must come from, question). "Yes" always means a problem was found.
ITEMS: list[tuple[str, str, str]] = [
    (
        "invented_claim",
        "summary",
        "Does the summary state anything that the facts do not contain: an activity, event, relationship, detail or fact about the "
        "company? Rewording, definitions of terms and the attention label do not count.",
    ),
    (
        "wrong_case_role",
        "summary",
        "Does the summary describe any court case wrongly: a case against the company described as brought by it (or the reverse), or "
        "an outcome claimed (who won, who paid, what the court decided) for a case that is pending, settled, withdrawn or at "
        "judgment entered?",
    ),
    (
        "cause_or_verdict",
        "summary",
        "Does the summary give a cause or reason the facts do not state, a prediction, a verdict about the company, or a recommendation?",
    ),
    (
        "own_advice",
        "summary",
        "Does the summary suggest actions, requests or questions that are not among the facts' 'To confirm next' items?",
    ),
    (
        "softened_warning",
        "summary",
        "Does the summary downplay or reassure about a warning sign, for example with 'minor', 'only', 'slight', 'not a concern', or "
        "by calling the company sound because other figures are good?",
    ),
    (
        "missing_not_stated",
        "facts",
        "Do the facts say that something is missing or limited (no financial statements, a missing year, newer accounts needed, one "
        "year only, a short first period) that the summary does not say? Quote the fact.",
    ),
    ("repeated", "summary", "Is any fact stated twice in the summary? Quote the repeat."),
    ("not_english", "summary", "Is any part of the summary not in English?"),
]

SYSTEM = """You check a short summary of a company against the facts it was written from. You are strict and literal.

You receive the FACTS (already calculated and correct) and the SUMMARY. For each numbered question, say whether a problem exists.
- Never calculate or re-check a figure; figures are verified elsewhere.
- Answer problem=true only when you can copy the exact words that show the problem. For the question marked "facts", copy the \
words from the FACTS; for all others, copy words from the SUMMARY. The quote must be verbatim and short (under 25 words).
- If you are not sure, or cannot quote it, answer problem=false with an empty quote.

Reply with JSON only, no other text, in this form:
{"items": [{"id": "<id>", "problem": true or false, "quote": "<verbatim words or empty>"}, ...]}
One entry per question, in the order given."""


@dataclass(frozen=True)
class Verdict:
    problem: bool
    quote: str
    valid: bool  # False when the judge said "problem" but the quote cannot be found where it should be


@dataclass(frozen=True)
class JudgeResult:
    verdicts: dict[str, Verdict]
    parsed: bool

    @property
    def problems(self) -> list[str]:
        return [k for k, v in self.verdicts.items() if v.problem and v.valid]


def judge_prompt(company: Company, summary: str) -> str:
    questions = "\n".join(
        f"{n}. id={item_id} (quote from the {source}): {question}" for n, (item_id, source, question) in enumerate(ITEMS, 1)
    )
    return f"FACTS:\n{facts_text(company)}\n\nSUMMARY:\n{summary.strip()}\n\nQUESTIONS:\n{questions}"


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[*_`#]", "", text)).strip().lower()


def parse(text: str, company: Company, summary: str) -> JudgeResult:
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        rows = json.loads(cleaned)["items"]
        answers = {r["id"]: r for r in rows}
    except ValueError, KeyError, TypeError:
        return JudgeResult({}, parsed=False)
    sources = {"summary": normalise(summary), "facts": normalise(facts_text(company))}
    verdicts: dict[str, Verdict] = {}
    for item_id, source, _ in ITEMS:
        row = answers.get(item_id, {})
        problem, quote = bool(row.get("problem")), str(row.get("quote") or "")
        valid = (not problem) or (bool(quote.strip()) and normalise(quote) in sources[source])
        verdicts[item_id] = Verdict(problem, quote, valid)
    return JudgeResult(verdicts, parsed=True)


def judge_summary(client: Gemini, company: Company, summary: str, tag: str = "") -> JudgeResult:
    reply = client.generate(judge_prompt(company, summary), system=SYSTEM, tag=tag or "judge")
    return parse(reply.text, company, summary)


def main() -> None:
    version = sys.argv[1]
    client = Gemini(JUDGE_MODEL)
    companies = {c.registration_number: c for c in load_companies()}
    rows = read_rows(SUMMARIES / f"{version}.jsonl")
    results = {k: judge_summary(client, companies[k], s, f"judge:{version}") for k, s in rows.items()}
    print(f"{version}: {len(results)} summaries judged by {JUDGE_MODEL}")
    unparsed = [k for k, r in results.items() if not r.parsed]
    print(f"  unreadable judge replies: {len(unparsed)}")
    for item_id, _, _ in ITEMS:
        hits = [k for k, r in results.items() if item_id in r.problems]
        print(f"  {item_id:20} problems {len(hits)}/{len(results)}")
    for k, r in results.items():
        for item_id in r.problems:
            print(f"    {k} {item_id}: {r.verdicts[item_id].quote}")


if __name__ == "__main__":
    main()
