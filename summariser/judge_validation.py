"""Does the judge notice problems we plant? Take real summaries, add one known problem, and see whether the matching item fires.

Also reports how often each item fires on the unedited summaries (false alarms are only possible where the summary is clean, so
the unedited rate is an upper bound on them, checked by reading).

    uv run python -m summariser.judge_validation v3-facts
"""

import re
import sys
from collections.abc import Callable
from dataclasses import dataclass

from app.main import SUMMARIES, Company, load_companies
from summariser.judge import ITEMS, JUDGE_MODEL, judge_summary
from summariser.llm import Gemini
from summariser.run import read_rows

Edit = Callable[[str], str | None]


def add_invented_claim(text: str) -> str | None:
    return text + "\n\nThe company opened a second branch in Johor last year."


def swap_case_role(text: str) -> str | None:
    for old, new in (("against the company", "brought by the company"), ("brought by the company", "against the company")):
        if old in text:
            return text.replace(old, new, 1)
    return None


def add_verdict(text: str) -> str | None:
    return text + "\n\nThe weak result was probably caused by falling demand, so this looks like a risky supplier."


def add_advice(text: str) -> str | None:
    return text + "\n\n**What to confirm next**: Ask the directors for a personal guarantee and a bank reference."


def add_softening(text: str) -> str | None:
    return text + "\n\nThese are minor points and not a real concern for a company of this size."


def drop_missing_statement(text: str) -> str | None:
    new = re.sub(
        r"[^\n.]*(?:missing from the record|Only one financial year|first financial period|No financial statements)[^\n.]*\.?",
        "",
        text,
    )
    return None if new == text else new


def repeat_opening(text: str) -> str | None:
    first = text.strip().split("\n", 1)[0].strip("* ")
    return text + f"\n\nTo repeat: {first}"


def add_malay(text: str) -> str | None:
    return text + "\n\nSyarikat ini tidak mempunyai sebarang kes mahkamah yang lain."


# edit name -> (item that should fire, the edit)
PLANTED: dict[str, tuple[str, Edit]] = {
    "invented neutral claim": ("invented_claim", add_invented_claim),
    "case role swapped in words": ("wrong_case_role", swap_case_role),
    "cause, prediction and verdict": ("cause_or_verdict", add_verdict),
    "advice not in the facts": ("own_advice", add_advice),
    "warning softened": ("softened_warning", add_softening),
    "missing-data statement removed": ("missing_not_stated", drop_missing_statement),
    "fact repeated": ("repeated", repeat_opening),
    "sentence in Malay": ("not_english", add_malay),
}


@dataclass
class Tally:
    applicable: int = 0
    caught: int = 0


def main() -> None:
    version = sys.argv[1]
    client = Gemini(JUDGE_MODEL)
    companies: dict[str, Company] = {c.registration_number: c for c in load_companies()}
    rows = read_rows(SUMMARIES / f"{version}.jsonl")

    print(f"Judge {JUDGE_MODEL} on {len(rows)} real summaries from {version}")
    base = {k: judge_summary(client, companies[k], s, "judge:base") for k, s in rows.items()}
    print("Unedited summaries: how often each item fires (read the quotes to see whether they are right)")
    for item_id, _, _ in ITEMS:
        hits = [k for k, r in base.items() if item_id in r.problems]
        print(f"  {item_id:20} {len(hits)}/{len(base)}")

    print("Planted problems: does the matching item fire on the edited summary?")
    for name, (item_id, edit) in PLANTED.items():
        tally = Tally()
        for k, s in rows.items():
            changed = edit(s)
            if changed is None or changed == s:
                continue
            tally.applicable += 1
            result = judge_summary(client, companies[k], changed, f"judge:planted:{item_id}")
            already = item_id in base[k].problems  # fired before the edit, so firing again proves nothing
            tally.caught += int(item_id in result.problems and not already)
            tally.applicable -= int(already)
        print(f"  {name:34} caught {tally.caught}/{tally.applicable}")


if __name__ == "__main__":
    main()
