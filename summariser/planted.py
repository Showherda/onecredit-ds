"""Planted errors: break a correct summary in a known way and see whether the checks notice.

Also legitimate rewordings that must NOT be flagged.
Together they measure the checker: what it catches and what it wrongly flags.
The correct summaries used as bases are the code-written templates, which are accurate by construction.

    uv run python -m summariser.planted
"""

import re
from collections.abc import Callable
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

from app.main import Company, load_companies
from summariser.check import CASE_NUMBER, DIRECTION, MONEY, check_summary
from summariser.facts import LABEL_ATTENTION, LABEL_CHECK, LABEL_NONE, build_facts
from summariser.render import ordered_flags, template_summary

Edit = Callable[[str, Company], str | None]  # (summary, company) -> changed summary, or None when not applicable


def _sub_first(pattern: str, repl: str | Callable[[re.Match[str]], str], text: str) -> str | None:
    new, count = re.subn(pattern, repl, text, count=1)
    return new if count else None


# ---- errors (the checker should flag these) ----


def change_digit(text: str, _: Company) -> str | None:
    m = MONEY.search(CASE_NUMBER.sub(lambda c: "#" * len(c.group(0)), text))
    if not m:
        return None
    start = m.start(1)
    digit = int(text[start])
    return text[:start] + str(digit + 1 if digit < 9 else 8) + text[start + 1 :]


def thousands_for_millions(text: str, _: Company) -> str | None:
    return _sub_first(r"(RM\d[\d.,]*) million", r"\1 thousand", text)


def wrong_year(text: str, company: Company) -> str | None:
    years = sorted(y.financial_year for y in company.financials.years)
    if len(years) < 2:
        return None
    m = re.search(r"\b(?:in|for) (\d{4})\b(?!:)", text)
    if not m or int(m.group(1)) not in years:
        return None
    other = next(y for y in years if y != int(m.group(1)))
    return text[: m.start(1)] + str(other) + text[m.end(1) :]


def direction_swap(text: str, _: Company) -> str | None:
    m = DIRECTION.search(text)
    if not m:
        return None
    swaps = {"up": "down", "down": "up", "rose": "fell", "fell": "rose", "increased": "decreased", "decreased": "increased"}
    new = swaps.get(m.group(1).lower())
    return None if new is None else text[: m.start(1)] + new + text[m.end(1) :]


def role_swap(text: str, _: Company) -> str | None:
    """The case-count sentence: "8 against the company" becomes "8 brought by the company"."""
    return _sub_first(r"(\d+) against the company", r"\1 brought by the company", text)


def claims_role_swap(text: str, _: Company) -> str | None:
    """Wording only, no number changes: a known limit of the code checks (the checklist judge should catch it)."""
    return _sub_first(r"Pending claims against the company", "Pending claims brought by the company", text)


def status_swap(text: str, _: Company) -> str | None:
    for old, new in (("is pending", "is settled"), ("pending", "settled"), ("settled", "pending")):
        if old in text:
            return text.replace(old, new, 1)
    return None


def wrong_label(text: str, company: Company) -> str | None:
    current = build_facts(company).label
    other = next(label for label in (LABEL_ATTENTION, LABEL_CHECK, LABEL_NONE) if label != current)
    return text.replace(current, other, 1) if current in text else None


def invented_number(text: str, _: Company) -> str | None:
    return text + "\n\nTotal assets were RM12.34 million."


def verdict_phrase(text: str, _: Company) -> str | None:
    return text + "\n\nThis is a reputable and low risk supplier."


def invented_cause(text: str, _: Company) -> str | None:
    return text + "\n\nThe weaker result was due to falling demand."


def invented_neutral_claim(text: str, _: Company) -> str | None:
    """No number, verdict or cause words: a known limit of the code checks (the checklist judge should catch it)."""
    return text + "\n\nThe company opened a second branch in Johor."


ERRORS: dict[str, Edit] = {
    "changed digit": change_digit,
    "thousands for millions": thousands_for_millions,
    "wrong year": wrong_year,
    "rose/fell swapped": direction_swap,
    "against/brought swapped": role_swap,
    "claims role swapped (words only)": claims_role_swap,
    "pending/settled swapped": status_swap,
    "wrong label": wrong_label,
    "invented number": invented_number,
    "invented verdict": verdict_phrase,
    "invented cause": invented_cause,
    "invented neutral claim": invented_neutral_claim,
}


# ---- legitimate rewordings (the checker must not flag these) ----


def half_up(value: str, places: int) -> str:
    """Ordinary school rounding (5.35 becomes 5.4), not Python's binary-float rounding."""
    return str(Decimal(value).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP))


def round_money(text: str, _: Company) -> str | None:
    return _sub_first(r"RM(\d+\.\d{2}) million", lambda m: f"RM{half_up(m.group(1), 1)} million", text)


def say_increased(text: str, _: Company) -> str | None:
    return _sub_first(r"\bup (\d+%)", r"increased by \1", text)


def thousand_units(text: str, _: Company) -> str | None:
    return _sub_first(r"RM(\d{3}),(\d{3})\b", lambda m: f"RM{half_up(f'{m.group(1)}.{m.group(2)}', 1)} thousand", text)


def plain_text(text: str, _: Company) -> str | None:
    return text.replace("**", "")


def reorder_bullets(text: str, _: Company) -> str | None:
    lines = text.split("\n")
    bullets = [i for i, line in enumerate(lines) if line.startswith("- ")]
    if len(bullets) < 2 or bullets[-1] - bullets[0] != len(bullets) - 1:
        return None
    lines[bullets[0] : bullets[-1] + 1] = reversed(lines[bullets[0] : bullets[-1] + 1])
    return "\n".join(lines)


def drop_company_block(text: str, _: Company) -> str | None:
    new = re.sub(r"\n\n\*\*Company:\*\*[^\n]*", "", text)
    return None if new == text else new


def heading_punctuation(text: str, _: Company) -> str | None:
    return text.replace("**Warning signs**", "**Warning signs:**")


LEGITIMATE: dict[str, Edit] = {
    "rounded amount": round_money,
    "'increased by' for 'up'": say_increased,
    "thousand units": thousand_units,
    "no bold markers": plain_text,
    "bullets reordered": reorder_bullets,
    "company block dropped": drop_company_block,
    "heading punctuation": heading_punctuation,
}


@dataclass(frozen=True)
class Outcome:
    applicable: int
    flagged: int


def evaluate(edits: dict[str, Edit]) -> dict[str, Outcome]:
    """How many summaries each edit applies to, and how many of those the checks flag (hard failures only)."""
    companies = load_companies()
    results: dict[str, Outcome] = {}
    for name, edit in edits.items():
        applicable = flagged = 0
        for company in companies:
            base = template_summary(company)
            changed = edit(base, company)
            if changed is None or changed == base:
                continue
            applicable += 1
            flagged += bool(check_summary(company, changed).hard_failures)
        results[name] = Outcome(applicable, flagged)
    return results


def flag_removed_summaries(company: Company) -> list[tuple[str, str]]:
    """For each warning: a summary that states every other warning but not this one (label first, nothing else)."""
    facts = build_facts(company)
    flags = ordered_flags(facts)
    cases: list[tuple[str, str]] = []
    for code in dict.fromkeys(f.code for f in flags):  # all warnings of one type are removed together
        rest = [f for f in flags if f.code != code]
        if rest:
            bullets = "\n".join(f"- {f.text}" for f in rest[1:])
            cases.append((code, f"**{facts.label}: {rest[0].text}**\n\n**Warning signs**\n{bullets}"))
    return cases


def evaluate_flag_removal() -> dict[str, Outcome]:
    """Per warning type: does the completeness check notice that this one warning is missing?"""
    found: dict[str, list[int]] = {}
    for company in load_companies():
        for code, text in flag_removed_summaries(company):
            issues = check_summary(company, text).issues
            found.setdefault(code, []).append(int(any(i.code == "warning_missing" and i.detail == code for i in issues)))
    return {code: Outcome(len(v), sum(v)) for code, v in sorted(found.items())}


def main() -> None:
    print("Planted errors (the checks should flag these):")
    for name, o in evaluate(ERRORS).items():
        print(f"  {name:34} flagged {o.flagged}/{o.applicable}")
    print("One warning removed at a time (the completeness check should notice which one):")
    for code, o in evaluate_flag_removal().items():
        print(f"  {code:34} noticed {o.flagged}/{o.applicable}")
    print("Legitimate rewordings (the checks should NOT flag these):")
    for name, o in evaluate(LEGITIMATE).items():
        print(f"  {name:34} wrongly flagged {o.flagged}/{o.applicable}")


if __name__ == "__main__":
    main()
