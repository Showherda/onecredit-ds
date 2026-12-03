"""Code checks for one summary against its record: accuracy, grounding, completeness, order, gaps and length.

Everything here is deterministic. It cannot judge meaning (a right number attached to the wrong thing, reversed wording that
keeps the same numbers, an invented claim): that is left to the checklist judge and to reading.
Length is a soft criterion, reported as a rate.

    uv run python -m summariser.check v3-facts
"""

import re
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Literal

from app.main import Company, load_companies
from summariser.facts import (
    AS_OF,
    LABEL_ATTENTION,
    LABEL_CHECK,
    LABEL_NONE,
    CompanyFacts,
    Flag,
    build_facts,
    to_figures,
)
from summariser.render import ordered_flags

Criterion = Literal["accurate", "grounded", "complete", "ordered", "gaps", "concise"]
CRITERIA: tuple[Criterion, ...] = ("accurate", "grounded", "complete", "ordered", "gaps", "concise")
PREFERRED_WORDS = (100, 180)
LABELS = (LABEL_ATTENTION, LABEL_CHECK, LABEL_NONE)
STATUS_WORDS = ("pending", "settled", "withdrawn", "dismissed", "judgment entered")
MONTH_NAMES = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
MONTHS = "|".join(MONTH_NAMES)

MONEY = re.compile(r"(?<![A-Za-z])RM\s?(\d[\d,]*(?:\.\d+)?)\s*(million|billion|thousand|m\b|bn\b|k\b)?", re.IGNORECASE)
PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s?%")
MULTIPLE = re.compile(r"(\d+(?:\.\d+)?)\s?(?:times|x)\b", re.IGNORECASE)
FULL_DATE = re.compile(rf"(\d{{1,2}}) ({MONTHS}) (\d{{4}})")
MONTH_YEAR = re.compile(rf"(?<!\d )\b({MONTHS}) (\d{{4}})")
ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
YEAR = re.compile(r"(?<![\d-])(?:FY\s?)?((?:19|20)\d{2})\b")
CASE_NUMBER = re.compile(r"CASE-\d{4}-\d{4}")
REGISTRATION = re.compile(r"SYN-\d{6}")
ROLE_NAMES = re.compile(r"\b(?:Director|Shareholder|Audit Firm) \d+\b")
DIRECTION = re.compile(
    r"\b(up|down|rose|fell|increased|decreased|grew|declined|dropped|higher|lower)\b[^.\n%]{0,25}?(\d+(?:\.\d+)?)\s?%",
    re.IGNORECASE,
)
STATUS_COUNT = re.compile(r"(\d+)\s+(pending|settled|withdrawn|dismissed|judgments? entered)", re.IGNORECASE)
ROLE_COUNT = re.compile(r"(?<![\d,.])(\d+)\s+(?:court\s+)?(?:cases?\s+)?(against|brought)\b", re.IGNORECASE)
UNITS = {"million": 1e6, "m": 1e6, "billion": 1e9, "bn": 1e9, "thousand": 1e3, "k": 1e3}
UP_WORDS = {"up", "rose", "increased", "grew", "higher"}

BANNED = re.compile(
    r"\b(safe|safely|reputable|trustworthy|reliable|healthy|financially sound|solid|stable|creditworthy"
    r"|low[- ]risk|high[- ]risk|recommend\w*|approv\w*|reject\w*|fraud\w*"
    r"|market leader|well[- ]established|thriving|struggling)\b",
    re.IGNORECASE,
)
CAUSE = re.compile(
    r"\b(due to|owing to|because|as a result of|caused by|driven by|attributable to|reflecting|likely|probably|possibly|"
    r"suggests?|may indicate|appears to)\b",
    re.IGNORECASE,
)
LABEL_REASON = re.compile(
    r"(Check before proceeding|Check these points|No listed concerns in this record)[^.\n]{0,120}?"
    r"(?:, )?(?:primarily |mainly )?(?:due to|because of|because|driven by|owing to)",
    re.IGNORECASE,
)
OUTCOME = re.compile(r"\b(lost the case|won the case|ruled against|ruled in favou?r|found liable|guilty)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Issue:
    criterion: Criterion
    code: str
    detail: str


@dataclass(frozen=True)
class CheckResult:
    issues: list[Issue]
    words: int

    def failed(self, criterion: Criterion) -> bool:
        return any(i.criterion == criterion for i in self.issues)

    @property
    def hard_failures(self) -> list[Issue]:
        """Everything except length, which is a soft target."""
        return [i for i in self.issues if i.criterion != "concise"]

    @property
    def codes(self) -> set[str]:
        return {i.code for i in self.issues}


# ---- approved values: everything a summary may state without it being an error ----


@dataclass
class Approved:
    money: list[float]
    year_money: dict[int, list[float]]
    year_multiples: dict[int, list[float]]
    percents: list[float]
    changes: dict[str, list[float]]  # signed percentage changes, by statement field
    multiples: list[float]
    years: set[int]
    dates: set[date]
    case_numbers: set[str]
    names: set[str]
    status_counts: set[tuple[int, str]]
    case_counts: set[int]
    roles: set[str]


def _changes(old: float, new: float) -> float | None:
    return (new / old - 1) * 100 if old else None


def approved_values(company: Company, facts: CompanyFacts) -> Approved:
    years = {y.financial_year: y for y in company.financials.years}
    money: list[float] = [float(company.profile.share_capital)]
    year_money: dict[int, list[float]] = {}
    year_multiples: dict[int, list[float]] = {}
    percents = [s.percentage for s in company.relationships.shareholders] + [10.0, 75.0, 100.0]
    changes: dict[str, list[float]] = {}
    multiples: list[float] = [1.0, 2.0]
    for n, y in years.items():
        values = [float(v) for v in y.statements.values()]
        f = to_figures(y)
        values += [float(f.ebitda), float(f.operating_cash_flow - y.statements["capitalExpenditure"])]
        year_money[n] = values
        money += values
        for group in y.ratios_and_metrics.values():
            for key, v in group.items():
                if v is None:
                    continue
                if "Ratio" in key or "Cover" in key or "Turnover" in key or "Cycle" in key or "days" in key.lower():
                    multiples.append(float(v))
                elif "Margin" in key or "margin" in key:
                    percents.append(float(v) * 100)
        year_multiples[n] = []
        for ratio in (f.interest_cover, f.debt_service_cover, f.current_ratio, f.liabilities_to_equity):
            if ratio is not None:
                multiples.append(ratio)
                year_multiples[n].append(ratio)
        if y.statements["revenue"]:
            numerators = ("grossProfit", "operatingProfit", "profitAfterTax", "profitBeforeTax", "operatingCashFlow")
            percents.extend(y.statements[numerator] / y.statements["revenue"] * 100 for numerator in numerators)
        percents.append(f.ebitda / y.statements["revenue"] * 100 if y.statements["revenue"] else 0.0)
    ordered = sorted(years)
    key_fields = (
        "revenue",
        "profitAfterTax",
        "operatingCashFlow",
        "totalEquity",
        "totalLiabilities",
        "cash",
        "borrowings",
        "operatingProfit",
    )
    for a in ordered:
        for b in ordered:
            if a < b:
                for field in key_fields:
                    old, new = years[a].statements[field], years[b].statements[field]
                    money.append(float(abs(new - old)))
                    year_money.setdefault(b, []).append(float(abs(new - old)))
                    change = _changes(old, new)
                    if change is not None:
                        changes.setdefault(field, []).append(change)
                        percents.append(abs(change))
    cases = company.litigation.cases
    claim_groups = [
        [c.claim_amount for c in cases],
        [c.claim_amount for c in cases if c.role == "defendant"],
        [c.claim_amount for c in cases if c.role == "plaintiff"],
    ]
    for status in ("Pending", "Settled", "Withdrawn", "Dismissed", "Judgment entered"):
        claim_groups.extend(
            [c.claim_amount for c in cases if c.status == status and c.role == role] for role in ("defendant", "plaintiff")
        )
        claim_groups.append([c.claim_amount for c in cases if c.status == status])
    money += [c.claim_amount for c in cases] + [sum(g) for g in claim_groups]
    if facts.latest is not None:
        for g in claim_groups:
            if facts.latest.equity > 0:
                percents.append(sum(g) / facts.latest.equity * 100)
            if facts.latest.cash > 0:
                percents.append(sum(g) / facts.latest.cash * 100)
    pairs: set[tuple[int, str]] = set()
    case_counts: set[int] = {len(cases)}
    for role in (None, "defendant", "plaintiff"):
        group = [c for c in cases if role is None or c.role == role]
        case_counts.add(len(group))
        for status, n in Counter(c.status.lower() for c in group).items():
            pairs.add((n, status))
    case_dates = {date.fromisoformat(c.filed_on) for c in cases}
    people = {date.fromisoformat(d.appointed_on) for d in company.relationships.directors}
    renames = {date.fromisoformat(n.changed_on) for n in company.profile.former_names}
    year_ends = {to_figures(y).year_end for y in years.values()}
    dates = case_dates | people | renames | year_ends | {date.fromisoformat(company.profile.incorporation_date), AS_OF}
    for f in facts.flags:  # dates computed by the code, such as the filing deadline
        dates |= {_parse_full_date(m) for m in FULL_DATE.finditer(f.text)}
    span = set(range(min(years), max(years) + 1)) if years else set()
    approved_years = {d.year for d in dates} | set(years) | span | {AS_OF.year}
    names = {d.name for d in company.relationships.directors} | {s.name for s in company.relationships.shareholders}
    names |= {y.audit.firm for y in years.values()}
    return Approved(
        money=money,
        year_money=year_money,
        year_multiples=year_multiples,
        percents=percents,
        changes=changes,
        multiples=multiples,
        years=approved_years,
        dates=dates,
        case_numbers={c.case_number for c in cases},
        names=names,
        status_counts=pairs,
        case_counts=case_counts,
        roles={c.role for c in cases},
    )


def _parse_full_date(match: re.Match[str]) -> date:
    return date.fromisoformat(f"{match.group(3)}-{MONTH_NAMES.index(match.group(2)) + 1:02d}-{int(match.group(1)):02d}")


# ---- helpers ----


def plain(text: str) -> str:
    """Markdown stripped, so patterns see words."""
    return re.sub(r"[*_#`>]", "", text)


def decimals(literal: str) -> int:
    return len(literal.split(".")[1]) if "." in literal else 0


def tol(literal: str, unit: float = 1.0) -> float:
    """How far a shown number may be from the true one: half a unit of its last digit, plus a little for rounding twice.

    The facts we give the model are already rounded (RM59.06 million); a model may round again (RM59.1 million).
    """
    return 0.55 * 10 ** (-decimals(literal)) * unit


def close(value: float, tolerance: float, candidates: list[float]) -> bool:
    return any(abs(value - c) <= tolerance + 1e-9 for c in candidates) or any(
        abs(value + c) <= tolerance + 1e-9 for c in candidates
    )


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.;])\s+|\n+", text) if s.strip()]


# ---- the checks ----


def check_accuracy(company: Company, facts: CompanyFacts, text: str) -> list[Issue]:
    ap = approved_values(company, facts)
    issues: list[Issue] = []

    def add(code: str, detail: str) -> None:
        issues.append(Issue("accurate", code, detail))

    body = CASE_NUMBER.sub(" ", text)
    for m in CASE_NUMBER.finditer(text):
        if m.group(0) not in ap.case_numbers:
            add("unknown_case_number", m.group(0))
    for m in REGISTRATION.finditer(text):
        if m.group(0) != company.registration_number:
            add("wrong_registration_number", m.group(0))
    for m in ROLE_NAMES.finditer(text):
        if m.group(0) not in ap.names:
            add("unknown_name", m.group(0))
    for m in MONEY.finditer(body):
        unit = UNITS.get((m.group(2) or "").lower(), 1.0)
        literal = m.group(1).replace(",", "")
        value = float(literal) * unit
        if not close(value, tol(literal, unit), ap.money):
            add("amount_not_in_record", m.group(0))
    for m in PERCENT.finditer(body):
        literal = m.group(1)
        if not close(float(literal), tol(literal), ap.percents):
            add("percent_not_in_record", m.group(0))
    for m in MULTIPLE.finditer(body):
        literal = m.group(1)
        if not close(float(literal), tol(literal), ap.multiples):
            add("multiple_not_in_record", m.group(0))
    for m in FULL_DATE.finditer(body):
        try:
            if _parse_full_date(m) not in ap.dates:
                add("date_not_in_record", m.group(0))
        except ValueError:
            add("date_not_in_record", m.group(0))
    for m in MONTH_YEAR.finditer(FULL_DATE.sub(" ", body)):
        month = MONTH_NAMES.index(m.group(1)) + 1
        if not any(d.month == month and d.year == int(m.group(2)) for d in ap.dates):
            add("month_not_in_record", m.group(0))
    leftover = FULL_DATE.sub(" ", ISO_DATE.sub(" ", REGISTRATION.sub(" ", body)))
    for m in YEAR.finditer(leftover):
        if int(m.group(1)) not in ap.years:
            add("year_not_in_record", m.group(0))
    for m in DIRECTION.finditer(body):
        word, magnitude, literal = m.group(1).lower(), float(m.group(2)), m.group(2)
        before = body[max(0, m.start() - 60) : m.end()].lower()
        fields = subject_fields(before)  # "Revenue ... down 7%" is about revenue only
        pool = [c for f in fields for c in ap.changes.get(f, [])] if fields else [c for v in ap.changes.values() for c in v]
        same = [c for c in pool if abs(abs(c) - magnitude) <= tol(literal) + 1e-9]
        if same and not any((c >= 0) == (word in UP_WORDS) for c in same):
            add("direction_wrong", m.group(0))
    for m in STATUS_COUNT.finditer(body):
        pair = (int(m.group(1)), m.group(2).lower().replace("judgments", "judgment"))
        if pair not in ap.status_counts:
            add("case_count_status_mismatch", m.group(0))
    for group in re.finditer(r"\(([^)]*)\)", body):  # "(2 settled, 2 pending)": a status is listed once
        listed = [m.group(2).lower() for m in STATUS_COUNT.finditer(group.group(1))]
        if len(listed) != len(set(listed)):
            add("status_listed_twice", group.group(0))
    cases = company.litigation.cases
    for m in ROLE_COUNT.finditer(body):
        wanted = "defendant" if m.group(2).lower() == "against" else "plaintiff"
        if int(m.group(1)) != sum(1 for c in cases if c.role == wanted):
            add("case_role_count_mismatch", m.group(0))
    lowered = body.lower()
    for role in ("plaintiff", "defendant"):
        if re.search(rf"\b{role}\b", lowered) and role not in ap.roles:
            add("role_not_in_record", role)
    by_number = {c.case_number: c for c in cases}
    for sentence in sentences(text):  # a sentence about exactly one case must state that case's status, not another
        numbers = CASE_NUMBER.findall(sentence)
        if len(numbers) == 1 and numbers[0] in by_number:
            wording = sentence.lower().replace("no longer pending", " ")
            stated = {w.split()[0] for w in STATUS_WORDS if re.search(rf"\b{w.split()[0]}", wording)}
            if stated and stated != {by_number[numbers[0]].status.lower().split()[0]}:
                add("case_status_mismatch", f"{numbers[0]} is {by_number[numbers[0]].status.lower()}")
    opinions = {y.financial_year: y.audit.opinion.lower() for y in company.financials.years}
    for sentence in sentences(text):  # an audit opinion stated for a year must be that year's opinion
        years_named = {int(y) for y in YEAR.findall(CASE_NUMBER.sub(" ", sentence))} & set(opinions)
        if len(years_named) == 1:
            year = next(iter(years_named))
            for keyword in ("disclaimer", "going concern", "adverse"):
                if keyword in sentence.lower() and keyword not in opinions[year]:
                    add("opinion_attached_to_wrong_year", f"{keyword} in a sentence about {year}")
    add_year_mismatches(company, ap, body, add)
    return issues


YEAR_THEN_AMOUNT = re.compile(
    r"\b(?:FY\s?)?((?:19|20)\d{2})\s*:\s*-?(RM\s?\d[\d,]*(?:\.\d+)?)\s*(million|billion|thousand|m\b|bn\b|k\b)?", re.IGNORECASE
)


BASE_YEAR = re.compile(
    r"\b(?:on|from|since|than|versus|vs\.?|against|compared (?:with|to))\s+(?:the \w+ \w+ \w+ )?(?:19|20)\d{2}\b", re.IGNORECASE
)


THRESHOLD_BEFORE = re.compile(r"\b(?:below|above|under|over|than|least|most)\s*$", re.IGNORECASE)

AMOUNT_THEN_YEAR = re.compile(
    r"(RM\s?\d[\d,]*(?:\.\d+)?)\s*(million|billion|thousand|m\b|bn\b|k\b)?(?:\s+(?:loss|profit|deficit|surplus))?\s+(?:in|for|during)\s+(?:FY\s?)?((?:19|20)\d{2})\b(?!\s*:)",
    re.IGNORECASE,
)

SUBJECTS: list[tuple[str, tuple[str, ...]]] = [
    (r"revenue|sales|turnover", ("revenue",)),
    (r"profit|loss|earnings", ("profitAfterTax", "operatingProfit")),
    (r"cash", ("operatingCashFlow", "cash")),
    (r"equity", ("totalEquity",)),
    (r"liabilities", ("totalLiabilities",)),
    (r"borrowings|debt", ("borrowings",)),
]


def subject_fields(preceding: str) -> tuple[str, ...]:
    """The statement fields a change phrase is about, judged by the nearest subject word before it."""
    best: tuple[int, tuple[str, ...]] = (-1, ())
    for pattern, fields in SUBJECTS:
        for m in re.finditer(pattern, preceding):
            if m.start() > best[0]:
                best = (m.start(), fields)
    return best[1]


def owners_of(ap: Approved, literal: str, unit_word: str | None) -> set[int]:
    unit = UNITS.get((unit_word or "").lower(), 1.0)
    digits = literal.replace(",", "")
    return {n for n, values in ap.year_money.items() if close(float(digits) * unit, tol(digits, unit), values)}


def add_year_mismatches(company: Company, ap: Approved, text: str, add: Callable[[str, str], None]) -> None:
    """A figure that belongs to one year but is attached to a different year.

    Two forms are checked: "YYYY: RMx" (the amount must belong to that year), and a sentence that mentions exactly one year, not
    in the "YYYY:" form, where every amount that belongs to a single other year is suspect.
    """
    fy = set(ap.year_money)
    claims = [c.claim_amount for c in company.litigation.cases]
    for s in sentences(text):
        for m in YEAR_THEN_AMOUNT.finditer(s):
            owners = owners_of(ap, m.group(2).upper().replace("RM", "").strip(), m.group(3))
            if owners and int(m.group(1)) not in owners:
                add("amount_attached_to_wrong_year", f"{m.group(1)}: {m.group(2)}")
        for m in AMOUNT_THEN_YEAR.finditer(s):  # "RM30.35 million in 2023"
            owners = owners_of(ap, m.group(1).upper().replace("RM", "").strip(), m.group(2))
            if owners and int(m.group(3)) not in owners:
                add("amount_attached_to_wrong_year", f"{m.group(1)} in {m.group(3)}")
        # a year that only names the comparison base ("up 5% on 2022") is not the year of the amounts
        # a year written right after an amount ("a RM7.42 million loss in 2023") belongs to that amount (checked above)
        own = AMOUNT_THEN_YEAR.sub(" ", BASE_YEAR.sub(" ", CASE_NUMBER.sub(" ", s)))
        years = {int(y) for y in YEAR.findall(own)} & fy
        if len(years) != 1 or YEAR_THEN_AMOUNT.search(s):
            continue
        year = next(iter(years))
        tied = [m.span() for m in AMOUNT_THEN_YEAR.finditer(s)]  # amounts already checked against their own year
        for m in MONEY.finditer(s):
            if any(a <= m.start() < b for a, b in tied):
                continue
            literal = m.group(1).replace(",", "")
            unit = UNITS.get((m.group(2) or "").lower(), 1.0)
            value, tolerance = float(literal) * unit, tol(literal, unit)
            owners = owners_of(ap, m.group(1), m.group(2))
            if owners and year not in owners and not close(value, tolerance, claims):
                add("amount_attached_to_wrong_year", f"{m.group(0)} in a sentence about {year}")
        for m in MULTIPLE.finditer(s):
            if THRESHOLD_BEFORE.search(s[: m.start()]):  # "below 2 times" is a rule threshold, not a figure
                continue
            literal = m.group(1)
            owners = {n for n, values in ap.year_multiples.items() if close(float(literal), tol(literal), values)}
            if owners and year not in owners:
                add("ratio_attached_to_wrong_year", f"{m.group(0)} in a sentence about {year}")


def check_grounding(facts: CompanyFacts, text: str) -> list[Issue]:
    issues = [Issue("grounded", "verdict_word", m.group(0)) for m in BANNED.finditer(text)]
    # "Check before proceeding due to a pending petition" gives the reason for the label, not a cause the record does not state
    unlabelled = LABEL_REASON.sub(lambda m: m.group(1), text)
    issues += [Issue("grounded", "cause_or_speculation", m.group(0)) for m in CAUSE.finditer(unlabelled)]
    issues += [Issue("grounded", "case_outcome_claim", m.group(0)) for m in OUTCOME.finditer(text)]
    lowered = text.lower()
    if "no_financials" in facts.codes() and re.search(r"\b(dormant|clean accounts|in breach)\b", lowered):
        issues.append(Issue("grounded", "unsupported_inference_about_missing_accounts", "dormant, clean or in breach"))
    if re.search(r"\bbreach\b", lowered) and not re.search(
        r"\bno breach\b|\bnot (?:a )?breach\b|\bbreach of contract\b", lowered
    ):
        issues.append(Issue("grounded", "breach_alleged", "breach"))
    return issues


def _has(text: str, *patterns: str) -> bool:
    return all(re.search(p, text) for p in patterns)


DETECT: dict[str, tuple[str, ...]] = {
    # status "Winding up" is written with a space; a winding-up petition is hyphenated, so the two are told apart
    "status_winding_up": (r"(?<![\w-])winding up(?![\w-])|being wound up|being closed",),
    "petition_pending": (r"petition", r"pending|undecided"),
    "opinion_not_clean": (r"disclaimer|going concern|qualified|adverse|opinion",),
    "negative_equity": (r"negative", r"equity"),
    "no_financials": (r"(financial statements|accounts)", r"\bno\b|\bnot\b|without|absent|missing"),
    "loss": (r"\bloss",),
    "negative_cash_flow": (r"cash", r"used|negative|outflow|burn|consumed|\-rm"),
    "debt_service_cover_low": (r"debt service|loan repayments|repayments",),
    "interest_cover_low": (r"earnings before interest|interest cover|covered interest|interest cost|ebitda",),
    "current_ratio_low": (r"short-term assets|current ratio|current assets|bills due",),
    "pending_claims_large": (r"pending", r"claim"),
    "judgments_large": (r"judgments|judgment[^.]{0,40}(?:against|total)",),
    "leverage_high": (r"liabilit", r"equity"),
    "revenue_fall": (r"revenue", r"fell|fall|down|declin|drop|decreas|lower|reduc"),
    "earlier_opinion_not_clean": (r"disclaimer|going concern|qualified|adverse|opinion",),
    "earlier_petition": (r"petition", r"earlier|previous|prior|no longer|settled|withdrawn|dismissed"),
    "accounts_overdue": (
        r"newer accounts|later accounts|latest accounts|overdue|normally have been due|not in the record|due by|march 2025"
        r"|accounts for the year",
    ),
}


def mentioned(flag: Flag, lowered: str) -> bool:
    if flag.code == "petition_pending":  # "no longer pending" is about an earlier petition, not a pending one
        lowered = lowered.replace("no longer pending", " ")
    return _has(lowered, *DETECT[flag.code])


def check_completeness(facts: CompanyFacts, text: str) -> list[Issue]:
    lowered = plain(text).lower()
    return [Issue("complete", "warning_missing", f.code) for f in ordered_flags(facts) if not mentioned(f, lowered)]


BLOCKS = [("warning", 1), ("financ", 2), ("court|case|litigation", 3), ("company|people", 4), ("confirm|next", 5)]


def check_order(facts: CompanyFacts, text: str) -> list[Issue]:
    issues: list[Issue] = []
    flat = plain(text)
    found = [(m.start(), m.group(0)) for m in re.finditer("|".join(re.escape(label) for label in LABELS), flat, re.IGNORECASE)]
    wanted = facts.label.lower()
    if not found or found[0][1].lower() != wanted or found[0][0] > 160:
        issues.append(Issue("ordered", "label_not_first_or_wrong", f"expected '{facts.label}'"))
    if any(label.lower() != wanted for _, label in found):
        issues.append(Issue("ordered", "other_label_used", ", ".join(sorted({label for _, label in found}))))
    flags = ordered_flags(facts)
    if flags and not mentioned(flags[0], flat[:420].lower()):
        issues.append(Issue("ordered", "most_severe_reason_not_first", flags[0].code))
    ranks: list[int] = []
    for line in text.splitlines():
        head = plain(line).strip().lower()[:30]
        if not head or not (line.lstrip().startswith(("**", "#"))):
            continue
        for pattern, rank in BLOCKS:
            if re.match(rf"(?:{pattern})", head):
                ranks.append(rank)
                break
    if ranks != sorted(ranks):
        issues.append(Issue("ordered", "blocks_out_of_order", str(ranks)))
    return issues


def check_gaps(facts: CompanyFacts, text: str) -> list[Issue]:
    lowered = plain(text).lower()
    issues: list[Issue] = []
    codes = facts.codes()
    if "single_year" in codes and not _has(lowered, r"one (financial )?year|single|only", r"year"):
        issues.append(Issue("gaps", "single_year_not_stated", "only one year of accounts"))
    if "missing_year" in codes:
        missing = [str(y) for y in range(facts.years[0], facts.years[-1] + 1) if y not in facts.years]
        if not (
            any(y in lowered for y in missing)
            and re.search(r"missing|not in|absent|no accounts|gap|unavailable|not available", lowered)
        ):
            issues.append(Issue("gaps", "missing_year_not_stated", ", ".join(missing)))
    if "short_first_period" in codes and not re.search(r"first (financial )?period|months|part[- ]year|short", lowered):
        issues.append(Issue("gaps", "short_first_period_not_stated", "first period under 12 months"))
    return issues


def check_length(text: str) -> tuple[list[Issue], int]:
    words = len(text.split())
    low, high = PREFERRED_WORDS
    issues = [] if low <= words <= high else [Issue("concise", "outside_preferred_length", f"{words} words")]
    return issues, words


def check_summary(company: Company, summary: str, facts: CompanyFacts | None = None) -> CheckResult:
    facts = facts or build_facts(company)
    text = summary.strip()
    issues = check_accuracy(company, facts, text)
    issues += check_grounding(facts, plain(text))
    issues += check_completeness(facts, text)
    issues += check_order(facts, text)
    issues += check_gaps(facts, text)
    length_issues, words = check_length(text)
    return CheckResult(issues + length_issues, words)


# ---- command line: pass rates for a saved version ----


def main() -> None:
    from app.main import SUMMARIES
    from summariser.run import read_rows

    version = sys.argv[1]
    rows = read_rows(SUMMARIES / f"{version}.jsonl")
    companies = {c.registration_number: c for c in load_companies()}
    results = {k: check_summary(companies[k], s) for k, s in rows.items()}
    print(f"{version}: {len(results)} summaries")
    for criterion in CRITERIA:
        failed = [k for k, r in results.items() if r.failed(criterion)]
        print(f"  {criterion:9} pass {len(results) - len(failed)}/{len(results)}")
    for k, r in results.items():
        for issue in r.hard_failures:
            print(f"    {k} {issue.criterion}/{issue.code}: {issue.detail}")


if __name__ == "__main__":
    main()
