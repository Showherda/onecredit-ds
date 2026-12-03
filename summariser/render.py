"""Turns facts into text: the facts block the model receives, and the code-only template (version 0)."""

from collections import Counter
from dataclasses import dataclass
from datetime import date

from app.main import Company
from summariser.facts import LABEL_NONE, CompanyFacts, Flag, YearFigures, build_facts, day, rm, times

# Most severe first. The order of warnings in a summary follows this list (our judgement).
SEVERITY = [
    "status_winding_up",
    "petition_pending",
    "opinion_not_clean",
    "negative_equity",
    "no_financials",
    "loss",
    "negative_cash_flow",
    "debt_service_cover_low",
    "interest_cover_low",
    "current_ratio_low",
    "pending_claims_large",
    "judgments_large",
    "leverage_high",
    "revenue_fall",
    "earlier_opinion_not_clean",
    "earlier_petition",
    "accounts_overdue",
]
COMPANY_CODES = {"new_managing_director", "board_turnover", "renamed", "concentrated_ownership"}
DATA_NOTE_CODES = {"single_year", "missing_year", "short_first_period"}
NO_CONCERNS_CAVEAT = "The record says nothing about quality, delivery, price or payment history."


@dataclass(frozen=True)
class Sections:
    label: str
    lead: str
    warnings: list[str]
    finances: list[str]
    finances_heading: str
    cases: str
    company: str
    confirm: list[str]


def ordered_flags(facts: CompanyFacts) -> list[Flag]:
    """Attention and check flags, most severe first."""
    rank = {code: i for i, code in enumerate(SEVERITY)}
    chosen = [f for f in facts.flags if f.tier in ("attention", "check")]
    codes = {f.code for f in chosen}
    if facts.latest is not None and facts.latest.ebitda < 0 and "interest_cover_low" in codes:
        # the negative-earnings warning already says interest and loan repayments were not covered
        chosen = [f for f in chosen if f.code != "debt_service_cover_low"]
    return sorted(chosen, key=lambda f: rank[f.code])


def percent_change(new: int, old: int) -> str:
    change = new / old - 1
    return f"{'up' if change >= 0 else 'down'} {abs(change):.0%}"


def finance_lines(facts: CompanyFacts) -> list[str]:
    latest, previous = facts.latest, facts.previous
    if latest is None:
        return []
    lines: list[str] = []
    when = "on the year" if previous is None or latest.year - previous.year == 1 else f"on {previous.year}"
    revenue = f"Revenue {rm(latest.revenue)}"
    if previous is not None and previous.revenue > 0:
        revenue += f", {percent_change(latest.revenue, previous.revenue)} {when}"
    profit = "loss after tax" if latest.profit_after_tax < 0 else "profit after tax"
    revenue += f"; {profit} {rm(abs(latest.profit_after_tax))}"
    if previous is not None:
        revenue += f" ({previous.year}: {rm(previous.profit_after_tax)})"
    lines.append(revenue + ".")
    codes = facts.codes()  # figures already stated as warnings are not repeated
    cash_parts: list[str] = []
    if "negative_cash_flow" not in codes:
        cash_parts.append(f"Operations generated {rm(latest.operating_cash_flow)} cash")
    if latest.interest_cover is not None and "interest_cover_low" not in codes:
        earnings = "earnings before interest, tax, depreciation and amortisation"
        cash_parts.append(f"{earnings} were {latest.interest_cover:.1f} times interest cost")
    if cash_parts:
        text = "; ".join(cash_parts)
        lines.append(text[0].upper() + text[1:] + ".")
    if latest.current_ratio is not None and "current_ratio_low" not in codes:
        lines.append(f"Short-term assets were {times(latest.current_ratio, 1)} times bills due within a year.")
    if latest.liabilities_to_equity is not None and "leverage_high" not in codes:
        lines.append(f"Total liabilities were {times(latest.liabilities_to_equity, 2)} times equity.")
    return lines


def case_line(company: Company, latest: YearFigures | None, stated: set[str] | None = None) -> str:
    cases = company.litigation.cases
    if not cases:
        return "No court cases in the record."
    against = [c for c in cases if c.role == "defendant"]
    brought = [c for c in cases if c.role == "plaintiff"]
    parts: list[str] = []
    if against:
        status = Counter(c.status.lower() for c in against)
        parts.append(f"{len(against)} against the company ({', '.join(f'{n} {s}' for s, n in status.most_common())})")
    if brought:
        status = Counter(c.status.lower() for c in brought)
        parts.append(f"{len(brought)} brought by the company ({', '.join(f'{n} {s}' for s, n in status.most_common())})")
    text = "; ".join(parts)
    pending = sum(c.claim_amount for c in against if c.status == "Pending")
    if pending > 0 and "pending_claims_large" not in (stated or set()):  # a warning already gives these figures
        share = f", {pending / latest.equity:.0%} of equity" if latest is not None and latest.equity > 0 else ""
        text += f". Pending claims against it total {rm(pending)}{share}"
    return text + "."


def company_line(company: Company, facts: CompanyFacts) -> str:
    profile = company.profile
    line = f"{profile.nature_of_business} ({profile.state}), incorporated {profile.incorporation_date[:4]}."
    extra = [f.text for f in facts.flags if f.code in COMPANY_CODES]
    return " ".join([line, *extra])


def confirm_items(company: Company, facts: CompanyFacts) -> list[str]:
    codes = facts.codes()
    items: list[str] = []
    if "status_winding_up" in codes:
        items.append("how far the winding up has progressed")
    if "petition_pending" in codes:
        items.append("the position of the pending winding-up petition")
    if "no_financials" in codes:
        items.append("financial statements")
    elif facts.latest is not None:
        later = sum(1 for c in company.litigation.cases if date.fromisoformat(c.filed_on) > facts.latest.year_end)
        if later or "accounts_overdue" in codes:
            note = f" ({later} {'case was' if later == 1 else 'cases were'} filed after these accounts' date)" if later else ""
            items.append(f"newer accounts{note}")
    return items


def build_sections(company: Company, facts: CompanyFacts) -> Sections:
    flags = ordered_flags(facts)
    lead = flags[0].text if flags else NO_CONCERNS_CAVEAT
    notes = [f.text for f in facts.flags if f.code in DATA_NOTE_CODES]
    heading = "Finances"
    if facts.latest is not None:
        heading += f" (year ended {day(facts.latest.year_end)}; audit opinion: {facts.latest.opinion.lower()})"
    return Sections(
        label=facts.label,
        lead=lead,
        warnings=[f.text for f in flags[1:]],
        finances=[*finance_lines(facts), *notes],
        finances_heading=heading,
        cases=case_line(company, facts.latest, facts.codes()),
        company=company_line(company, facts),
        confirm=confirm_items(company, facts),
    )


def template_summary(company: Company, facts: CompanyFacts | None = None) -> str:
    """Version 0: the summary written by code alone, as Markdown."""
    facts = facts or build_facts(company)
    s = build_sections(company, facts)
    parts = [f"**{s.label}: {s.lead}**" if s.label != LABEL_NONE else f"**{s.label}.** {s.lead}"]
    if s.warnings:
        parts.append("**Warning signs**\n" + "\n".join(f"- {w}" for w in s.warnings))
    if s.finances:
        parts.append(f"**{s.finances_heading}**\n" + "\n".join(f"- {line}" for line in s.finances))
    else:
        parts.append("**Finances:** no financial statements are in the record.")
    parts.append(f"**Court cases:** {s.cases}")
    parts.append(f"**Company:** {s.company}")
    if s.confirm:
        parts.append("**Confirm next:** " + "; ".join(s.confirm) + ".")
    return "\n\n".join(parts)


def facts_text(company: Company, facts: CompanyFacts | None = None) -> str:
    """The facts block given to the model: the same content as the template, labelled, with nothing left to calculate."""
    facts = facts or build_facts(company)
    s = build_sections(company, facts)
    lines = [f"Company: {facts.name} ({facts.registration_number})", f"Attention label: {s.label}"]
    flags = ordered_flags(facts)
    if flags:
        lines.append(f"Opening reason (the most severe warning, used in the opening line): {flags[0].text}")
        if flags[1:]:
            lines.append("Other warning signs, most severe first:")
            lines += [f"- {f.text}" for f in flags[1:]]
    else:
        lines.append(f"Warning signs: none listed. {NO_CONCERNS_CAVEAT}")
    lines.append(f"{s.finances_heading}:" if s.finances else "Finances: no financial statements are in the record.")
    lines += [f"- {line}" for line in s.finances]
    lines.append(f"Court cases: {s.cases}")
    lines.append(f"Company: {s.company}")
    if s.confirm:
        lines.append("To confirm next: " + "; ".join(s.confirm))
    return "\n".join(lines)
