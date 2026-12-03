"""Facts and flags: every figure and warning sign is computed here, never by the language model.

The rules are described in the case study. Counts below come from the 50 records, as of 31 December 2025.
"""

import calendar
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Literal

from app.main import Case, Company, FinancialYear

AS_OF = date(2025, 12, 31)

Tier = Literal["attention", "check", "context"]
Label = Literal["Check before proceeding", "Check these points", "No listed concerns in this record"]

LABEL_ATTENTION: Label = "Check before proceeding"
LABEL_CHECK: Label = "Check these points"
LABEL_NONE: Label = "No listed concerns in this record"

CLEAN_OPINION = "Unqualified"
PETITION = "Winding-up petition"


@dataclass(frozen=True)
class Flag:
    """One finding: `code` is stable (tests and the checker use it), `text` is plain English with units."""

    code: str
    tier: Tier
    text: str


@dataclass(frozen=True)
class YearFigures:
    """The statement figures of one financial year, plus the ratios we calculate ourselves."""

    year: int
    year_end: date
    opinion: str
    revenue: int
    profit_after_tax: int
    operating_profit: int
    depreciation: int
    interest_expense: int
    borrowings_repaid: int
    operating_cash_flow: int
    cash: int
    current_assets: int
    current_liabilities: int
    total_liabilities: int
    equity: int

    @property
    def ebitda(self) -> int:
        """Earnings before interest, tax, depreciation and amortisation, as operating profit plus depreciation."""
        return self.operating_profit + self.depreciation

    @property
    def interest_cover(self) -> float | None:
        """EBITDA divided by interest cost: the Bank Negara Malaysia definition."""
        return self.ebitda / self.interest_expense if self.interest_expense > 0 else None

    @property
    def debt_service_cover(self) -> float | None:
        denominator = self.interest_expense + self.borrowings_repaid
        return self.ebitda / denominator if denominator > 0 else None

    @property
    def current_ratio(self) -> float | None:
        return self.current_assets / self.current_liabilities if self.current_liabilities > 0 else None

    @property
    def liabilities_to_equity(self) -> float | None:
        """Only meaningful when equity is positive."""
        return self.total_liabilities / self.equity if self.equity > 0 else None


@dataclass(frozen=True)
class CompanyFacts:
    registration_number: str
    name: str
    label: Label
    flags: list[Flag]
    latest: YearFigures | None
    previous: YearFigures | None
    years: list[int] = field(default_factory=list[int])

    def codes(self, tier: Tier | None = None) -> set[str]:
        return {f.code for f in self.flags if tier is None or f.tier == tier}

    @property
    def revenue_change(self) -> float | None:
        if self.latest is None or self.previous is None or self.previous.revenue <= 0:
            return None
        return self.latest.revenue / self.previous.revenue - 1


# ---- formatting ----


def times(value: float, threshold: float | None = None) -> str:
    """A ratio to 2 decimals, or 3 when 2 would round it onto the threshold it is on the other side of (0.996 is not "1.00")."""
    text = f"{value:.2f}"
    if threshold is not None and float(text) == threshold and value != threshold:
        return f"{value:.3f}"
    return text


def rm(amount: float) -> str:
    """Ringgit amount: millions with two decimals, otherwise whole ringgit with thousands separators."""
    sign = "-" if amount < 0 else ""
    value = abs(amount)
    if value >= 1_000_000:
        return f"{sign}RM{value / 1_000_000:.2f} million"
    return f"{sign}RM{value:,.0f}"


def day(value: date) -> str:
    return f"{value.day} {value.strftime('%B %Y')}"


def add_months(value: date, months: int) -> date:
    index = value.year * 12 + value.month - 1 + months
    year, month = divmod(index, 12)
    last_day = calendar.monthrange(year, month + 1)[1]
    return date(year, month + 1, min(value.day, last_day))


# ---- building the facts ----


def to_figures(y: FinancialYear) -> YearFigures:
    s = y.statements
    return YearFigures(
        year=y.financial_year,
        year_end=date.fromisoformat(y.financial_year_end),
        opinion=y.audit.opinion,
        revenue=s["revenue"],
        profit_after_tax=s["profitAfterTax"],
        operating_profit=s["operatingProfit"],
        depreciation=s["depreciation"],
        interest_expense=s["interestExpense"],
        borrowings_repaid=s["borrowingsRepaid"],
        operating_cash_flow=s["operatingCashFlow"],
        cash=s["cash"],
        current_assets=s["currentAssets"],
        current_liabilities=s["currentLiabilities"],
        total_liabilities=s["totalLiabilities"],
        equity=s["totalEquity"],
    )


def _against(cases: list[Case], status: str, case_type: str | None = None) -> list[Case]:
    return [
        c for c in cases if c.role == "defendant" and c.status == status and (case_type is None or c.case_type == case_type)
    ]


def build_facts(company: Company, as_of: date = AS_OF) -> CompanyFacts:
    figures = sorted((to_figures(y) for y in company.financials.years), key=lambda f: f.year)
    latest = figures[-1] if figures else None
    previous = figures[-2] if len(figures) > 1 else None
    profile = company.profile
    cases = company.litigation.cases
    flags: list[Flag] = []

    def add(code: str, tier: Tier, text: str) -> None:
        flags.append(Flag(code, tier, text))

    # -- attention tier --
    if profile.status == "Winding up":
        add("status_winding_up", "attention", "The company's status is 'Winding up' (being closed).")
    for c in _against(cases, "Pending", PETITION):
        add(
            "petition_pending",
            "attention",
            f"A winding-up petition (a creditor's court application to close the company) is pending: {c.case_number}, "
            f"filed {day(date.fromisoformat(c.filed_on))} for {rm(c.claim_amount)}. It is undecided.",
        )
    if latest is not None and latest.opinion != CLEAN_OPINION:
        add(
            "opinion_not_clean",
            "attention",
            f"The latest audit opinion ({latest.year}) is '{latest.opinion}', not a clean opinion.",
        )
    if latest is not None and latest.equity < 0:
        add(
            "negative_equity",
            "attention",
            f"Equity is negative ({rm(latest.equity)}) in {latest.year}: the company owes more than it owns.",
        )

    # -- check tier: financial --
    if latest is None:
        add(
            "no_financials",
            "check",
            "No financial statements are in the record, so financial health cannot be assessed; request statements.",
        )
    else:
        y = latest.year
        if latest.profit_after_tax < 0:
            add("loss", "check", f"The company made a loss after tax of {rm(-latest.profit_after_tax)} in {y}.")
        if latest.operating_cash_flow < 0:
            add(
                "negative_cash_flow",
                "check",
                f"Operations used cash in {y}: operating cash flow was {rm(latest.operating_cash_flow)}.",
            )
        cover = latest.interest_cover
        if cover is not None and cover < 2:
            if latest.ebitda < 0:
                text = (
                    f"Earnings before interest, tax, depreciation and amortisation were negative ({rm(latest.ebitda)}) "
                    f"in {y}, so interest cost and any loan repayments were not covered."
                )
            else:
                only = "only " if cover < 1 else ""
                text = (
                    f"Earnings before interest, tax, depreciation and amortisation covered interest cost {only}"
                    f"{times(cover, 1 if cover < 1 else 2)} times in {y}, below {1 if cover < 1 else 2}."
                )
            add("interest_cover_low", "check", text)
        dscr = latest.debt_service_cover
        if dscr is not None and dscr < 1:
            if latest.ebitda < 0:
                text = f"Earnings were negative in {y}, so interest and loan repayments were not covered."
            else:
                text = f"Debt service cover was {times(dscr, 1)} in {y}: earnings did not cover interest plus loan repayments."
            add("debt_service_cover_low", "check", text)
        ratio = latest.current_ratio
        if ratio is not None and ratio < 1:
            add(
                "current_ratio_low",
                "check",
                f"Short-term assets were {times(ratio, 1)} times bills due within a year in {y}, below 1.",
            )
        leverage = latest.liabilities_to_equity
        if leverage is not None and leverage > 2:
            add("leverage_high", "check", f"Total liabilities were {times(leverage, 2)} times equity in {y}, above 2.")
        if previous is not None and previous.revenue > 0:
            change = latest.revenue / previous.revenue - 1
            if change < -0.10:
                span = "" if latest.year - previous.year == 1 else f" over {latest.year - previous.year} years"
                add(
                    "revenue_fall",
                    "check",
                    f"Revenue fell {-change:.0%}{span}, from {rm(previous.revenue)} in {previous.year} "
                    f"to {rm(latest.revenue)} in {y}.",
                )

        # -- check tier: cases measured against the accounts --
        pending = sum(c.claim_amount for c in _against(cases, "Pending"))
        if pending > 0 and (pending > 0.10 * latest.equity or pending > latest.cash):
            share = f"{pending / latest.equity:.0%} of equity" if latest.equity > 0 else "equity is not positive"
            add(
                "pending_claims_large",
                "check",
                f"Pending claims against the company total {rm(pending)} ({share}; cash {rm(latest.cash)}).",
            )
        judged = sum(c.claim_amount for c in _against(cases, "Judgment entered"))
        if judged > 0 and judged > 0.10 * latest.equity:
            share = f"{judged / latest.equity:.0%} of equity" if latest.equity > 0 else "equity is not positive"
            add(
                "judgments_large",
                "check",
                f"Judgments entered against the company total {rm(judged)} ({share}). "
                "A judgment does not show who won or whether it was paid.",
            )

    # -- check tier: history and filing --
    for f in figures[:-1]:
        if f.opinion != CLEAN_OPINION:
            add("earlier_opinion_not_clean", "check", f"The audit opinion for {f.year} was '{f.opinion}'.")
    for c in cases:
        if c.case_type == PETITION and c.status != "Pending":
            add(
                "earlier_petition",
                "check",
                f"An earlier winding-up petition is no longer pending: {c.case_number}, "
                f"filed {day(date.fromisoformat(c.filed_on))} for {rm(c.claim_amount)}, {c.status.lower()}.",
            )
    if latest is not None:
        next_end = add_months(latest.year_end, 12)
        due = add_months(next_end, 6) + timedelta(days=30)
        if due < as_of:
            add(
                "accounts_overdue",
                "check",
                f"Accounts for the year ended {day(next_end)} would normally have been due by {day(due)} "
                "and are not in the record. No breach is alleged: extensions are possible.",
            )

    # -- context only: never changes the label --
    years = [f.year for f in figures]
    if len(figures) == 1:
        add("single_year", "context", f"Only one financial year ({years[0]}) is available, so no trend can be shown.")
    elif figures and years != list(range(years[0], years[-1] + 1)):
        missing = [str(n) for n in range(years[0], years[-1] + 1) if n not in years]
        noun = "year" if len(missing) == 1 else "years"
        add(
            "missing_year",
            "context",
            f"Financial {noun} {', '.join(missing)} {'is' if len(missing) == 1 else 'are'} missing from the record.",
        )
    if figures:
        first = figures[0]
        incorporated = date.fromisoformat(profile.incorporation_date)
        if incorporated > add_months(first.year_end, -12):
            months = (first.year_end - incorporated).days / 30.44
            if months < 11.5:
                add(
                    "short_first_period",
                    "context",
                    f"The first financial period ({first.year}) was only about {months:.0f} months, "
                    "so day-based ratios are distorted.",
                )
    recent = as_of - timedelta(days=365)
    directors = company.relationships.directors
    for d in directors:
        if d.designation == "Managing Director" and date.fromisoformat(d.appointed_on) > recent:
            add("new_managing_director", "context", f"New Managing Director from {day(date.fromisoformat(d.appointed_on))}.")
    new_directors = [d for d in directors if date.fromisoformat(d.appointed_on) > recent]
    if len(directors) >= 2 and 2 * len(new_directors) >= len(directors):
        add(
            "board_turnover",
            "context",
            f"{len(new_directors)} of {len(directors)} directors {'was' if len(new_directors) == 1 else 'were'} appointed "
            "within the last 12 months.",
        )
    for n in profile.former_names:
        if date.fromisoformat(n.changed_on) > add_months(as_of, -24):
            add(
                "renamed",
                "context",
                f"The company was renamed on {day(date.fromisoformat(n.changed_on))}; former name {n.name}.",
            )
    for s in company.relationships.shareholders:
        if s.percentage >= 75:
            add("concentrated_ownership", "context", f"{s.name} holds {s.percentage:.2f}% of shares.")
    brought = [c for c in cases if c.role == "plaintiff"]
    if brought:
        add(
            "cases_brought",
            "context",
            f"The company is the plaintiff in {len(brought)} case(s): claims it brought are not claims against it.",
        )

    if any(f.tier == "attention" for f in flags):
        label = LABEL_ATTENTION
    elif any(f.tier == "check" for f in flags):
        label = LABEL_CHECK
    else:
        label = LABEL_NONE
    return CompanyFacts(
        registration_number=company.registration_number,
        name=profile.company_name,
        label=label,
        flags=flags,
        latest=latest,
        previous=previous,
        years=years,
    )
