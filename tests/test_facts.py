"""Tests for the facts-and-flags module.

Expected values for SYN-001389 were calculated by hand from the raw record, not by this code.
"""

from collections import Counter
from datetime import date

import pytest

from app.main import Company, load_companies
from summariser.facts import (
    LABEL_ATTENTION,
    LABEL_CHECK,
    LABEL_NONE,
    CompanyFacts,
    add_months,
    build_facts,
    rm,
    times,
)

COMPANIES = load_companies()
BY_ID = {c.registration_number: c for c in COMPANIES}
FACTS = {c.registration_number: build_facts(c) for c in COMPANIES}


def facts_of(registration_number: str) -> CompanyFacts:
    return FACTS[registration_number]


# ---- formatting helpers ----


def test_rm_formatting() -> None:
    assert rm(59_059_072) == "RM59.06 million"
    assert rm(50_100) == "RM50,100"
    assert rm(-2_400_000) == "-RM2.40 million"
    assert rm(0) == "RM0"


def test_add_months_clamps_to_month_end() -> None:
    assert add_months(date(2025, 1, 31), 1) == date(2025, 2, 28)
    assert add_months(date(2025, 3, 31), 6) == date(2025, 9, 30)
    assert add_months(date(2024, 3, 31), 12) == date(2025, 3, 31)


# ---- hand-calculated example ----


def test_hand_calculated_figures_for_syn_001389() -> None:
    f = facts_of("SYN-001389")
    assert f.latest is not None
    assert f.previous is not None
    assert (f.latest.year, f.previous.year) == (2024, 2023)
    assert f.latest.ebitda == 6_657_765 + 3_107_909 == 9_765_674
    assert f.latest.interest_cover == pytest.approx(7.0591, abs=1e-3)  # 9,765,674 / 1,383,412
    assert f.latest.current_ratio == pytest.approx(1.1963, abs=1e-3)  # 24,788,312 / 20,721,025
    assert f.latest.liabilities_to_equity == pytest.approx(2.5039, abs=1e-3)  # 46,657,310 / 18,634,176
    assert f.revenue_change == pytest.approx(0.4040, abs=1e-3)  # 59,059,072 / 42,064,722 - 1


def test_syn_001389_flags() -> None:
    f = facts_of("SYN-001389")
    assert f.label == LABEL_ATTENTION
    assert f.codes("attention") == {"petition_pending"}
    # Pending claims are 122,100 + 559,500 + 50,100 = 731,700, which is 3.9% of equity and below cash: not large.
    assert "pending_claims_large" not in f.codes()
    assert {"leverage_high", "earlier_petition"} <= f.codes("check")
    assert {"new_managing_director", "concentrated_ownership"} <= f.codes("context")
    assert "accounts_overdue" not in f.codes()  # September year end: the next set is not yet due
    assert sum(x.code == "earlier_petition" for x in f.flags) == 2


# ---- regression against the counts previewed in the method report ----


def test_label_counts() -> None:
    assert Counter(f.label for f in FACTS.values()) == {LABEL_CHECK: 32, LABEL_NONE: 13, LABEL_ATTENTION: 5}


def test_attention_companies() -> None:
    attention = {k for k, f in FACTS.items() if f.label == LABEL_ATTENTION}
    assert attention == {f"SYN-00{n}" for n in ("0545", "1212", "0286", "1389", "0451")}


def test_rule_counts() -> None:
    counts = Counter(code for f in FACTS.values() for code in f.codes())
    expected = {
        "status_winding_up": 2,
        "petition_pending": 2,
        "negative_equity": 1,
        "no_financials": 3,
        "loss": 11,
        "negative_cash_flow": 11,
        "interest_cover_low": 11,
        "debt_service_cover_low": 15,
        "current_ratio_low": 7,
        "leverage_high": 9,
        "revenue_fall": 7,
        "pending_claims_large": 3,
        "judgments_large": 3,
        "earlier_opinion_not_clean": 3,
        "earlier_petition": 3,
        "accounts_overdue": 8,
    }
    assert {k: counts[k] for k in expected} == expected
    assert "opinion_not_clean" not in counts  # no real record has a non-clean latest opinion


def test_stated_ebitda_matches_our_calculation() -> None:
    for c in COMPANIES:
        for y in c.financials.years:
            stated = y.ratios_and_metrics["profitability"]["ebitda"]
            assert stated == y.statements["operatingProfit"] + y.statements["depreciation"], c.registration_number


# ---- rules no real record triggers, tested on edited copies ----


def edited(registration_number: str, change: dict[str, object]) -> Company:
    """A copy of a record with top-level fields replaced (as camelCase JSON)."""
    data = BY_ID[registration_number].model_dump(by_alias=True)
    data.update(change)
    return Company.model_validate(data)


def clean_company() -> Company:
    return next(c for c in COMPANIES if FACTS[c.registration_number].label == LABEL_NONE)


def test_non_clean_latest_opinion_is_attention() -> None:
    company = clean_company()
    data = company.model_dump(by_alias=True)
    data["financials"]["years"][-1]["audit"]["opinion"] = "Unqualified with material uncertainty on going concern"
    f = build_facts(Company.model_validate(data))
    assert f.label == LABEL_ATTENTION
    assert "opinion_not_clean" in f.codes("attention")


def test_negative_equity_is_attention_and_has_no_leverage_flag() -> None:
    company = clean_company()
    data = company.model_dump(by_alias=True)
    data["financials"]["years"][-1]["statements"]["totalEquity"] = -1_000
    f = build_facts(Company.model_validate(data))
    assert f.label == LABEL_ATTENTION
    assert "negative_equity" in f.codes()
    assert "leverage_high" not in f.codes()  # the ratio is meaningless for negative equity


def test_no_financials_is_check_with_no_figures() -> None:
    f = build_facts(edited(clean_company().registration_number, {"financials": {"years": []}}))
    assert f.label == LABEL_CHECK
    assert f.latest is None
    assert f.codes("check") == {"no_financials"}


def test_zero_interest_gives_no_interest_cover() -> None:
    company = clean_company()
    data = company.model_dump(by_alias=True)
    data["financials"]["years"][-1]["statements"]["interestExpense"] = 0
    f = build_facts(Company.model_validate(data))
    assert f.latest is not None
    assert f.latest.interest_cover is None
    assert "interest_cover_low" not in f.codes()


def has_march_year_end(facts: CompanyFacts) -> bool:
    return facts.latest is not None and facts.latest.year_end == date(2024, 3, 31)


def test_accounts_overdue_depends_on_year_end() -> None:
    march = next(c for c in COMPANIES if has_march_year_end(FACTS[c.registration_number]))
    assert "accounts_overdue" in FACTS[march.registration_number].codes()
    # Same company judged as of 1 October 2025: the March 2025 accounts are not yet late (due 30 October 2025).
    assert "accounts_overdue" not in build_facts(march, as_of=date(2025, 10, 1)).codes()


def test_interest_cover_boundaries() -> None:
    company = clean_company()
    data = company.model_dump(by_alias=True)
    s = data["financials"]["years"][-1]["statements"]
    s["operatingProfit"], s["depreciation"], s["interestExpense"] = 150, 50, 100  # EBITDA 200 / 100 = exactly 2
    assert "interest_cover_low" not in build_facts(Company.model_validate(data)).codes()
    s["operatingProfit"] = 149  # 199 / 100 = 1.99
    assert "interest_cover_low" in build_facts(Company.model_validate(data)).codes()


def test_negative_earnings_are_described_in_words_not_as_a_negative_multiple() -> None:
    f = facts_of("SYN-000148")
    assert f.latest is not None
    assert f.latest.ebitda < 0
    texts = " ".join(flag.text for flag in f.flags)
    assert "were negative" in texts
    assert "-14" not in texts
    assert "-5.6" not in texts


def test_ratio_next_to_a_threshold_is_not_rounded_onto_it() -> None:
    assert times(0.9963, 1) == "0.996"  # "1.00 times, below 1" would contradict itself
    assert times(1.9955, 2) == "1.996"
    assert times(0.83, 1) == "0.83"
    assert times(1.0, 1) == "1.00"
    assert times(2.5) == "2.50"
