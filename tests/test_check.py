"""The checker is itself tested: correct summaries pass, planted errors are caught, rewordings are not flagged."""

import pytest

from app.main import Company, load_companies
from summariser.check import check_summary
from summariser.planted import ERRORS, LEGITIMATE, evaluate, evaluate_flag_removal
from summariser.render import template_summary

# Errors the code checks cannot see (wording only, no number or keyword changes). The checklist judge and reading cover these.
KNOWN_LIMITS = {"claims role swapped (words only)", "invented neutral claim"}


@pytest.fixture(scope="module")
def companies() -> list[Company]:
    return load_companies()


def test_templates_have_no_hard_failures(companies: list[Company]) -> None:
    for company in companies:
        result = check_summary(company, template_summary(company))
        assert result.hard_failures == [], company.registration_number


def test_planted_errors_are_caught() -> None:
    for name, outcome in evaluate(ERRORS).items():
        if name in KNOWN_LIMITS:
            assert outcome.flagged == 0, f"{name}: the limit moved, update KNOWN_LIMITS and the case study"
        elif name == "against/brought swapped":
            assert outcome.flagged >= outcome.applicable * 0.7, name  # equal counts on both sides cannot be seen
        else:
            assert outcome.applicable > 0, name
            assert outcome.flagged == outcome.applicable, name


def test_every_removed_warning_is_noticed() -> None:
    for code, outcome in evaluate_flag_removal().items():
        assert outcome.flagged == outcome.applicable, code


def test_legitimate_rewordings_are_not_flagged() -> None:
    for name, outcome in evaluate(LEGITIMATE).items():
        assert outcome.applicable > 0, name
        assert outcome.flagged == 0, name


def test_amount_with_its_own_year_is_not_blamed_on_another_year(companies: list[Company]) -> None:
    """ "FY2024 revenue was X (down from Y in FY2022)": Y belongs to FY2022 and the sentence also names FY2024."""
    company = next(c for c in companies if c.registration_number == "SYN-000451")
    text = "**Check these points**\n\n3. **Finances**: FY2024 revenue was RM 2,083,984 (down from RM 2,324,752 in FY2022)."
    assert "amount_attached_to_wrong_year" not in check_summary(company, text).codes


def test_loss_with_prior_year_is_not_blamed_on_the_latest_year(companies: list[Company]) -> None:
    company = next(c for c in companies if c.registration_number == "SYN-000546")
    text = (
        "Revenue was RM266.01 million (up 20% on the year) and profit after tax was RM16.81 million, "
        "recovering from a -RM7.42 million loss in 2023."
    )
    assert "amount_attached_to_wrong_year" not in check_summary(company, text).codes


def test_threshold_phrase_is_not_a_figure(companies: list[Company]) -> None:
    company = next(c for c in companies if c.registration_number == "SYN-000148")
    text = "EBITDA below 2 times interest cost in the latest year (FY2024 EBITDA of RM790,870 against interest of RM53,015)."
    assert "ratio_attached_to_wrong_year" not in check_summary(company, text).codes


def test_arithmetic_slip_is_caught(companies: list[Company]) -> None:
    company = next(c for c in companies if c.registration_number == "SYN-000923")
    result = check_summary(company, template_summary(company) + "\n\nRevenue fell 23.11% on the year.")
    assert "percent_not_in_record" in result.codes
