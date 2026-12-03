"""Tests for the text rendering and the code-only template (version 0)."""

import json
import re
from pathlib import Path

from app.main import Company, load_companies
from summariser.baseline import write_template_summaries
from summariser.facts import LABEL_NONE, build_facts
from summariser.render import facts_text, template_summary

COMPANIES = load_companies()
BY_ID = {c.registration_number: c for c in COMPANIES}


def test_syn_001389_template_matches_hand_checked_figures() -> None:
    text = template_summary(BY_ID["SYN-001389"])
    assert text.startswith("**Check before proceeding: A winding-up petition")
    assert "RM50,100" in text
    assert "Revenue RM59.06 million, up 40% on the year" in text
    assert "profit after tax RM4.01 million (2023: RM2.79 million)" in text
    assert "generated RM7.64 million cash" in text
    assert "7.1 times interest cost" in text
    assert "Total liabilities were 2.50 times equity in 2024" in text  # stated once, as a warning
    assert text.count("2.50 times") == 1
    assert "Pending claims against it total RM731,700, 4% of equity" in text
    assert "8 against the company (3 pending, 3 settled, 2 withdrawn)" in text
    assert "4 cases were filed after these accounts' date" in text
    assert "Director 3 holds 87.78% of shares" in text


def test_every_company_renders_cleanly() -> None:
    for c in COMPANIES:
        for text in (template_summary(c), facts_text(c)):
            assert not re.search(r"\b(None|nan|inf)\b", text), c.registration_number
            assert "{" not in text, c.registration_number
            assert text.strip()


def test_company_without_financials_says_so() -> None:
    company = next(c for c in COMPANIES if not c.financials.years)
    text = template_summary(company)
    assert "no financial statements are in the record" in text.lower()
    assert "financial statements" in text.split("**Confirm next:**")[1]


def test_clean_company_gets_the_no_concerns_label_and_caveat() -> None:
    company = next(c for c in COMPANIES if build_facts(c).label == LABEL_NONE)
    text = template_summary(company)
    assert text.startswith(f"**{LABEL_NONE}.**")
    assert "quality, delivery, price or payment history" in text
    assert "**Warning signs**" not in text


def test_facts_text_lists_flags_most_severe_first() -> None:
    lines = facts_text(BY_ID["SYN-001389"]).splitlines()
    opening = next(line for line in lines if line.startswith("Opening reason"))
    assert "winding-up petition" in opening
    assert opening not in lines[lines.index(opening) + 1 :]
    others = [line for line in lines if line.startswith("- ")][:1]
    assert "Total liabilities" in others[0]  # the opening reason is not repeated in the list
    assert "winding-up petition is pending" not in others[0]


def test_one_case_is_not_pluralised() -> None:
    company = next(c for c in COMPANIES if "1 case was filed after" in template_summary(c))
    assert "1 cases" not in template_summary(company)


def test_template_length_is_reported_not_enforced() -> None:
    words = [len(template_summary(c).split()) for c in COMPANIES]
    assert min(words) > 30
    assert max(words) < 400  # a sanity bound only: length is a strongly preferred 100 to 180 words, scored as a rate


def test_baseline_file_has_one_valid_line_per_company(tmp_path: Path) -> None:
    path = write_template_summaries(tmp_path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert [r["registrationNumber"] for r in rows] == [c.registration_number for c in COMPANIES]
    assert all(set(r) == {"registrationNumber", "summary"} and r["summary"] for r in rows)


def test_edited_company_changes_the_summary() -> None:
    data = BY_ID["SYN-001389"].model_dump(by_alias=True)
    data["profile"]["status"] = "Winding up"
    text = template_summary(Company.model_validate(data))
    assert text.startswith("**Check before proceeding: The company's status is 'Winding up'")
