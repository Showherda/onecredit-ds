"""Tests for the prompts and the split."""

import pytest

from app.main import load_companies
from summariser.facts import build_facts
from summariser.prompts import GUIDANCE, INPUT_FACTS, INPUT_RAW, VERSIONS, record_json, system_prompt, user_prompt
from summariser.render import facts_text
from summariser.run import select
from summariser.splits import TUNING

COMPANIES = load_companies()
IDS = {c.registration_number for c in COMPANIES}


def test_split_is_14_plus_36_and_disjoint() -> None:
    assert len(TUNING) == len(set(TUNING)) == 14
    assert set(TUNING) <= IDS
    held_out = select("heldout", frozen=True)
    assert len(held_out) == 36
    assert not set(held_out) & set(TUNING)
    assert set(held_out) | set(TUNING) == IDS


def test_held_out_and_all_need_the_frozen_flag() -> None:
    with pytest.raises(SystemExit):
        select("heldout", frozen=False)
    with pytest.raises(SystemExit):
        select("all", frozen=False)
    assert len(select("tuning", frozen=False)) == 14


def test_length_wording_is_strongly_preferred_and_never_says_soft() -> None:
    for version in VERSIONS[1:]:
        prompt = system_prompt(version)
        assert "Strongly preferred length: 100 to 180 words." in prompt
        for forbidden in ("hard limit", "not strict", "soft limit", "flexible", "approximate", "exceed"):
            assert forbidden not in prompt.lower()


def test_v1_is_naive() -> None:
    assert system_prompt("v1-naive") == ""
    assert user_prompt("v1-naive", COMPANIES[0]).startswith("Summarise this company.")


def test_v2_and_v3_share_guidance_and_differ_only_in_the_input_description() -> None:
    assert system_prompt("v2-guided") == f"{GUIDANCE}\n\n{INPUT_RAW}"
    assert system_prompt("v3-facts") == f"{GUIDANCE}\n\n{INPUT_FACTS}"
    assert "Label rules" in system_prompt("v2-guided")
    assert "Label rules" not in system_prompt("v3-facts")


def test_v3_gets_computed_facts_and_v2_gets_the_raw_record() -> None:
    company = next(c for c in COMPANIES if c.registration_number == "SYN-001389")
    assert user_prompt("v3-facts", company) == f"Facts:\n{facts_text(company, build_facts(company))}"
    assert "Attention label: Check before proceeding" in user_prompt("v3-facts", company)
    assert '"registrationNumber":"SYN-001389"' in user_prompt("v2-guided", company)
    assert user_prompt("v2-guided", company).endswith(record_json(company))
    assert "Attention label" not in user_prompt("v2-guided", company)  # the model must work the label out itself


def test_v3_facts_contain_no_raw_json() -> None:
    for company in COMPANIES:
        prompt = user_prompt("v3-facts", company)
        assert '"financials"' not in prompt
        assert "{" not in prompt


def test_unknown_version_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown version"):
        system_prompt("v9")
    with pytest.raises(ValueError, match="Unknown version"):
        user_prompt("v9", COMPANIES[0])
