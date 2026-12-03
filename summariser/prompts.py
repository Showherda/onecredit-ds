# ruff: noqa: E501  (prompt text reads better on long lines)
"""The prompts for versions 1 to 3. Never edit a prompt after reporting its results: add a new PROMPT_VERSION instead.

- v1-naive:   no guidance, raw record.
- v2-guided:  the reader, order, length and rules in words, raw record; the model works everything out itself.
- v3-facts:   the same guidance, but the model receives facts and flags already computed by code and calculates nothing.
"""

import json

from app.main import Company
from summariser.facts import AS_OF, build_facts
from summariser.render import facts_text

PROMPT_VERSION = "p4"
VERSIONS = ("v1-naive", "v2-guided", "v3-facts")

GUIDANCE = f"""You write the first-read summary of a company for a supplier and partner vetting team.

Reader: someone on the team who understands basic financial terms but is not an analyst. They have about a minute per company \
and use your summary to decide whether the company needs a closer look. The full record sits below your summary, so do not \
repeat routine detail. Records are as of {AS_OF.day} {AS_OF.strftime("%B %Y")}. Amounts are in Malaysian ringgit (RM).

Output: Markdown, with no preamble. Strongly preferred length: 100 to 180 words.

Format and order, using these bold headings, in this order:
1. The opening line, in bold: the attention label, a colon, then the most serious reason in one sentence (the label alone when there are no warnings).
2. **Warning signs** (a bullet list; only the warnings other than the opening reason).
3. **Finances**.
4. **Court cases**.
5. **Company and people**.
6. **What to confirm next**.
State each fact once: do not repeat the opening reason under Warning signs, and do not repeat a warning under Finances. Leave out any block that has nothing to say. A company with no concerns gets a shorter summary.

Rules:
- Use only the information provided. Never estimate, guess or add outside knowledge. Quote figures exactly as given, with \
units and years.
- Every warning sign must appear, stated plainly and not softened.
- Give no verdicts ("safe", "reputable", "low risk", "approve", "reject") and do not explain causes the record does not state.
- Write in English, and give a business description in English even when the record has it in Malay. Write "earnings before interest, tax, depreciation and amortisation" in full and do not abbreviate it.
- Say plainly what is missing: no financial statements, missing years, older accounts.
- A pending case is undecided. A judgment entered does not say who won or whether it was paid. Settled and withdrawn cases show \
no outcome. Cases the company brought as plaintiff are not claims against it.
- Do not describe a trend from a single year. A clean audit opinion does not make a weak company sound.
- People are named by role, such as Director 1. Report them as recorded and do not link people across companies.
- The attention label is one of: "Check before proceeding", "Check these points", "No listed concerns in this record". The last \
one does not mean a good supplier."""

LABEL_RULES = """Label rules:
- "Check before proceeding" if the company's status is Winding up, a winding-up petition is pending against it, the latest audit \
opinion is not clean ("Unqualified"), or the latest year's equity is negative.
- Otherwise "Check these points" if any of these apply: there are no financial statements; in the latest year, a loss after tax, \
negative operating cash flow, earnings before interest, tax, depreciation and amortisation (operating profit plus depreciation) \
below 2 times interest cost, debt service cover (that earnings figure divided by interest plus loan repayments) below 1, \
short-term assets below bills due within a year, total liabilities above 2 times positive equity, or revenue down more than 10% \
on the previous year; pending claims against the company above 10% of equity or above cash; judgments entered against it above \
10% of equity; an earlier audit opinion that was not clean; a winding-up petition that is no longer pending; or accounts for the \
next financial year already past due (6 months after year end plus 30 days) and missing from the record.
- Otherwise "No listed concerns in this record"."""

INPUT_RAW = f"""Input: you receive the company's full record as JSON (ratios are decimals, amounts are in RM). Work out what matters \
yourself: decide the attention label, calculate any figure you need, and write the summary.

{LABEL_RULES}"""

INPUT_FACTS = """Input: you receive facts that code has already calculated and checked, with the attention label already decided. \
Do not calculate anything and do not change any figure or the label. Write the summary from these facts.
What to confirm next: use only the items given under "To confirm next". When none are given, leave the block out, except for a company with no listed concerns: say that the record says nothing about quality, delivery, price or payment history. Do not add your own advice or questions."""


def system_prompt(version: str) -> str:
    match version:
        case "v1-naive":
            return ""
        case "v2-guided":
            return f"{GUIDANCE}\n\n{INPUT_RAW}"
        case "v3-facts":
            return f"{GUIDANCE}\n\n{INPUT_FACTS}"
    raise ValueError(f"Unknown version {version}")


def record_json(company: Company) -> str:
    return json.dumps(company.model_dump(by_alias=True), ensure_ascii=False, separators=(",", ":"))


def user_prompt(version: str, company: Company) -> str:
    match version:
        case "v1-naive":
            return f"Summarise this company.\n\n{record_json(company)}"
        case "v2-guided":
            return f"Company record:\n{record_json(company)}"
        case "v3-facts":
            return f"Facts:\n{facts_text(company, build_facts(company))}"
    raise ValueError(f"Unknown version {version}")
