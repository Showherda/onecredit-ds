# Case study: company summaries

## 1. What a good summary is for this team, and why

**Reader and decision.** The reader is a member of the supplier and partner vetting team. They understand basic financial terms but are not credit analysts, and they have about a minute per company. The full record is one click away, so the summary's job is not to replace it. It tells the reader whether this company needs a closer look and where to look first. It is not a credit decision.

**What a summary must contain**, in this order:

1. An attention label with the most serious reason: "Check before proceeding", "Check these points", or "No listed concerns in this record".
2. Every warning sign, stated plainly.
3. Key finances for the latest year: revenue and its change, profit or loss, operating cash flow, interest cover, short-term liquidity and borrowing.
4. Court cases, with who brought them and their status.
5. Company and people: what it does, where, when incorporated, and ownership or management changes.
6. What to confirm next.

**What it must leave out.** Verdicts ("safe", "low risk"), predictions, causes the record does not state, outside knowledge, and advice. A reader who is told a company is "reputable" stops looking. The label for a clean record is worded "No listed concerns in this record" so it cannot be read as an endorsement; the summary also says the record says nothing about quality, delivery, price or payment history.

**Length and format.** A strongly preferred 100 to 180 words, in fixed Markdown blocks so that readers find the same thing in the same place for every company. Length is a preference, not a rule: a company with nothing to report should be shorter, and a company with many warnings may run over. It is therefore measured as a rate and is not counted as a failure.

**Why the label and warnings come from rules.** The same record must always get the same label, and a reader must be able to see why. The rules are fixed in code (`summariser/facts.py`):

- *Check before proceeding*: status Winding up, a winding-up petition pending, the latest audit opinion not "Unqualified", or negative equity.
- *Check these points*: no financial statements; or, in the latest year, a loss, negative operating cash flow, earnings before interest, tax, depreciation and amortisation (EBITDA) below 2 times interest, debt service cover below 1, short-term assets below short-term bills, liabilities above 2 times positive equity, or revenue down more than 10%; pending claims above 10% of equity or above cash; judgments above 10% of equity; an earlier non-clean opinion; an earlier petition no longer pending; or accounts overdue (6 months after year end plus 30 days, before 31 December 2025).
- *No listed concerns*: none of the above.

The thresholds are judgements informed by lending practice (EBITDA over interest follows the convention used by Bank Negara Malaysia), not values fitted to this data. On the 50 companies the labels split 5 / 32 / 13.

**Hard cases.**

- *No financial statements:* say so, and do not infer ("dormant", "in breach").
- *Court cases:* a pending case is undecided; a judgment entered does not show who won or whether it was paid; settled and withdrawn cases show no outcome; cases the company brought as plaintiff are not claims against it.
- *Old accounts:* the record is as of 31 December 2025. Missing newer accounts are stated as missing, with the due date and a note that no breach is alleged.
- *Thin history:* one year, a missing year, or a short first period are stated, and no trend is described from a single year.
- *A clean audit opinion* does not offset other warnings.

**Criteria that section 3 tests.** (1) Accurate: every figure, date, case and label matches the record. (2) Grounded: no verdicts, invented causes, outcomes or unsupported claims. (3) Complete: every warning appears. (4) Ordered: label first, fixed block order. (5) States gaps. (6) Concise: 100 to 180 words. Criteria 1 to 6 are checked by code; a second model checks what code cannot (invented claims, case roles, own advice, softened warnings, repetition, language).

## 2. What you built

**Pipeline.** For each company, code computes the per-year figures, every warning and the attention label (`facts.py`). That is rendered into a facts block (`render.py`). The language model receives only that block and writes the summary (`prompts.py`, `run.py`). The model does no arithmetic and cannot change the label. Summaries are saved to `summaries/<version>.jsonl`. Checks (`check.py`) and a judge (`judge.py`) then test each summary against the same facts; `score.py` reports pass rates.

**Provider and models.** Google Gemini on the free tier. Writer: `gemini-3.5-flash-lite`. Judge: `gemini-3.1-flash-lite`, a different model from the writer. I chose them for their request limits (500 requests a day, 250,000 tokens a minute); the larger Gemini models allow only 20 requests a day on the free tier. I tried Gemma 4 31B as a judge from a different model family, but it returned "busy" errors throughout.

**Companies.** All 50. 14 are the tuning set, used to adjust prompts, rules and checks; the other 36 were not looked at until everything was frozen, and the held-out results below come from them. The tuning set is the hard cases (winding up, petitions, missing financials, a single year, a missing year, a recent rename), so the held-out set is probably easier than the tuning set. The rules themselves were designed after I had looked at the data for all 50 companies, so the held-out set tests the prompts and checks, not the choice of rules.

**Versions in `summaries/`.**

| File | What it is |
|---|---|
| `v0-template` | Written by code alone from a template. Accurate by construction; a reference for what the checks should accept. |
| `v1-naive` | The model gets the raw record and the instruction "Summarise this company". |
| `v2-guided` | Same raw record, plus the reader, order, rules and length. The model must do its own arithmetic and decide the label. |
| `v3-facts` | Same guidance, but the model receives the computed facts and label. This is the submitted system. |

**Prompts.** Written in `summariser/prompts.py` (final wording `p4`). They state the reader, the fixed order, the rules above, and "Strongly preferred length: 100 to 180 words." Each response is cached in `responses/cache.jsonl`, keyed by model, prompt and settings.

**Rerun.** `uv run pytest -q`; `uv run python -m summariser.run v3-facts --set heldout --frozen`; `uv run python -m summariser.score`. A Gemini key goes in `.env` as `GEMINI_API_KEY`. Each summary was generated once, with default model settings.

**AI tools used.** I used Claude Code throughout: to explain the brief, to research methods and Malaysian reporting conventions (private notes kept outside the repository), to propose and implement the code, tests and checks, to review the summaries with me, and to help draft this document. I made the design decisions (reader, rules, thresholds, provider, split, evaluation plan) and reviewed the results. Gemini is the model inside the system.

## 3. How you know whether it's good

**Method.** Four layers, because no single one is enough.

1. *Code checks* on every summary for the six criteria.
2. *Checking the checker.* I planted known errors into the code-written template summaries and counted how many the checks caught, and checked that legitimate rewordings were not flagged (`summariser/planted.py`). Changed digit, thousands for millions, wrong year, rose/fell swapped, pending/settled swapped, wrong label, and invented numbers, verdicts and causes: all caught (every case). Against/brought swapped: 7 of 10; the misses have equal counts on both sides. Not caught by code: a case role swapped in words only (0 of 3) and an invented claim with no number or keyword (0 of 50). Removing any single warning was noticed every time. Rewordings such as rounded amounts and reordered bullets were never flagged.
3. *A checklist judge* (a second model) answers eight yes/no questions per summary, each needing a quote that really appears in the text. It covers what code cannot see. I checked it by planting problems into real version 3 summaries: invented claim 14/14, case role swapped 6/6, cause or verdict 14/14, advice not in the facts 14/14, softened warning 14/14, fact repeated 8/8, Malay sentence 12/12, missing-data statement removed 3/3. It therefore catches both gaps in the code checks, though some of these sample sizes are small.
4. *Reading.* I read all 14 tuning summaries and a sample of the held-out ones.

**Results on the 36 held-out companies** (95% confidence ranges in brackets; with 36 companies they are wide).

| Measure | v1 naive | v2 guided | v3 facts |
|---|---|---|---|
| All code checks pass (accurate, grounded, complete, ordered, gaps) | 0/36 (0–10%) | 11/36 (18–47%) | 36/36 (90–100%) |
| Accurate | 22/36 | 29/36 | 36/36 |
| Grounded (no verdicts or invented causes) | 9/36 | 36/36 | 36/36 |
| Complete (every warning present) | 16/36 | 30/36 | 36/36 |
| Ordered | 0/36 | 22/36 | 36/36 |
| In the preferred 100 to 180 words | 2/36 | 19/36 | 30/36 |
| Median words (all 50) | 324 | 196 | 118 |

Version 1 never follows the order because it is not told one. Version 2 fixes tone and structure but still makes arithmetic slips (for example, a percentage that is not in the record) and omits warnings. Version 3 passes every code check on all 50 companies. 

**Judge results** (share of summaries with no problem found; the judge model was often unavailable, so version 3 is judged on 29 of 50 companies: all 14 tuning and the first 15 by registration number of the 36 held-out. Version 1 is judged on all 50.)

| Judge question: summary has no... | v1 naive (50) | v3 facts (29) |
|---|---|---|
| cause, prediction or verdict | 7/50 | 29/29 |
| softened warning | 27/50 | 29/29 |
| non-English text | 41/50 | 27/29 |
| advice beyond the facts | 48/50 | 28/29 |
| wrongly described court case | 46/50 | 29/29 |
| invented claim | not comparable (see note) | 29/29 |
| missing-data statement left out | 24/50 | 29/29 |
| repeated fact | 48/50 | 16/29 |

Note: the judge compares each summary with the computed facts. Version 1 reads the raw record, which holds details the facts block leaves out, so its "invented claim" count (46 of 50) mostly measures that difference and I do not use it.

Version 1 gives verdicts or causes in 43 of 50 summaries and softens warnings in 23 of 50. Version 3 had one summary with advice beyond the facts and two with non-English text (a Malay phrase copied from the record, and the garment name "baju kurung", which is arguably acceptable). Its weak spot is repetition: the judge found a repeated fact in 13 of 29, usually the opening reason restated under finances. That is a presentation flaw, not an error, and is the main thing left to fix. Version 3 is not perfect on these items; the judge simply found few problems, and its own reliability is limited as described below.

**Failures found and fixed on the tuning set** (four prompt rounds, `p1` to `p4`):

- The opening reason was repeated as the first warning and again under finances (8 of 14). Fixed by giving the model the opening reason separately and by not repeating figures already stated as warnings.
- Code wording "1 cases were filed". Fixed in the facts.
- The model added its own advice under "What to confirm next" (3 of 14). Fixed by allowing only the code's items.
- Mixed formatting. Fixed by specifying the headings.
- Malay business descriptions copied unchanged, and EBITDA abbreviated ungrammatically ("EBITDA were"). Fixed by prompt rules.
- Two near-identical earnings warnings when earnings were negative. Merged in code.

**A failure found after freezing.** On the held-out set, one company showed "1.00 times bills due within a year, below 1" (the true value is 0.996), and "1 of 2 directors were appointed". The code checks do not detect these. I fixed the display in code (three decimals when two would round onto a threshold) and regenerated the two affected summaries. No score changed, but this is a change made after the held-out run and is disclosed here.

**Remaining known issues.** A Malay description is still copied once in a while. The model states the opening reason again under finances in about 4 of 9 summaries (13 of 29 judged). Some summaries are under 100 words because the company genuinely has little to report. The record itself has inconsistencies (for example a business described as in "Kuantan" with the state "Selangor") that the summary repeats without comment.

**Limits of this evaluation.**

- Version 3's accuracy score is partly circular: the checker and the model read the same computed facts. The facts and flags were verified separately (hand-calculated values for one company, counts per rule, edited records for rare rules), and the judge and reading are the independent checks.
- The judge is a Google model like the writer, so their blind spots may overlap. A judge from another family was not available. Judge quote checks reduce, but do not remove, false alarms.
- The judge ran on versions 1 and 3 only, and on version 3 for 29 of 50 companies, because the judge model kept returning "busy" errors on the free tier. It was not run on version 2. The version 3 judge results are therefore not a clean held-out measurement.
- Thirty-six held-out companies is a small sample, one summary per company, one run, and one person (me) reading and deciding.
- No real vetting team member has read these summaries. Whether they are actually useful is not measured here.
- The thresholds and the order of severity are my judgements.

## 4. What you'd do next, and how you'd keep improving it

**Priority order.**

1. **Test with real readers.** Put 15 to 20 summaries in front of the vetting team beside the full record. Ask which warnings they would have missed, which they did not need, and whether the label matched their own call. This is the biggest unknown and decides everything else.
2. **Calibrate the rules with credit staff.** Review the thresholds, the severity order and the label counts (5 / 32 / 13) with someone who vets suppliers daily. A label that fires for two-thirds of companies may be too cautious to be useful.
3. **Make the judge more trustworthy.** Add a judge from another model family, hand-label 30 to 50 summaries, and report agreement with the judge. Repeat runs of the writer to measure how much summaries vary.
4. **Move language checks from keywords to the judge.** Today code uses keyword lists to check grounding (verdict words, invented causes, claimed case outcomes), completeness (is each warning mentioned) and order. These are brittle: they miss rewordings and need hand-written patterns for every warning type. With access to paid models I would test the judge further (more models, more planted problems, agreement with human labels) and, once it is reliable, let it do all the language checks. Code would keep every check that involves a number, date, case reference or label, because those are exact and should never depend on a model's reading. The keyword checks would stay only as a cheap regression test.
5. **Handle record problems.** Flag inconsistencies such as city versus state, translate Malay descriptions in code, and decide how to treat accounts that are very recent or very old.
6. **Tidy the output.** Remove the remaining repetition between the opening reason and the finances, and pick a single length rule for companies with nothing to report.

**Keeping it improving in use.**

- Give readers a one-click "this was wrong or unhelpful" on each summary, and review those weekly.
- Keep the planted-error and regression tests (58 today) and run them on every change to a prompt, rule or model. Never edit a prompt without a new version label.
- Re-run the held-out companies, plus any new problem cases readers report, whenever the model or prompt changes. Add each reported failure to the tests.
- Track the label mix and summary lengths over time to catch drift.
