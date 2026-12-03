"""Run a version over a set of companies and save the summaries.

    uv run python -m summariser.run v3-facts --set tuning
    uv run python -m summariser.run v3-facts --set heldout --frozen    # only after prompts, rules and checks are frozen

Summaries go to summaries/<version>.jsonl (merged by registration number); every model response is cached.
"""

import argparse
import json
from pathlib import Path

from app.main import SUMMARIES, load_companies
from summariser.llm import DEFAULT_MODEL, Gemini, QuotaExhaustedError, TransientError
from summariser.prompts import PROMPT_VERSION, VERSIONS, system_prompt, user_prompt
from summariser.splits import TUNING


def read_rows(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return {row["registrationNumber"]: row["summary"] for row in rows}


def write_rows(path: Path, rows: dict[str, str]) -> None:
    lines = (json.dumps({"registrationNumber": k, "summary": v}, ensure_ascii=False) for k, v in sorted(rows.items()))
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")


def select(which: str, frozen: bool) -> list[str]:
    ids = [c.registration_number for c in load_companies()]
    if which == "tuning":
        return [i for i in ids if i in TUNING]
    if not frozen:
        raise SystemExit(
            "Held-out companies (and 'all') are only run with --frozen, after prompts, rules and checks are frozen."
        )
    return [i for i in ids if i not in TUNING] if which == "heldout" else ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("version", choices=VERSIONS)
    parser.add_argument("--set", dest="which", choices=("tuning", "heldout", "all"), default="tuning")
    parser.add_argument(
        "--frozen", action="store_true", help="confirm prompts, rules and checks are frozen (needed for heldout/all)"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, default=None, help="only the first N companies of the set")
    parser.add_argument("--max-requests", type=int, default=300)
    args = parser.parse_args()

    ids = select(args.which, args.frozen)[: args.limit]
    companies = {c.registration_number: c for c in load_companies()}
    model = Gemini(args.model, max_requests=args.max_requests)
    path = SUMMARIES / f"{args.version}.jsonl"
    rows = read_rows(path)
    done = 0
    try:
        for registration_number in ids:
            company = companies[registration_number]
            reply = model.generate(
                user_prompt(args.version, company),
                system=system_prompt(args.version),
                tag=f"{PROMPT_VERSION}/{args.version}/{registration_number}",
            )
            rows[registration_number] = reply.text.strip()
            write_rows(path, rows)
            done += 1
            print(f"{registration_number} {'cached' if reply.cached else 'new'} {len(reply.text.split())} words")
    except (QuotaExhaustedError, TransientError) as error:
        print(f"Stopped: {error}. Progress is saved; run the same command again to continue.")
    print(f"{done}/{len(ids)} companies done; {model.requests_made} requests this run; summaries in {path}")


if __name__ == "__main__":
    main()
