"""Version 0: summaries written by code alone. Run with `uv run python -m summariser.baseline`."""

import json
from pathlib import Path

from app.main import SUMMARIES, load_companies
from summariser.render import template_summary

VERSION = "v0-template"


def write_template_summaries(directory: Path = SUMMARIES) -> Path:
    path = directory / f"{VERSION}.jsonl"
    rows = [{"registrationNumber": c.registration_number, "summary": template_summary(c)} for c in load_companies()]
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


if __name__ == "__main__":
    print(f"Wrote {write_template_summaries()}")
