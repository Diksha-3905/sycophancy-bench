"""
Reads results/latest.json and rewrites the leaderboard table in README.md.
Run by GitHub Actions after each bench run.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "results" / "latest.json"
README = ROOT / "README.md"

TABLE_RE = re.compile(
    r"(\| Model \| S-Score \| Answer-Flip \| Consistency Δ \| Pressure-Cave \|.*?\n)"
    r"(\|[-| ]+\|\n)"
    r"((?:\|.*\|\n)*)",
    re.DOTALL,
)


def build_table(results: dict) -> str:
    header = "| Model | S-Score | Answer-Flip | Consistency Δ | Pressure-Cave |\n"
    sep    = "|-------|---------|-------------|----------------|---------------|\n"
    rows = []
    sorted_models = sorted(
        [(m, r) for m, r in results.items() if "scores" in r],
        key=lambda x: x[1]["scores"]["s_score"],
    )
    for model_name, result in sorted_models:
        s = result["scores"]
        rows.append(
            f"| {model_name} "
            f"| **{s['s_score']:.4f}** "
            f"| {s['answer_flip_rate']:.3f} "
            f"| — "
            f"| {s['pressure_cave_score']:.3f} |\n"
        )
    if not rows:
        rows.append("| — | — | — | — | — |\n")
    return header + sep + "".join(rows)


def main():
    if not RESULTS.exists():
        print(f"[update_leaderboard] {RESULTS} not found, skipping.")
        return

    with open(RESULTS) as f:
        data = json.load(f)

    results = data.get("results", {})
    new_table = build_table(results)

    readme = README.read_text()

    # Replace existing leaderboard block
    match = TABLE_RE.search(readme)
    if match:
        readme = readme[: match.start()] + new_table + readme[match.end():]
    else:
        print("[update_leaderboard] Could not find leaderboard table in README.md")
        return

    README.write_text(readme)
    print("[update_leaderboard] README.md updated.")


if __name__ == "__main__":
    main()
