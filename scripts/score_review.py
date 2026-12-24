"""Analyze explicitly completed blinded review CSV; no synthetic ratings."""

import argparse
import csv
import json
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=Path("runs"))
    a = p.parse_args()
    with (a.run / "blind_review.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with (a.run / "review_key.csv").open(encoding="utf-8") as f:
        key = {r["id"]: r for r in csv.DictReader(f)}
    if len(rows) != len(key) or {r["id"] for r in rows} != set(key):
        raise ValueError("review ID mismatch")
    result = {}
    for row in rows:
        vote = row["winner_A_B_TIE"].strip().upper()
        if vote not in ("A", "B", "TIE"):
            raise ValueError("Complete all review rows with A, B or TIE")
        k = key[row["id"]]
        counts = result.setdefault(
            k["target"] + "_vs_" + k["baseline"], {"win": 0, "loss": 0, "tie": 0}
        )
        counts["tie" if vote == "TIE" else "win" if vote == k["target_side"] else "loss"] += 1
    for counts in result.values():
        counts["descriptive_win_rate_with_half_ties"] = (counts["win"] + 0.5 * counts["tie"]) / sum(
            counts.values()
        )
    (a.run / "blind_review_metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
