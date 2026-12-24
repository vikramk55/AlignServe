"""Export independent, blinded conversational review worksheet."""

import argparse
import csv
import json
import random
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, default=Path("runs"))
    a = p.parse_args()
    rows = json.loads((a.run / "conversation_records.json").read_text())
    indexed = {(r["strategy"], r["thread"], r["turn"]): r for r in rows}
    rng = random.Random(59)
    sheet = []
    key = []
    for baseline, target in [
        ("small", "blend"),
        ("large", "blend"),
        ("small", "adaptive"),
        ("small", "reject"),
    ]:
        for (s, thread, turn), base in indexed.items():
            if s != baseline:
                continue
            candidate = indexed[target, thread, turn]
            # Compare full context+response rather than stripping differing history.
            a1 = {"history": base["prompt"], "response": base["selected"]["text"]}
            b1 = {"history": candidate["prompt"], "response": candidate["selected"]["text"]}
            options = [a1, b1]
            swap = rng.choice([False, True])
            if swap:
                options.reverse()
            i = len(sheet)
            sheet.append(
                {
                    "id": i,
                    "history_A": options[0]["history"],
                    "response_A": options[0]["response"],
                    "history_B": options[1]["history"],
                    "response_B": options[1]["response"],
                    "winner_A_B_TIE": "",
                    "reason": "",
                }
            )
            key.append(
                {
                    "id": i,
                    "target": target,
                    "baseline": baseline,
                    "target_side": "A" if swap else "B",
                }
            )
    for filename, data in [("blind_review.csv", sheet), ("review_key.csv", key)]:
        with (a.run / filename).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0]))
            w.writeheader()
            w.writerows(data)


if __name__ == "__main__":
    main()
