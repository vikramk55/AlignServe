import argparse
from pathlib import Path

from alignserve.feedback import FeedbackStore

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--db", type=Path, default=Path("runs/feedback.sqlite"))
    p.add_argument("--output", type=Path, default=Path("runs/opt_in_preferences.jsonl"))
    a = p.parse_args()
    FeedbackStore(a.db).export_pairs(a.output)
