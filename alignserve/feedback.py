"""Opt-in local preference collection; no logging of text without consent."""

import hashlib
import json
from pathlib import Path

from .sqlite_store import connect


def arm(session_id):
    return ("small", "blend")[int(hashlib.sha256(session_id.encode()).hexdigest(), 16) % 2]


class FeedbackStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS comparisons(
                comparison_id TEXT PRIMARY KEY, prompt TEXT NOT NULL, response_a TEXT NOT NULL,
                response_b TEXT NOT NULL, winner TEXT CHECK(winner IN ('A','B','TIE')),
                arm TEXT NOT NULL)""")

    def connect(self):
        return connect(self.path)

    def record(self, cid, prompt, a, b, assignment, consent):
        if not consent:
            return False
        with self.connect() as db:
            db.execute(
                "INSERT INTO comparisons VALUES(?,?,?,?,NULL,?)", (cid, prompt, a, b, assignment)
            )
        return True

    def vote(self, cid, winner, consent):
        if not consent:
            return False
        if winner not in ("A", "B", "TIE"):
            raise ValueError("invalid preference")
        with self.connect() as db:
            cur = db.execute(
                "UPDATE comparisons SET winner=? WHERE comparison_id=? AND winner IS NULL",
                (winner, cid),
            )
            return cur.rowcount == 1

    def export_pairs(self, destination):
        with self.connect() as db:
            rows = db.execute(
                "SELECT comparison_id,prompt,response_a,response_b,winner FROM comparisons WHERE winner IN ('A','B')"
            )
            with open(destination, "w", encoding="utf-8") as f:
                for cid, p, a, b, w in rows:
                    chosen, rejected = (a, b) if w == "A" else (b, a)
                    # Explicit opt-in preference label, not inferred from silence.
                    f.write(
                        json.dumps(
                            {
                                "comparison_id": cid,
                                "chosen": p + "\n\nAssistant: " + chosen,
                                "rejected": p + "\n\nAssistant: " + rejected,
                            }
                        )
                        + "\n"
                    )
