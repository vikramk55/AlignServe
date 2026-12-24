"""Consent-based feedback journal and deterministic prompt-group splits."""

import hashlib
from collections import Counter
from pathlib import Path

from .sqlite_store import connect


class InteractionStore:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS interactions(
                id TEXT PRIMARY KEY, prompt TEXT NOT NULL, a TEXT NOT NULL,b TEXT NOT NULL,
                source TEXT NOT NULL, vote TEXT CHECK(vote IN ('A','B','TIE')))""")

    def connect(self):
        return connect(self.path)

    def record(self, cid, prompt, a, b, source, consent):
        if not consent:
            return False
        if source not in ("blind_pair", "retry_choice", "public_preference_replay"):
            raise ValueError("unknown signal source")
        if not a.strip() or not b.strip() or a.strip() == b.strip():
            return False  # no meaningful difference to train on
        with self.connect() as db:
            db.execute(
                "INSERT INTO interactions VALUES(?,?,?,?,?,NULL)", (cid, prompt, a, b, source)
            )
        return True

    def vote(self, cid, winner, consent):
        if not consent:
            return False
        if winner not in ("A", "B", "TIE"):
            raise ValueError("invalid vote")
        with self.connect() as db:
            return (
                db.execute(
                    "UPDATE interactions SET vote=? WHERE id=? AND vote IS NULL", (winner, cid)
                ).rowcount
                == 1
            )

    def pairs(self):
        with self.connect() as db:
            rows = db.execute(
                "SELECT prompt,a,b,vote,source FROM interactions WHERE vote IN ('A','B') ORDER BY id"
            )
            return [(p, a, b, s) if v == "A" else (p, b, a, s) for p, a, b, v, s in rows]

    def stats(self):
        # One consistent read snapshot. Only retrieve prompt keys and sources, not reply text.
        with self.connect() as db:
            db.execute("BEGIN")
            total, voted = db.execute("SELECT COUNT(*), COUNT(vote) FROM interactions").fetchone()
            groups = set()
            sources = Counter()
            for prompt, source in db.execute(
                "SELECT prompt, source FROM interactions WHERE vote IN ('A','B')"
            ):
                groups.add(group(prompt))
                sources[source] += 1
        return {
            "consented_comparisons": total,
            "votes": voted,
            "usable_pairs": sum(sources.values()),
            "unique_prompt_groups": len(groups),
            "source_counts": dict(sorted(sources.items())),
        }


def group(prompt):
    return hashlib.sha256(" ".join(prompt.casefold().split()).encode()).hexdigest()


def grouped_split(pairs, min_groups=12):
    groups = sorted({group(x[0]) for x in pairs})
    if len(groups) < min_groups:
        raise ValueError(
            f"Collect at least {min_groups} distinct prompt histories; currently {len(groups)}."
        )
    n = len(groups)
    val = max(2, n // 5)
    test = max(2, n // 5)
    which = {g: 0 if i < n - val - test else 1 if i < n - test else 2 for i, g in enumerate(groups)}
    splits = [[], [], []]
    for p, c, r, s in pairs:
        splits[which[group(p)]].append((p, c, r, s))
    return splits
