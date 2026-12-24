"""Read and group-split public Anthropic HH-RLHF helpful-base preference pairs."""

import gzip
import hashlib
import json
import re

import numpy as np

MARK = "\n\nAssistant:"


def extract(row):
    """Only accept pairs with an identical history and nonempty final replies."""
    c, sep_c, a = row["chosen"].rpartition(MARK)
    r, sep_r, b = row["rejected"].rpartition(MARK)
    if not sep_c or not sep_r or c.strip() != r.strip() or not a.strip() or not b.strip():
        return None
    if a.strip() == b.strip():
        return None
    return (c.strip(), a.strip(), b.strip())


def prompt_id(prompt):
    return hashlib.sha256(" ".join(prompt.lower().split()).encode()).hexdigest()


def read_pairs(path, limit, seed):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [p for line in f if (p := extract(json.loads(line))) is not None]
    rng = np.random.default_rng(seed)
    return [rows[i] for i in rng.permutation(len(rows))[:limit]]


def split_pairs(train, test):
    # All exact-normalized prompt groups belong exclusively to one split.
    test_ids = {prompt_id(x[0]) for x in test}
    train = [x for x in train if prompt_id(x[0]) not in test_ids]
    validation_ids = {prompt_id(x[0]) for x in train if int(prompt_id(x[0])[:8], 16) % 5 == 0}
    return (
        [x for x in train if prompt_id(x[0]) not in validation_ids],
        [x for x in train if prompt_id(x[0]) in validation_ids],
        test,
    )


def words(s):
    return re.findall(r"\w+", s.lower())


def group_bootstrap(values, rows, seed=99, draws=1000):
    groups = {}
    for x, v in zip(rows, values, strict=False):
        groups.setdefault(prompt_id(x[0]), []).append(v)
    sums = np.array([sum(v) for v in groups.values()])
    counts = np.array([len(v) for v in groups.values()])
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(draws):
        idx = rng.integers(0, len(sums), len(sums))
        estimates.append(sums[idx].sum() / counts[idx].sum())
    return np.quantile(estimates, [0.025, 0.975]).tolist()
