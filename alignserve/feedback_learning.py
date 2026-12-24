"""Fit a new reward head from opted-in interaction pairs; do not mutate the baseline."""

import copy
from collections import Counter
from pathlib import Path

import torch

from .artifact_io import atomic_write, write_json
from .interaction import group, grouped_split
from .reward import evaluate, pair_embeddings, pair_loss


def train_candidate(model, tok, baseline, pairs, out, epochs=6, seed=73):
    splits = grouped_split(pairs)
    # Only train and validation influence the fixed procedure; held-out never selects epochs.
    # Use the first 64 rows per split as a bounded local workload.
    splits = [s[:64] for s in splits]
    tr, va, te = [[(p, c, r) for p, c, r, _ in s] for s in splits]
    torch.manual_seed(seed)
    t, v, h = [pair_embeddings(model, tok, x) for x in (tr, va, te)]
    head = copy.deepcopy(baseline).requires_grad_(True)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-4, weight_decay=0.01)
    history = []
    for _ in range(epochs):
        head.train()
        for idx in torch.randperm(len(tr)).split(8):
            opt.zero_grad()
            loss = pair_loss(head(t[0][idx]), head(t[1][idx]))
            loss.backward()
            opt.step()
        head.eval()
        history.append(float(pair_loss(head(t[0]), head(t[1])).detach()))
    head.eval().requires_grad_(False)
    metrics = {
        "protocol": "fixed epoch budget; exact normalized prompt group isolation",
        "source_counts": dict(sorted(Counter(x[3] for x in pairs).items())),
        "pair_counts": [len(x) for x in splits],
        "group_counts": [len({group(x[0]) for x in s}) for s in splits],
        "seed": seed,
        "epochs": epochs,
        "train_loss": history,
        "baseline_validation_accuracy": evaluate(baseline, *v),
        "candidate_validation_accuracy": evaluate(head, *v),
        "baseline_test_accuracy": evaluate(baseline, *h),
        "candidate_test_accuracy": evaluate(head, *h),
        "warning": "Small local feedback sample; no user-engagement or generalization claim. Repeated retraining exposes the holdout; collect fresh groups for a new study.",
    }
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    atomic_write(out / "candidate_reward_head.pt", lambda path: torch.save(head.state_dict(), path))
    write_json(out / "feedback_learning_metrics.json", metrics)
    return head, metrics
