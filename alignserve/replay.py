"""Replay existing public human preferences through the feedback loop, separately from live votes."""

import argparse
import json
from pathlib import Path

import torch

from .data import prompt_id, read_pairs, split_pairs
from .feedback_learning import train_candidate
from .integrity import verify_artifacts
from .interaction import InteractionStore
from .model import add_adapters, load, restore
from .reward import NeuralReward

ROOT = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, default=ROOT / "models")
    p.add_argument("--data", type=Path, default=ROOT / ".cache")
    p.add_argument("--out", type=Path, default=ROOT / "replay_runs")
    p.add_argument("--groups", type=int, default=16)
    p.add_argument("--threads", type=int, default=4)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)
    store = InteractionStore(a.out / "public_replay.sqlite")
    train, val, test = split_pairs(
        read_pairs(a.data / "train.jsonl.gz", 3000, 31),
        read_pairs(a.data / "test.jsonl.gz", 2000, 32),
    )
    # Exclude the original reward and policy pilot training range, validation and test groups.
    excluded = {prompt_id(x[0]) for x in train[:200] + val + test}
    chosen = []
    for x in train[200:]:
        key = prompt_id(x[0])
        if key in excluded:
            continue
        if x[1].strip() == x[2].strip():
            continue
        excluded.add(key)
        chosen.append(x)
        if len(chosen) == a.groups:
            break
    if len(chosen) < a.groups:
        raise ValueError("Not enough distinct replay groups")
    # A fresh replay database is required to avoid mixing sessions or changing inference about holdouts.
    if store.stats()["consented_comparisons"]:
        raise ValueError("Use a new --out folder for an independent replay run.")
    for i, (p, c, r) in enumerate(chosen):
        cid = f"public-replay-{i:04d}"
        assert store.record(cid, p, c, r, "public_preference_replay", True)
        assert store.vote(cid, "A", True)
    verify_artifacts(ROOT / "artifacts", ("dpo_adapter.pt", "reward_head.pt"))
    model, tok = load(a.models)
    add_adapters(model)
    restore(
        model, torch.load(ROOT / "artifacts/dpo_adapter.pt", weights_only=True, map_location="cpu")
    )
    head = NeuralReward(model.config.hidden_size)
    head.load_state_dict(
        torch.load(ROOT / "artifacts/reward_head.pt", weights_only=True, map_location="cpu")
    )
    head.eval().requires_grad_(False)
    _, metrics = train_candidate(model, tok, head, store.pairs(), a.out)
    metrics["study"] = (
        "Public human preference replay; not collected interaction telemetry, not live users."
    )
    (a.out / "feedback_learning_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
