"""Separate fresh-conversation pilot with validation-calibrated threshold."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .inference import evaluate_conversations, generate, sample_ids, turn_history
from .model import LARGE, add_adapters, load, restore
from .reward import NeuralReward, score

VALIDATION = [
    "How can I keep a notebook organized?",
    "Explain one way to save water at home.",
    "What are two ways to prepare for a spoken presentation?",
    "Give a simple recipe idea using beans.",
]
TEST = [
    ["Help me choose a low-maintenance indoor hobby.", "Suggest a small first step."],
    ["How should I plan a short nature walk?", "What should I take with me?"],
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--run", type=Path, default=Path("runs"))
    parser.add_argument("--threads", type=int, default=4)
    a = parser.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(53)
    small, tok = load(a.models)
    add_adapters(small)
    restore(small, torch.load(a.run / "dpo_adapter.pt", weights_only=True, map_location="cpu"))
    large, lt = load(a.models, LARGE)
    head = NeuralReward(small.config.hidden_size)
    head.load_state_dict(
        torch.load(a.run / "reward_head.pt", weights_only=True, map_location="cpu")
    )
    head.eval().requires_grad_(False)
    sample_ids(small, tok, "Human: Hello", 2)
    sample_ids(large, lt, "Human: Hello", 2)
    validation = []
    for user in VALIDATION:
        prompt = turn_history("", user)
        reply = generate(small, tok, "135M", prompt, 12)
        validation.append(score(small, tok, head, prompt, [reply.text])[0])
    threshold = float(np.median(validation))
    rows = evaluate_conversations(
        [small, large],
        [tok, lt],
        TEST,
        small,
        tok,
        head,
        12,
        threshold,
        ("small", "adaptive", "reject"),
    )

    def summary(rows):
        out = {}
        for s in dict.fromkeys(x["strategy"] for x in rows):
            v = [x for x in rows if x["strategy"] == s]
            out[s] = {
                "turns": len(v),
                "escalation_or_retry_turns": sum(len(r["candidate_models"]) > 1 for r in v),
                "candidate_count": sum(len(r["candidate_models"]) for r in v),
                "mean_policy_seconds": float(np.mean([r["policy_seconds"] for r in v])),
                "mean_reward": float(np.mean([r["reward_score"] for r in v])),
                "selected_models": [r["selected"]["model"] for r in v],
            }
        return out

    # Controlled forced-branch smoke test, deliberately not a performance result.
    forced = evaluate_conversations(
        [small, large],
        [tok, lt],
        [["Explain one benefit of a daily journal."]],
        small,
        tok,
        head,
        12,
        float("inf"),
        ("adaptive", "reject"),
    )
    assert all(len(r["candidate_models"]) == 2 for r in forced)
    result = {
        "calibration_scores": validation,
        "threshold": threshold,
        "calibration_rule": "median of 4 separate prompts",
        "scope": "Exploratory new-prompt run after zero-threshold failure; no independent quality ratings.",
        "policies": summary(rows),
        "forced_branch_smoke": summary(forced),
    }
    (a.run / "routing_metrics.json").write_text(json.dumps(result, indent=2))
    (a.run / "routing_records.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
