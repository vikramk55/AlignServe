"""Execute reproducible CPU neural reward and policy post-training experiments."""

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
import transformers

from .data import group_bootstrap, read_pairs, split_pairs, words
from .model import adapter_parameters, adapter_state, load
from .posttrain import eval_pairs, rl_step, train
from .reward import fit


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--data", type=Path, default=Path(".cache"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--train", type=int, default=128)
    p.add_argument("--val", type=int, default=32)
    p.add_argument("--test", type=int, default=64)
    p.add_argument("--sft-steps", type=int, default=16)
    p.add_argument("--dpo-steps", type=int, default=12)
    p.add_argument("--rl-steps", type=int, default=4)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seed", type=int, default=31)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    a.out.mkdir(parents=True, exist_ok=True)
    train_rows, val_rows, test_rows = split_pairs(
        read_pairs(a.data / "train.jsonl.gz", 3000, a.seed),
        read_pairs(a.data / "test.jsonl.gz", 2000, a.seed + 1),
    )
    tr, va, te = train_rows[: a.train], val_rows[: a.val], test_rows[: a.test]
    if min(len(tr), len(va), len(te)) < 1:
        raise ValueError("empty split")
    model, tok = load(a.models)
    print("Loaded 135M pretrained language model", flush=True)
    start = time.perf_counter()
    head, reward = fit(model, tok, tr, va, te, a.seed)
    match = np.array(reward.pop("individual_correctness"))
    length = np.array(
        [(len(words(c)) > len(words(r))) + 0.5 * (len(words(c)) == len(words(r))) for _, c, r in te]
    )
    reward["length_accuracy"] = float(length.mean())
    reward["heldout_ci95"] = group_bootstrap(match, te)
    reward["delta_vs_length_ci95"] = group_bootstrap(match - length, te)
    torch.save(head.state_dict(), a.out / "reward_head.pt")
    info = {
        "seed": a.seed,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "device": "CPU",
        "threads": a.threads,
        "dataset": "Anthropic HH-RLHF helpful-base",
        "train_sha256": hashlib.sha256((a.data / "train.jsonl.gz").read_bytes()).hexdigest(),
        "test_sha256": hashlib.sha256((a.data / "test.jsonl.gz").read_bytes()).hexdigest(),
        "model_revision": (a.models / "SmolLM2-135M-Instruct" / "revision.txt").read_text().strip(),
        "reward": reward,
    }
    (a.out / "training_metrics.json").write_text(json.dumps(info, indent=2))
    print(
        "Reward result", reward["heldout_accuracy"], "length", reward["length_accuracy"], flush=True
    )
    # Use separate training prompts: the reward head was fitted on tr only.
    policy_train = train_rows[a.train : a.train + a.sft_steps + a.dpo_steps + a.rl_steps]
    if len(policy_train) < a.sft_steps + a.dpo_steps + a.rl_steps:
        raise ValueError("too few training pairs")
    evaluation = te[: min(24, len(te))]
    reference, post = train(model, tok, policy_train, evaluation, a.sft_steps, a.dpo_steps, a.seed)
    torch.save(reference, a.out / "sft_adapter.pt")
    torch.save(adapter_state(model), a.out / "dpo_adapter.pt")
    info["posttraining"] = post
    (a.out / "training_metrics.json").write_text(json.dumps(info, indent=2))
    opt = torch.optim.AdamW(adapter_parameters(model), lr=2e-4)
    rl = []
    for prompt, _, _ in policy_train[a.sft_steps + a.dpo_steps :]:
        opt.zero_grad()
        loss, detail = rl_step(model, tok, head, reference, prompt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter_parameters(model), 1.0)
        opt.step()
        rl.append(detail)
        print("RL", len(rl), detail, flush=True)
    post["rl_updates"] = rl
    post["stage_metrics"]["reward_rl"] = eval_pairs(model, tok, evaluation)
    post["rl_steps"] = len(rl)
    torch.save(adapter_state(model), a.out / "rl_adapter.pt")
    info["eval_pairs_posttraining"] = len(evaluation)
    info["elapsed_seconds"] = time.perf_counter() - start
    (a.out / "training_metrics.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()
