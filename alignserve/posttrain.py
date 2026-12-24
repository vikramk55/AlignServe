"""SFT, DPO from fixed SFT reference, and KL-regularized REINFORCE."""

import torch
from torch.nn import functional as F

from .model import (
    adapter_parameters,
    adapter_state,
    add_adapters,
    encode_pair,
    logps,
    pack,
    restore,
)


def dpo_loss(pc, pr, rc, rr, beta=0.2):
    return -F.logsigmoid(beta * ((pc - pr) - (rc - rr))).mean()


@torch.no_grad()
def eval_pairs(model, tok, rows):
    margins = []
    for start in range(0, len(rows), 4):
        chunk = rows[start : start + 4]
        a = pack([encode_pair(tok, p, c) for p, c, r in chunk], tok)
        b = pack([encode_pair(tok, p, r) for p, c, r in chunk], tok)
        x, n = logps(model, a)
        y, m = logps(model, b)
        margins.extend((x / n - y / m).tolist())
    return {
        "mean_normalized_margin": sum(margins) / len(margins),
        "normalized_preference_accuracy": sum((v > 0) + 0.5 * (v == 0) for v in margins)
        / len(margins),
    }


def train(model, tok, train_rows, test_rows, sft_steps=16, dpo_steps=12, seed=31):
    torch.manual_seed(seed)
    add_adapters(model)
    stages = {"base": eval_pairs(model, tok, test_rows)}
    sft_losses = []
    dpo_losses = []
    opt = torch.optim.AdamW(adapter_parameters(model), lr=8e-4)
    for i in range(sft_steps):
        p, c, r = train_rows[i]
        batch = pack([encode_pair(tok, p, c)], tok)
        opt.zero_grad()
        lp, n = logps(model, batch)
        loss = -(lp / n).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter_parameters(model), 1.0)
        opt.step()
        sft_losses.append(float(loss.detach()))
        if (i + 1) % 4 == 0:
            print("SFT", i + 1, sft_losses[-1], flush=True)
    stages["sft"] = eval_pairs(model, tok, test_rows)
    reference = adapter_state(model)
    ref_scores = []
    dpo_rows = train_rows[sft_steps : sft_steps + dpo_steps]
    with torch.no_grad():
        for p, c, r in dpo_rows:
            pair = pack([encode_pair(tok, p, c), encode_pair(tok, p, r)], tok)
            ref_scores.append((pair, logps(model, pair)[0]))
    opt = torch.optim.AdamW(adapter_parameters(model), lr=4e-4)
    for i, (batch, ref) in enumerate(ref_scores):
        opt.zero_grad()
        lp, _ = logps(model, batch)
        loss = dpo_loss(lp[0], lp[1], ref[0], ref[1])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter_parameters(model), 1.0)
        opt.step()
        dpo_losses.append(float(loss.detach()))
        if (i + 1) % 4 == 0:
            print("DPO", i + 1, dpo_losses[-1], flush=True)
    stages["dpo"] = eval_pairs(model, tok, test_rows)
    return reference, {
        "sft_steps": sft_steps,
        "dpo_steps": dpo_steps,
        "stage_metrics": stages,
        "sft_loss": sft_losses,
        "dpo_loss": dpo_losses,
        "trainable_parameters": sum(p.numel() for p in adapter_parameters(model)),
        "total_parameters": sum(p.numel() for p in model.parameters()),
    }


def reinforce_loss(logp, reference_logp, reward, beta=0.02):
    # On-policy score-function estimator of E[R - beta * KL(pi||ref)].
    # The sampled full-sequence log ratio estimates KL; detach baseline/advantage.
    advantage = reward - beta * (logp.detach() - reference_logp.detach())
    advantage = advantage - advantage.mean()
    return -(advantage.detach() * logp).mean()


def rl_step(model, tok, head, reference, prompt, num_samples=2, max_tokens=16, beta=0.02):
    from .inference import sample_ids
    from .reward import score

    generated = [sample_ids(model, tok, prompt, max_tokens, True) for _ in range(num_samples)]
    batch = pack([(ids, prefix) for ids, prefix, text in generated], tok)
    reward = torch.tensor(score(model, tok, head, prompt, [text for _, _, text in generated]))
    current = adapter_state(model)
    restore(model, reference)
    try:
        with torch.no_grad():
            ref = logps(model, batch)[0]
    finally:
        restore(model, current)
    logp, _ = logps(model, batch)
    loss = reinforce_loss(logp, ref, reward, beta)
    return loss, {
        "reward_mean": float(reward.mean()),
        "reward_std": float(reward.std(unbiased=False)),
        "sampled_log_ratio_mean": float((logp.detach() - ref).mean()),
        "loss": float(loss.detach()),
    }
