"""Shared real inference selection path used by local workbench."""

import time
from dataclasses import asdict

from .inference import generate, select_turn
from .reward import score


def respond(
    models,
    toks,
    head,
    prompt,
    strategy,
    turn,
    max_tokens,
    threshold,
    *,
    reward_model=None,
    reward_tok=None,
):
    if strategy in ("large", "blend", "adaptive") and len(models) < 2:
        raise ValueError("This strategy requires full profile (360M model).")
    start = time.perf_counter()
    attempts = []
    reward_model = models[0] if reward_model is None else reward_model
    reward_tok = toks[0] if reward_tok is None else reward_tok

    def gen(i, sample=False):
        name = "135M sampled" if sample else ("135M", "360M")[i]
        return generate(models[i], toks[i], name, prompt, max_tokens, sample=sample)

    if strategy in ("adaptive", "reject"):
        attempts.append(gen(0))
        scores = score(reward_model, reward_tok, head, prompt, [attempts[0].text])
        if scores[0] < threshold:
            attempts.append(gen(1) if strategy == "adaptive" else gen(0, True))
            scores = score(reward_model, reward_tok, head, prompt, [a.text for a in attempts])
    else:
        i = select_turn(strategy, turn)
        attempts.append(gen(i))
        scores = score(reward_model, reward_tok, head, prompt, [attempts[0].text])
    win = max(range(len(attempts)), key=lambda i: scores[i])
    return {
        "selected": asdict(attempts[win]),
        "selected_index": win,
        "attempts": [{**asdict(a), "reward": s} for a, s in zip(attempts, scores, strict=False)],
        "generated_tokens": sum(a.tokens for a in attempts),
        "policy_seconds": time.perf_counter() - start,
        "threshold": threshold,
    }
