"""Actual local model generation, per-request timing and multi-turn strategies."""

import time
from dataclasses import dataclass

import torch

from .model import prompt_ids


@torch.no_grad()
def sample_ids(model, tok, prompt, max_tokens=24, sample=False, cache=True):
    prefix = prompt_ids(tok, prompt)[-256:]
    inp = torch.tensor([prefix])
    generated = model.generate(
        inp,
        attention_mask=torch.ones_like(inp),
        max_new_tokens=max_tokens,
        do_sample=sample,
        use_cache=cache,
        pad_token_id=tok.pad_token_id or tok.eos_token_id,
        **({"temperature": 1.0, "top_p": 1.0, "top_k": 0} if sample else {}),
    )[0].tolist()
    return generated, len(prefix), tok.decode(generated[len(prefix) :], skip_special_tokens=True)


@dataclass
class Reply:
    model: str
    text: str
    tokens: int
    seconds: float


def generate(model, tok, name, prompt, n=24, *, sample=False):
    t = time.perf_counter()
    ids, prefix, text = sample_ids(model, tok, prompt, n, sample=sample)
    return Reply(name, text, len(ids) - prefix, time.perf_counter() - t)


def turn_history(history, user):
    return history + "\n\nHuman: " + user


def select_turn(strategy, turn):
    if strategy == "small":
        return 0
    if strategy == "large":
        return 1
    if strategy == "blend":
        return turn % 2
    raise ValueError("unknown strategy")


def evaluate_conversations(
    models,
    tokens,
    threads,
    reward_model,
    reward_tok,
    head,
    max_tokens=24,
    threshold=0.0,
    strategies=("small", "large", "blend", "adaptive", "reject"),
):
    from .live_policy import respond

    results = []
    for strategy in strategies:
        for tid, users in enumerate(threads):
            history = ""
            for turn, user in enumerate(users):
                prompt = turn_history(history, user)
                result = respond(
                    models,
                    tokens,
                    head,
                    prompt,
                    strategy,
                    turn,
                    max_tokens,
                    threshold,
                    reward_model=reward_model,
                    reward_tok=reward_tok,
                )
                reply = result["selected"]
                history = prompt + "\n\nAssistant: " + reply["text"]
                attempts = result["attempts"]
                results.append(
                    {
                        "strategy": strategy,
                        "thread": tid,
                        "turn": turn,
                        "selected": reply,
                        "candidate_models": [a["model"] for a in attempts],
                        "sum_generation_seconds": sum(a["seconds"] for a in attempts),
                        "policy_seconds": result["policy_seconds"],
                        "sum_generated_tokens": result["generated_tokens"],
                        "reward_score": attempts[result["selected_index"]]["reward"],
                        "prompt": prompt,
                    }
                )
            print("Conversation", strategy, tid, flush=True)
    return results
