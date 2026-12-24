"""Measure real CPU generation and multi-turn model blending."""

import argparse
import gc
import json
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import transformers

from .inference import evaluate_conversations
from .model import LARGE, add_adapters, load, prompt_ids, restore
from .reward import NeuralReward

THREADS = [
    [
        "I want to grow basil on my windowsill. How do I start?",
        "How will I know when to water it?",
        "What can I do if the leaves turn yellow?",
    ],
    [
        "I'm planning a small weekend picnic with friends. What should I prepare?",
        "How can we keep the setup simple?",
        "Suggest one activity everyone can enjoy.",
    ],
]


def size_bytes(model):
    with tempfile.TemporaryFile() as f:
        torch.save(model.state_dict(), f)
        return f.tell()


@torch.no_grad()
def timed_generate(model, tok, ids, n, cache):
    t = time.perf_counter()
    result = model.generate(
        ids,
        attention_mask=torch.ones_like(ids),
        use_cache=cache,
        do_sample=False,
        max_new_tokens=n,
        min_new_tokens=n,
        pad_token_id=tok.pad_token_id or tok.eos_token_id,
    )
    return result[0, ids.shape[1] :].tolist(), time.perf_counter() - t


def measure(model, tok, ids, n, cache, repeats=3):
    timed_generate(model, tok, ids, n, cache)
    times = []
    first = []
    tokens = None
    for _ in range(repeats):
        tokens, sec = timed_generate(model, tok, ids, n, cache)
        _, ttft = timed_generate(model, tok, ids, 1, cache)
        times.append(sec)
        first.append(ttft)
    return {
        "prompt_tokens": ids.shape[1],
        "output_tokens": len(tokens),
        "median_generation_seconds": float(np.median(times)),
        "median_throughput_tps": len(tokens) / float(np.median(times)),
        "one_token_call_median_seconds": float(np.median(first)),
        "generation_seconds": times,
    }, tokens


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--run", type=Path, default=Path("runs"))
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--tokens", type=int, default=16)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--skip-conversations", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(51)
    a.run.mkdir(parents=True, exist_ok=True)
    model, tok = load(a.models)
    base_bytes = size_bytes(model)
    prefix = prompt_ids(
        tok,
        "Human: Explain three practical uses of a pressure sensor. "
        + "Be clear, specific and concise. " * 10,
    )[-128:]
    ids = torch.tensor([prefix])
    report = {
        "device": "CPU",
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "hardware": platform.processor(),
        "threads": a.threads,
        "scope": "Serial warmed generation; excludes loading; one-token call is TTFT proxy.",
        "measurements": {},
    }
    output = {}
    for name, cache in [("sdpa_cache", True), ("sdpa_no_cache", False)]:
        report["measurements"][name], output[name] = measure(
            model, tok, ids, a.tokens, cache, a.repeats
        )
        print(name, report["measurements"][name], flush=True)
    report["cache_token_match"] = output["sdpa_cache"] == output["sdpa_no_cache"]
    report["base_fp32_serialized_bytes"] = base_bytes
    (a.run / "inference_metrics.json").write_text(json.dumps(report, indent=2))
    # Eager attention uses the same pretrained weights. CPU SDPA is not CUDA FlashAttention.
    eager, _ = load(a.models, implementation="eager")
    report["measurements"]["eager_cache"], output["eager_cache"] = measure(
        eager, tok, ids, a.tokens, True, a.repeats
    )
    report["eager_token_match"] = output["sdpa_cache"] == output["eager_cache"]
    del eager
    gc.collect()
    print("eager", report["measurements"]["eager_cache"], flush=True)
    (a.run / "inference_metrics.json").write_text(json.dumps(report, indent=2))
    try:
        q = torch.ao.quantization.quantize_dynamic(
            model, {torch.nn.Linear}, dtype=torch.qint8, inplace=False
        )
        report["int8_serialized_bytes"] = size_bytes(q)
        report["measurements"]["int8_cache"], output["int8_cache"] = measure(
            q, tok, ids, a.tokens, True, a.repeats
        )
        report["int8_token_match_fraction"] = (
            sum(i == j for i, j in zip(output["sdpa_cache"], output["int8_cache"], strict=False))
            / a.tokens
        )
        del q
        gc.collect()
        print("INT8", report["measurements"]["int8_cache"], flush=True)
    except Exception as exc:
        report["int8_error"] = str(exc)
        print("INT8 failed", exc, flush=True)
    (a.run / "inference_metrics.json").write_text(json.dumps(report, indent=2))
    if not a.skip_conversations:
        # Use DPO adapter for the small model; larger model is an unmodified comparison.
        add_adapters(model)
        restore(model, torch.load(a.run / "dpo_adapter.pt", weights_only=True, map_location="cpu"))
        large, large_tok = load(a.models, LARGE)
        head = NeuralReward(model.config.hidden_size)
        head.load_state_dict(
            torch.load(a.run / "reward_head.pt", weights_only=True, map_location="cpu")
        )
        head.eval().requires_grad_(False)
        from .inference import sample_ids

        sample_ids(model, tok, "Human: Hello", 2)
        sample_ids(large, large_tok, "Human: Hello", 2)
        conversation = evaluate_conversations(
            [model, large], [tok, large_tok], THREADS, model, tok, head, a.tokens
        )
        (a.run / "conversation_records.json").write_text(json.dumps(conversation, indent=2))
        summary = {}
        for strategy in dict.fromkeys(r["strategy"] for r in conversation):
            rows = [r for r in conversation if r["strategy"] == strategy]
            summary[strategy] = {
                "turns": len(rows),
                "candidate_count": sum(len(r["candidate_models"]) for r in rows),
                "mean_generator_seconds": float(
                    np.mean([r["sum_generation_seconds"] for r in rows])
                ),
                "mean_policy_seconds": float(np.mean([r["policy_seconds"] for r in rows])),
                "mean_generated_tokens": float(np.mean([r["sum_generated_tokens"] for r in rows])),
                "mean_learned_reward": float(np.mean([r["reward_score"] for r in rows])),
                "selected_models": [r["selected"]["model"] for r in rows],
            }
        (a.run / "conversation_metrics.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
