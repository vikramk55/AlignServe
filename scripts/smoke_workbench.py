"""Functional HTTP smoke checks against a running local workbench.

No consent is sent and no comparison text is saved; forced thresholds exercise branches,
not optimized policy performance. All generated responses and timings come from live models.
"""

import argparse
import json
from urllib.request import Request, urlopen


def request(base, path, payload=None):
    if payload is None:
        req = Request(base + path)
    else:
        req = Request(
            base + path,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
    with urlopen(req, timeout=300) as response:
        return json.load(response)


def run(base, tokens):
    state = request(base, "/status")
    print("Loaded models:", state["models"], "| Profile:", state["profile"], flush=True)
    before = state["consented_comparisons"]
    question = "Explain why the sky looks blue in simple terms."
    common = {"message": question, "max_tokens": tokens, "mode": "chat", "consent": False}

    def turn(strategy, **extra):
        result = request(base, "/turn", {**common, "strategy": strategy, **extra})
        print(
            json.dumps(
                {
                    "strategy": strategy,
                    "selected": result["selected"],
                    "policy_seconds": result["policy_seconds"],
                    "generated_tokens": result["generated_tokens"],
                    "attempts": result["attempts"],
                },
                indent=2,
            ),
            flush=True,
        )
        return result

    a = turn("small")
    assert len(a["attempts"]) == 1 and a["selected"]["model"] == "135M"
    r = turn("reject", threshold=10)
    assert len(r["attempts"]) == 2
    assert r["generated_tokens"] == sum(a["tokens"] for a in r["attempts"])
    assert r["attempts"][r["selected_index"]]["reward"] == max(a["reward"] for a in r["attempts"])
    accepted = turn("reject", threshold=-10)
    assert len(accepted["attempts"]) == 1
    if "360M" in state["models"]:
        assert turn("large")["selected"]["model"] == "360M"
        previous = [
            {"role": "user", "content": question},
            {"role": "assistant", "content": a["selected"]["text"] or "No text generated."},
        ]
        b = turn("blend", history=previous, message="Could you give me a short example?")
        assert b["selected"]["model"] == "360M"
        z = turn("adaptive", threshold=10)
        assert len(z["attempts"]) == 2 and z["attempts"][1]["model"] == "360M"
    pair = request(base, "/turn", {**common, "mode": "blind"})
    assert pair["comparison_id"] is None and not pair["stored"]
    print(
        "Blind comparison, no consent:",
        json.dumps({"A": pair["A"], "B": pair["B"], "stored": pair["stored"]}, indent=2),
        flush=True,
    )
    assert request(base, "/status")["consented_comparisons"] == before
    print(
        "PASS: real generation, forced rejection, applicable full-profile branches and no-consent data isolation."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--tokens", type=int, default=12, choices=range(8, 97), metavar="8..96")
    a = p.parse_args()
    run(a.url.rstrip("/"), a.tokens)
