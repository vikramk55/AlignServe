"""Self-contained, escaped research dashboard built only from recorded metrics."""

from collections import Counter
from html import escape
from pathlib import Path

LABELS = {
    "small": "135M baseline",
    "large": "360M baseline",
    "blend": "Alternating blend",
    "adaptive": "Adaptive escalation",
    "reject": "Reward rejection",
    "sdpa_cache": "SDPA / cache",
    "sdpa_no_cache": "SDPA / no cache",
    "eager_cache": "Eager / cache",
    "int8_cache": "INT8 / cache",
    "base": "Base",
    "sft": "SFT",
    "dpo": "DPO",
    "reward_rl": "Reward-guided RL",
}
STYLE = Path(__file__).parent / "web/assets/report.css"


def label(name: str) -> str:
    return LABELS.get(name, name.replace("_", " "))


def e(value: object) -> str:
    return escape(str(value))


def percentage(value: float) -> str:
    return f"{100 * value:.2f}%"


def card(title: str, body: str, description: str = "") -> str:
    detail = f'<p class="muted">{e(description)}</p>' if description else ""
    return f'<article class="panel"><h3>{e(title)}</h3>{detail}{body}</article>'


def note(message: str) -> str:
    return f'<p class="notice">{e(message)}</p>'


def grid(*items: str) -> str:
    return '<div class="grid">' + "".join(items) + "</div>"


def section(slug: str, title: str, body: str) -> str:
    return f'<section id="{e(slug)}"><h2>{e(title)}</h2>{body}</section>'


def table(headers: list[str], rows: list) -> str:
    head = "".join(f'<th scope="col">{e(x)}</th>' for x in headers)
    body = "".join("<tr>" + "".join(f"<td>{e(x)}</td>" for x in row) + "</tr>" for row in rows)
    return (
        '<div class="table-wrap"><table><thead><tr>'
        + head
        + "</tr></thead><tbody>"
        + body
        + "</tbody></table></div>"
    )


def bars(rows: list[tuple[str, float]], unit: str = "", maximum: float | None = None) -> str:
    """Zero-based nonnegative metric charts; signed values use a separate table."""
    limit = maximum if maximum is not None else max((v for _, v in rows), default=0)
    result = ['<div class="bars">']
    for name, value in rows:
        width = min(100, max(0, 100 * value / limit)) if limit > 0 else 0
        result.append(
            f'<div class="bar"><span>{e(name)}</span><div class="track" aria-hidden="true">'
            f'<div class="fill" style="width:{width:.3f}%"></div></div>'
            f"<strong>{value:.2f}{e(unit)}</strong></div>"
        )
    result.append("</div>")
    return "".join(result)


def trend(values: list[float], unit: str = "", maximum: float | None = None) -> str:
    """Small-multiple vertical bars with exact labelled values and accessible table."""
    limit = maximum if maximum is not None else max(values, default=0)
    points = []
    for i, value in enumerate(values, 1):
        height = min(100, max(0, 100 * value / limit)) if limit else 0
        points.append(
            f'<div class="point" title="Step {i}: {value:.4f}{e(unit)}">'
            f'<span>{value:.3f}</span><div class="column"><div style="height:{height:.3f}%"></div></div>'
            f"<small>{i}</small></div>"
        )
    return (
        '<div class="trend" aria-label="Values by step">'
        + "".join(points)
        + "</div>"
        + '<p class="muted">Zero-based height · step / epoch on horizontal axis</p>'
        + "<details><summary>Exact values</summary>"
        + table(
            ["Step", "Measured value"], [(i, f"{v:.6f}{unit}") for i, v in enumerate(values, 1)]
        )
        + "</details>"
    )


def reward_section(training: dict) -> str:
    rm = training["reward"]
    delta = rm["heldout_accuracy"] - rm["length_accuracy"]
    ci = rm["delta_vs_length_ci95"]
    interval = f"{100 * ci[0]:+.2f} to {100 * ci[1]:+.2f} pp"
    uncertainty = (
        "The interval crosses zero; a reliable improvement is not established."
        if ci[0] <= 0 <= ci[1]
        else "This is an exploratory grouped bootstrap interval, not a production quality guarantee."
    )
    history = rm.get("history", [])
    body = grid(
        card(
            "Held-out preference accuracy",
            bars(
                [
                    ("Random expectation", 50),
                    ("Length heuristic", rm["length_accuracy"] * 100),
                    ("Neural reward", rm["heldout_accuracy"] * 100),
                ],
                "%",
                100,
            ),
            f"{rm['train_pairs']} fit / {rm['val_pairs']} validation / {rm['test_pairs']} test pairs",
        ),
        card(
            "Paired improvement and uncertainty",
            f'<div class="big">{delta * 100:+.2f} pp</div><p>95% grouped bootstrap interval: '
            f"<strong>{e(interval)}</strong></p>{note(uncertainty)}",
            "Neural reward minus length heuristic",
        ),
    )
    if history:
        body += grid(
            card("Reward training loss", trend([row["training_loss"] for row in history])),
            card(
                "Validation preference accuracy",
                trend([100 * row["validation_accuracy"] for row in history], "%", 100),
                f"Best validation accuracy: {percentage(rm['best_validation_accuracy'])}",
            ),
        )
    return section("reward", "Reward model evaluation", body)


def posttraining_section(training: dict) -> str:
    post = training.get("posttraining")
    if not post:
        return ""
    stages = post["stage_metrics"]
    accuracy = [(label(k), 100 * v["normalized_preference_accuracy"]) for k, v in stages.items()]
    margins = [
        (
            label(k),
            percentage(v["normalized_preference_accuracy"]),
            f"{v['mean_normalized_margin']:.6f}",
        )
        for k, v in stages.items()
    ]
    body = grid(
        card(
            "Held-out pairwise accuracy",
            bars(accuracy, "%", 100),
            f"{training.get('eval_pairs_posttraining', 'Unknown')} evaluation pairs; normalized log-probability",
        ),
        card(
            "Stage outcomes",
            table(["Stage", "Accuracy", "Mean margin"], margins),
            f"{post['trainable_parameters']:,} updated model parameters",
        ),
    )
    for key, title in [("sft_loss", "SFT objective"), ("dpo_loss", "DPO objective")]:
        if post.get(key):
            body += card(
                title,
                trend(post[key]),
                "Per-step losses use different examples; not a convergence proof.",
            )
    if post.get("rl_updates"):
        body += card(
            "Reward-guided RL updates",
            table(
                ["Step", "Mean reward", "Reward std", "Sampled log ratio", "Loss"],
                [
                    (
                        i,
                        f"{x['reward_mean']:.4f}",
                        f"{x['reward_std']:.4f}",
                        f"{x['sampled_log_ratio_mean']:.4f}",
                        f"{x['loss']:.4f}",
                    )
                    for i, x in enumerate(post["rl_updates"], 1)
                ],
            ),
            "Experimental REINFORCE variant, not PPO or GRPO.",
        )
    return section(
        "posttraining",
        "Post-training",
        body
        + note(
            "Small pilot. Stage accuracy and margins are descriptive; verify on fresh independent data."
        ),
    )


def runtime_section(inference: dict) -> str:
    measurements = inference["measurements"]
    speed = [(label(k), v["median_throughput_tps"]) for k, v in measurements.items()]
    latency = [(label(k), v["median_generation_seconds"]) for k, v in measurements.items()]
    first = [(label(k), v["one_token_call_median_seconds"]) for k, v in measurements.items()]
    body = grid(
        card("Generation throughput", bars(speed, " t/s"), "Higher is faster."),
        card("Median generation time", bars(latency, " s"), "Lower is faster."),
    )
    body += grid(
        card("One-token call latency", bars(first, " s"), "TTFT proxy, not streaming TTFT."),
        card(
            "Repeat measurements",
            table(
                ["Variant", "Prompt tokens", "Output tokens", "Repeats"],
                [
                    (label(k), v["prompt_tokens"], v["output_tokens"], len(v["generation_seconds"]))
                    for k, v in measurements.items()
                ],
            ),
            f"{inference['threads']} CPU threads; warmed serial generation.",
        ),
    )
    if "int8_serialized_bytes" in inference and "int8_token_match_fraction" in inference:
        body += grid(
            card(
                "Serialized model state",
                bars(
                    [
                        ("FP32", inference["base_fp32_serialized_bytes"] / 1e6),
                        ("INT8", inference["int8_serialized_bytes"] / 1e6),
                    ],
                    " MB",
                ),
                "Disk serialization size, not peak resident memory.",
            ),
            card(
                "Output identity",
                table(
                    ["Comparison", "Result"],
                    [
                        (
                            "Cache token equality",
                            inference.get("cache_token_match", "Not measured"),
                        ),
                        (
                            "Eager token equality",
                            inference.get("eager_token_match", "Not measured"),
                        ),
                        (
                            "INT8 token-position identity",
                            percentage(inference["int8_token_match_fraction"]),
                        ),
                    ],
                ),
                "Different output tokens do not by themselves establish quality loss or parity.",
            ),
        )
    else:
        body += note("INT8 measurement unavailable in this run.")
    return section(
        "runtime",
        "Inference efficiency",
        body
        + note(
            "Hardware- and workload-dependent CPU results. No GPU or production throughput claim."
        ),
    )


def policy_table(metrics: dict, reward_key: str) -> str:
    return table(
        ["Policy", "Turns", "Candidates", "Policy s/turn", "Mean reward", "Selected model counts"],
        [
            (
                label(k),
                v["turns"],
                v["candidate_count"],
                f"{v['mean_policy_seconds']:.3f}",
                f"{v[reward_key]:.4f}",
                ", ".join(
                    f"{name}: {n}" for name, n in sorted(Counter(v["selected_models"]).items())
                ),
            )
            for k, v in metrics.items()
        ],
    )


def routing_section(conversation: dict | None, routing: dict | None) -> str:
    items = []
    if conversation:
        items.append(
            card(
                "Conversation pilot",
                policy_table(conversation, "mean_learned_reward"),
                "Original scripted conversations; initial zero threshold.",
            )
        )
    if routing:
        policies = routing["policies"]
        items.append(
            grid(
                card(
                    "Calibrated policy latency",
                    bars([(label(k), v["mean_policy_seconds"]) for k, v in policies.items()], " s"),
                    f"Threshold: {routing['threshold']:.4f} · {routing['calibration_rule']}",
                ),
                card(
                    "Additional candidate rate",
                    bars(
                        [
                            (label(k), 100 * v["escalation_or_retry_turns"] / v["turns"])
                            for k, v in policies.items()
                        ],
                        "%",
                        100,
                    ),
                    "Fraction of observed turns with a second candidate.",
                ),
            )
        )
        items.append(
            card(
                "Calibrated evaluation",
                policy_table(policies, "mean_reward"),
                "Fresh scripted test conversations; forced branch checks excluded.",
            )
        )
    return (
        section(
            "routing",
            "Routing and model blending",
            "".join(items)
            + note(
                "Learned reward is not independent quality evidence. Distinct conversation histories confound direct comparisons."
            ),
        )
        if items
        else ""
    )


def feedback_section(metrics: dict, title: str) -> str:
    body = grid(
        card(
            "Held-out preference accuracy",
            bars(
                [
                    ("Original", 100 * metrics["baseline_test_accuracy"]),
                    ("Candidate", 100 * metrics["candidate_test_accuracy"]),
                ],
                "%",
                100,
            ),
            f"Fit / validation / holdout pairs: {' / '.join(map(str, metrics['pair_counts']))}",
        ),
        card(
            "Validation preference accuracy",
            bars(
                [
                    ("Original", 100 * metrics["baseline_validation_accuracy"]),
                    ("Candidate", 100 * metrics["candidate_validation_accuracy"]),
                ],
                "%",
                100,
            ),
            "The original head is preserved.",
        ),
    )
    if metrics.get("train_loss"):
        body += card("Feedback training objective", trend(metrics["train_loss"]))
    source = ", ".join(
        f"{k.replace('_', ' ')}: {v}" for k, v in metrics.get("source_counts", {}).items()
    )
    return section(
        "feedback",
        title,
        body + note(f"Sources: {source or 'Not recorded'}. {metrics.get('warning', '')}"),
    )


def review_section(review: dict | None) -> str:
    if not review:
        return section(
            "review",
            "Independent review",
            note(
                "Not measured in this source. Complete the blinded review worksheet before reporting human win rates."
            ),
        )
    rows = [
        (
            k.replace("_", " "),
            v["win"],
            v["loss"],
            v["tie"],
            percentage(v["descriptive_win_rate_with_half_ties"]),
        )
        for k, v in review.items()
    ]
    return section(
        "review",
        "Independent review",
        card(
            "Human preference results",
            table(["Comparison", "Wins", "Losses", "Ties", "Win rate*"], rows),
            "* Descriptive half-credit for ties; small sample, no retention claim.",
        ),
    )


def render_report(data: dict, source_label: str) -> str:
    sections = []
    training = data.get("training")
    if training and "reward" in training:
        sections.extend([reward_section(training), posttraining_section(training)])
    if "inference" in data:
        sections.append(runtime_section(data["inference"]))
    sections.append(routing_section(data.get("conversation"), data.get("routing")))
    if "feedback" in data:
        sections.append(feedback_section(data["feedback"], "Feedback-to-reward learning"))
    sections.append(review_section(data.get("review")))
    navigation = "".join(
        f'<a href="#{slug}">{title}</a>'
        for slug, title in [
            ("reward", "Reward"),
            ("posttraining", "Post-training"),
            ("runtime", "Inference"),
            ("routing", "Routing"),
            ("feedback", "Feedback"),
            ("review", "Review"),
        ]
        if any(f'id="{slug}"' in item for item in sections)
    )
    runtime_context = ""
    if training:
        runtime_context = (
            f"<p>Training evidence: PyTorch {e(training.get('torch', 'not recorded'))} · "
            f"Transformers {e(training.get('transformers', 'not recorded'))} · "
            f"seed {e(training.get('seed', 'not recorded'))}.</p>"
        )
    style = STYLE.read_text(encoding="utf-8")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>AlignServe · Research evidence</title><style>{style}</style></head>
<body><header><div class="wrap header-inner"><strong class="brand">AlignServe <span> / Research evidence</span></strong>
<nav>{navigation}</nav></div></header>
<main class="wrap"><div class="intro"><div><h1>Experiment results</h1><p>Recorded measurements · {e(source_label)}</p></div>
<span class="source-tag">Offline evidence</span></div>
<p class="scope">Only available measurement files are shown. These experiments are small research pilots, not production A/B tests. 
Reward scores are model-derived proxies and must not be interpreted as retention or satisfaction.</p>
{runtime_context}
{"".join(sections)}
<footer>AlignServe · Self-contained report generated from aggregate experiment JSON. No external assets or model calls.</footer></main></body></html>"""
