# Windows CPU research study

**Recorded execution:** 24 December 2026. This is a small exploratory study on the updated local runtime. It is stored separately from the earlier reference experiment. The five JSON files in this directory are the unmodified aggregate outputs of the run.

[Static research dashboard](../../docs/experiments/windows-cpu-study.html)

## 1. Experimental setup

| Setting | Value |
|---|---|
| Runtime | Python 3.12.10; PyTorch 2.16.0+cpu; Transformers 5.27.1 |
| Hardware | CPU, GenuineIntel Intel64 Family 6 Model 78 Stepping 3 |
| Threads | 4 |
| Seed | 31 |
| Models | SmolLM2 135M Instruct and 360M Instruct |
| Reward learning data | Anthropic HH-RLHF helpful-base; 128 fit, 32 validation, 64 held-out pairs |
| Policy evaluation | 24 held-out preference pairs; 12 SFT, 10 DPO, 4 reward-guided RL steps |
| Inference benchmark | 109 prompt tokens, 12 generated tokens, three warmed serial repeats |
| Conversation evaluation | Two three-turn scripted conversations per policy (six turns each); up to 12 output tokens |
| Calibrated routing | Median score on four calibration prompts; four evaluation turns per policy |
| Blinded review | 24 completed ratings, six per comparison category, reviewer provenance not recorded |

The dataset digests and exact base-model revision are recorded in [training_metrics.json](training_metrics.json). Timing excludes initial model loading. One-token call latency is a proxy, not streaming time-to-first-token.

## 2. Reward model and post-training

Reward accuracy was 64.06% (41/64) versus 53.91% for a length heuristic, yielding a 10.16 percentage-point difference. The 95% grouped paired bootstrap interval was −3.91 to +24.22 percentage points; its inclusion of zero prevents a conclusive improvement claim. The held-out reward accuracy interval was 51.56%–75.00%. Best validation accuracy was 62.50%. Reward fit loss declined from 0.668872 to 0.369627 (44.74% reduction), which is evidence of optimization, not sufficient proof of generalization.

| Policy checkpoint | Held-out preference accuracy | Normalized mean preference margin |
|---|---:|---:|
| Base | 54.17% | 0.052367 |
| SFT | 54.17% | 0.053387 |
| DPO | 54.17% | 0.053676 |
| Reward-guided RL | 54.17% | 0.053535 |

The adapter training updated 61,440 of 134,576,448 model parameters (0.04565%). The recorded training-stage elapsed time was 199.61 seconds. The unchanged accuracy is an important negative result: the small training budget did not produce a measured preference-accuracy gain. The REINFORCE experiment is not PPO or GRPO.

Source: [training_metrics.json](training_metrics.json).

## 3. Inference efficiency

| Configuration | Median generation time | Median throughput | One-token call median |
|---|---:|---:|---:|
| SDPA, cached | 1.748 s | 6.865 tokens/s | 0.475 s |
| SDPA, uncached | 3.617 s | 3.318 tokens/s | 0.293 s |
| Eager, cached | 1.230 s | 9.756 tokens/s | 0.311 s |
| INT8, cached | 1.261 s | 9.519 tokens/s | 0.351 s |

- KV caching yielded 2.069× throughput versus uncached SDPA, with identical output tokens.
- Cached eager attention yielded 1.421× throughput versus cached SDPA with identical output tokens.
- Dynamic INT8 reduced serialized state size from 538.167 MB to 248.138 MB (53.89%; decimal MB). Its throughput was 1.387× cached SDPA, but it was slightly slower than cached eager attention.
- The INT8 token-position match fraction was 0.0 for the recorded 12-token output. Token identity is not semantic quality; neither quality preservation nor degradation can be established from this comparison.
- These results are specific to one CPU, a short generation workload and three repeats. Serialized state size is not peak runtime memory.

Source: [inference_metrics.json](inference_metrics.json).

## 4. Conversation policies and blinded preference ratings

| Policy | Turns | Candidates | Mean policy time (s) | Mean learned reward |
|---|---:|---:|---:|---:|
| 135M baseline | 6 | 6 | 1.4311 | 0.7474 |
| 360M baseline | 6 | 6 | 2.1879 | 0.3688 |
| Alternating blend | 6 | 6 | 1.5832 | 0.6141 |
| Adaptive, zero threshold | 6 | 6 | 1.2856 | 0.7474 |
| Rejection, zero threshold | 6 | 6 | 1.2916 | 0.7474 |

Blending selected the 135M model for four of six turns and 360M for two. Its mean policy latency was 27.64% lower than the 360M-only baseline and 10.62% higher than the 135M-only baseline. At the zero threshold, neither adaptive nor rejection invoked a second candidate; both produced the same observed learned reward as 135M-only.

| Blinded comparison | Target wins | Target losses | Ties | Descriptive win rate (half-credit for ties) |
|---|---:|---:|---:|---:|
| Blend vs 135M | 1 | 2 | 3 | 41.67% |
| Blend vs 360M | 4 | 0 | 2 | 83.33% |
| Adaptive vs 135M | 0 | 0 | 6 | 50.00% |
| Rejection vs 135M | 0 | 0 | 6 | 50.00% |

The rates are descriptive; the all-tie outcomes are not evidence of improvement. The review pertains to the original conversation-policy pilot with zero threshold, not the calibrated routing evaluation. Ratings are recorded but reviewer independence and inter-rater agreement are not documented. Repeated turns from the same conversation are correlated, and the 12-token completion budget often truncates responses. No population-level claims follow from these small samples.

Sources: [conversation_metrics.json](conversation_metrics.json), [blind_review_metrics.json](blind_review_metrics.json).

## 5. Calibrated routing evaluation

A separate four-prompt calibration produced a median reward threshold of 0.447267.

| Policy | Turns | Candidates | Extra candidate rate | Mean policy time (s) | Mean learned reward |
|---|---:|---:|---:|---:|---:|
| 135M baseline | 4 | 4 | 0% | 1.2088 | 0.2483 |
| Adaptive escalation | 4 | 7 | 75% | 2.8145 | 0.2758 |
| Reward rejection | 4 | 7 | 75% | 2.3699 | 0.4287 |

The adaptive policy invoked the larger model on three turns and selected it on one. Rejection selected a sampled alternative on two of four turns. Relative to baseline, rejection increased mean learned reward by 0.1805 while using 1.96× mean policy time. Adaptive escalation increased mean learned reward by 0.0276 at 2.33× mean policy time. These comparisons expose quality-proxy/compute trade-offs, not a calibrated production policy or an independent quality improvement. Forced-branch test results in the JSON are excluded from the descriptive policy means. No human ratings are provided for this separate routing trial.

Source: [routing_metrics.json](routing_metrics.json).

## 6. Reproduce

From the repository root using the full local model profile and the project virtual environment, stop the workbench before running benchmarks. Create a new output directory for each experiment:

```powershell
$run = "runs\study_$(Get-Date -Format yyyyMMdd_HHmmss)"
.\.venv\Scripts\python.exe scripts\download_data.py
.\.venv\Scripts\python.exe -m alignserve.run --models models --data .cache --out $run --train 128 --val 32 --test 64 --sft-steps 12 --dpo-steps 10 --rl-steps 4 --threads 4
.\.venv\Scripts\python.exe -m alignserve.bench --models models --run $run --threads 4 --tokens 12 --repeats 3
.\.venv\Scripts\python.exe -m alignserve.routing_probe --models models --run $run --threads 4
.\.venv\Scripts\python.exe -m alignserve.review --run $run
```

Complete the blinded worksheet in the run directory with A/B/TIE ratings before opening the key. Then:

```powershell
.\.venv\Scripts\python.exe -m scripts.score_review --run $run
.\.venv\Scripts\python.exe -m scripts.build_results --source $run
Start-Process "$run\report.html"
```

The published HTML uses the same report renderer with review labels clarified to avoid unsupported claims of independent review. All numbers in the five JSON files are retained as recorded; the analysis here reports rounded values.

## 7. Limitations and next research questions

- One seed, one CPU, small samples and a short response budget. Larger held-out datasets, multiple seeds, longer responses, independent reviewers and repeated workload-matched benchmark trials would strengthen conclusions.
- The length heuristic is a weak baseline, and the reward model is a learned proxy. Compare with stronger baselines and independent evaluations before selecting a policy.
- Evaluate Pareto trade-offs between quality, latency, candidate count and memory across thresholds on independent workloads. Do not tune repeatedly on the same holdout.
- Quantization performance is hardware-dependent; verify semantic quality separately and measure peak memory as well as serialized size.
- No actual product retention, engagement, monetization, cloud serving cost, GPU performance or production A/B testing was measured.
- Fresh offline checkpoints remain in ignored run directories. The live workbench continues to use the bundled reference artifacts unless configured otherwise.
