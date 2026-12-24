# Executed results

CPU pilot, one seed; no real user engagement, monetization, GPU or production deployment claims.

## Neural reward model

Training / validation / test: **128 / 32 / 64** human preference pairs.
Reward accuracy **64.06%** vs length baseline **53.91%**. Gain **+10.16 pp**, paired bootstrap 95% interval **-3.91 to +24.22 pp**. The interval includes zero: this small pilot does not establish a robust improvement.

## Real post-training

Trainable parameters: 61,440; SFT 12 steps, DPO 10 steps, reward-RL 4 steps. Evaluation pairs: 24. Total training wall time 298.0 s.

| Stage | Normalized pairwise accuracy | Mean chosen−rejected log-prob/token |
|---|---:|---:|
| base | 54.17% | 0.052368 |
| sft | 54.17% | 0.053319 |
| dpo | 54.17% | 0.053673 |
| reward_rl | 54.17% | 0.053610 |

No accuracy improvement was measured between stages. A tiny single-seed run is verification of the pipeline, not evidence of effective alignment. The raw per-step losses use different examples and should not be compared as a smooth convergence curve.

## Actual 135M CPU inference

109 prompt tokens, 12 generated tokens, 4 threads, serial warmed generation, three repeats.

| Variant | Median seconds | Tokens/s | One-token call (s) |
|---|---:|---:|---:|
| sdpa_cache | 2.522 | 4.76 | 0.526 |
| sdpa_no_cache | 7.229 | 1.66 | 0.591 |
| eager_cache | 2.417 | 4.97 | 0.436 |
| int8_cache | 0.595 | 20.16 | 0.136 |

Cache speedup 2.87×; cache output token parity True; eager output parity True.
INT8 speedup vs cached FP32: 4.24×. Serialized state size 538.17 MB → 248.14 MB (53.89% smaller). Token-position identity: 0.00%. Speed is not quality parity.

## Initial conversation pilot

Two scripted conversations × three turns; 12-token caps, often truncated. Generation and reward are from real models, but no independent quality review yet. Learned reward is circular evidence for reward-based selection.

| Policy | Actual turns | Candidate count | Mean full policy seconds | Mean learned reward |
|---|---:|---:|---:|---:|
| small | 6 | 6 | 0.928 | 0.757 |
| large | 6 | 6 | 1.665 | 0.382 |
| blend | 6 | 6 | 1.132 | 0.625 |
| adaptive | 6 | 6 | 1.021 | 0.757 |
| reject | 6 | 6 | 1.057 | 0.757 |

The initial threshold 0 did not trigger additional candidates in either adaptive or rejection policy; this negative result is preserved. Alternating blending did switch between the 135M and 360M model within each conversation.

## Separate calibrated routing pilot

Threshold 0.4519 from median of four validation prompts, tested on fresh conversations after the initial pilot. Exploratory, not pre-registered.

| Policy | Turns | Extra-candidate turns | Candidate count | Mean seconds |
|---|---:|---:|---:|---:|
| small | 4 | 0 | 4 | 1.915 |
| adaptive | 4 | 3 | 7 | 5.180 |
| reject | 4 | 3 | 7 | 1.917 |

Forced branch smoke checks separately confirmed two real candidates for both adaptive and rejection modes; forced branch results are not a statistical benchmark.

## Unmeasured

Independent human ratings, retention and monetization, multi-user scale, GPU FlashAttention/custom CUDA performance and Kubernetes deployment.
