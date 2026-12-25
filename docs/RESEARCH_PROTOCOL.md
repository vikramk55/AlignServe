# Research protocol

## Research question and scope
How do preference model training, post-training updates, and inference policies change model behavior and measured resource use at CPU scale? This is a CPU-scale investigation of preference learning and inference efficiency, using public data and independently reproducible experiments.

### Experiment matrix
| Experiment | Independent variable | Evaluation | Scope |
|---|---|---|---|
| Neural reward | Frozen pretrained contextual features + trainable MLP | Pairwise held-out accuracy, length heuristic, prompt-group bootstrap | Human preference labels, not engagement |
| Post-training | Base / SFT / DPO / reward-RL adapters | Completion-length normalized log-likelihood margin and accuracy | Small single seed pilot, not generation quality |
| Rejection | Greedy fast vs threshold-selected candidates | Generated tokens, elapsed policy time, selection count; blind review pending | Real candidates, learned reward is not ground truth |
| Turn-level blending | Fast / strong / alternating / adaptive | Cost/time and blind conversation ratings | Two scripted conversations; no production user behavior |
| Cache | Same base weights and greedy fixed token count; KV cache on/off | Wall time, token identity | Serial warmed CPU |
| Quantization | FP32 vs dynamic INT8 Linear | Serialized state bytes, token match, throughput | CPU weights, not GPU quantization |
| Attention | SDPA vs eager | Fixed length throughput and token match | CPU attention, not CUDA Flash |
| GPU | Custom RMSNorm, CUDA Flash SDPA | Numerical parity and kernel timing | Hardware-dependent, run separately |
| Product experimentation | Stable session assignment; opt-in A/B reply comparison | Explicit preference events and export | Local prototype, not a powered live A/B test |

## Mathematical foundations

For prompt x and two responses chosen/rejected, the neural head r produces real scalar scores. Using the Bradley–Terry model:

$$P(y_w\succ y_l\mid x)=\sigma(r(x,y_w)-r(x,y_l))$$

$$\mathcal{L}_{RM}=-\log\sigma(r_w-r_l)$$

Let d = r_w − r_l. The derivatives are dL/dr_w = σ(d) − 1 and dL/dr_l = 1 − σ(d). Thus gradient descent increases chosen scores relative to rejected scores. The reward head consumes contextual hidden features pooled over continuation tokens with a frozen pretrained backbone. We trim the conversation and reply to a 96-token maximum; this can remove critical information.

For SFT, mask prompt and padding tokens:

$$
\mathcal{L}_{SFT}=-\frac{1}{T}\sum_{t=1}^{T}\log\pi_\theta(y_t\mid x,y_{1:t-1})
$$

LoRA updates only selected attention query and value projections in the last four blocks:

$$W'=W_0+\frac{\alpha}{r}BA$$

Frozen W0 costs no optimizer state. B starts at zero, so initial outputs match the base model. Rank r=8, alpha=16.

DPO uses a fixed SFT reference:

$$\mathcal{L}_{DPO}=-\log\sigma\left(\beta\left[(\log\pi_\theta(y_w\mid x)-\log\pi_\theta(y_l\mid x))-(\log\pi_{ref}(y_w\mid x)-\log\pi_{ref}(y_l\mid x))\right]\right)$$

DPO uses **summed** completion log-probabilities; held-out normalized sequence preference accuracy is a separate descriptive metric. The optimizer starts at the SFT reference snapshot, and caches reference scores before any DPO updates.

The RL phase is a minimal on-policy reward-model-guided REINFORCE variant, not PPO or GRPO. Let sampled sequence y have reward R and a frozen SFT reference. The objective is

$$J(\theta)=\mathbb{E}_{y\sim\pi_\theta}[R(x,y)-\gamma(\log\pi_\theta(y\mid x)-\log\pi_{ref}(y\mid x))]$$

Approximate the score-function derivative with sampled reward-minus-log-ratio advantage, subtracting the group mean to reduce noise. This biases/scales the estimate with finite groups (two samples here), and the sampled log ratio may be negative; it is not an exact nonnegative KL estimate. There is no value-model PPO or clipped GRPO claim. Sample at temperature 1, full vocabulary, no nucleus/top-k filtering to match scored probabilities. Estimate the effect on held-out preferences, not by reward itself.

Attention:

$$
A=\mathrm{softmax}(QK^\top/\sqrt{d_k})V
$$

KV caching stores past keys and values so single-token autoregressive decoding avoids recomputation of past key/value projections and the prefix's hidden states. Approximate KV bytes for batch size B, layers L, sequence length T, grouped-query heads Hkv, head dimension d, scalar size b: 2 B L T Hkv d b. The memory cost grows with context length; it is not free.

For symmetric int8 weight quantization, approximate a weight by q = round(w/s), then w ≈ s q. PyTorch's dynamic CPU quantization also quantizes activations at execution for supported Linear operators. Embeddings remain floating-point. Serialized model size is not process peak RSS or VRAM.

## Product and experimentation design
- Stable deterministic assignment by opaque session ID to fast-only or rotating blend.
- A/B candidate responses shown in randomized order only when explicitly requested. Store prompt/replies only with explicit opt-in; require opt-in again for vote; ignore repeated vote.
- Explicit A/B selection is a direct preference. The retry-choice experiment uses regenerate-then-select as a weak preference signal; "no further message" is not automatically negative because of censoring and confounding. Do not collect private conversation data without authorization.
- Export chosen and rejected pairs; keep reviewer identities out of exports. Add a separate group split by participant/session before training; the current local exporter is a small collection proof of concept, not a research-ready production corpus.
- Primary future outcome: blinded preference rate; secondary: meaningful satisfaction, latency and cost; guardrails: safety, consent, unwanted dependency, duplicate users and complaint rate. Session retention and monetization need real consented user cohorts, pre-registered sample sizes, and treatment assignment logs. No real product benefit can be inferred here.
- Measure request-level p50, p95, time-to-first-token and tokens/sec with several prompt/output lengths, load concurrency and warm/cold runs. The pilot uses fixed serial warmed runs; no cluster-scale claim.

## Interpretation and next experiments
The absence of held-out improvement in this DPO/REINFORCE pilot is a negative experimental result, not evidence that the methods fail generally. With a few steps and 24 evaluation pairs, changes of one pair are 4.17 percentage points. Next run multiple seeds, larger datasets, sampled sequence lengths, validation-tuned hyperparameters and independent preference ratings. Compare against both base and SFT checkpoints.

The analysis pairs the mathematical objective with the held-out evaluation and cache/token parity. The reward proxy is circular evidence for reranking quality. Deployment limitations include centralized CPU model loads, one worker, serialized generation, no batching or GPU placement. The Kubernetes manifest is a single-node deployment sketch, not a multi-region scheduler.

## Source reading
- Irvine et al. 2023, [Rewarding Chatbots for Real-World Engagement with Millions of Users](https://arxiv.org/abs/2303.06135).
- Lu et al. 2024, [Blending Is All You Need](https://arxiv.org/abs/2401.02994).
- Rafailov et al. 2023, [Direct Preference Optimization](https://arxiv.org/abs/2305.18290).
- Ouyang et al. 2022, [Training Language Models to Follow Instructions with Human Feedback](https://arxiv.org/abs/2203.02155).
- Bai et al. 2022, [Training a Helpful and Harmless Assistant](https://arxiv.org/abs/2204.05862); [data](https://github.com/anthropics/hh-rlhf).
- Hu et al. 2021, [LoRA](https://arxiv.org/abs/2106.09685).
- Dao et al. 2022, [FlashAttention](https://arxiv.org/abs/2205.14135).
- [SmolLM2 model family](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct).
