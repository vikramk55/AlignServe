# AlignServe — Technical Reference Guide

**A practical and mathematical guide to preference learning, language model post-training, adaptive inference and reproducible evaluation**

This document explains AlignServe from first principles: why it exists, how the implementation is organized, how the models learn, how serving policies work, how to execute and verify the experiments, how to interpret each statistic, and what the evidence establishes.

It complements the [README](../README.md), [research protocol](RESEARCH_PROTOCOL.md) and [experiment walkthrough](EXPERIMENT_WALKTHROUGH.md). The source code is authoritative for implementation details.

> **Evidence scope:** Unless explicitly identified as an earlier reference or replay experiment, recorded numerical results refer to the Windows CPU study of 24 December 2026. See the [study record](../results/v2_study/README.md), [raw study metrics](../results/v2_study/) and [static dashboard](experiments/windows-cpu-study.html). Illustrative examples are labeled as such and are not additional measurements.

## Contents

1. [Purpose and research questions](#1-purpose-and-research-questions)
2. [Design and architecture](#2-design-and-architecture)
3. [Repository and source-code map](#3-repository-and-source-code-map)
4. [Environment and model lifecycle](#4-environment-and-model-lifecycle)
5. [Preference data and experimental design](#5-preference-data-and-experimental-design)
6. [Language modeling foundations](#6-language-modeling-foundations)
7. [LoRA adaptation](#7-lora-adaptation)
8. [Neural reward modeling](#8-neural-reward-modeling)
9. [Supervised fine-tuning](#9-supervised-fine-tuning)
10. [Direct preference optimization](#10-direct-preference-optimization)
11. [Reward-guided reinforcement learning](#11-reward-guided-reinforcement-learning)
12. [Post-training experiment results](#12-post-training-experiment-results)
13. [Inference and serving strategies](#13-inference-and-serving-strategies)
14. [Inference performance engineering](#14-inference-performance-engineering)
15. [Conversation and calibrated routing studies](#15-conversation-and-calibrated-routing-studies)
16. [Blinded preference evaluation](#16-blinded-preference-evaluation)
17. [Feedback learning and reward-head versioning](#17-feedback-learning-and-reward-head-versioning)
18. [Application architecture and engineering](#18-application-architecture-and-engineering)
19. [Local installation and interactive verification](#19-local-installation-and-interactive-verification)
20. [Reproduce the complete research study](#20-reproduce-the-complete-research-study)
21. [Research reports and metric reference](#21-research-reports-and-metric-reference)
22. [Tests and failure investigation](#22-tests-and-failure-investigation)
23. [Conclusions and future experiments](#23-conclusions-and-future-experiments)
24. [Technical questions and answers](#24-technical-questions-and-answers)
25. [Practical exercises](#25-practical-exercises)
26. [Evidence and reference index](#26-evidence-and-reference-index)

---

## 1. Purpose and research questions

### 1.1 The motivating problem

A language model can produce fluent text without reliably producing the response that a person prefers. Always serving the largest available model may also consume unnecessary computation. AlignServe explores preference alignment and inference efficiency together.

- **Preference learning:** Can a reward head distinguish preferred from rejected completions?
- **Post-training:** Can parameter-efficient SFT, DPO and reward-guided policy updates change the behavior of a pretrained model?
- **Serving policies:** Can bounded resampling, alternating models or escalation improve the quality-versus-computation trade-off?
- **Runtime optimization:** How do caching, attention implementations and INT8 quantization affect generation time, throughput, stored model size and generated tokens?
- **Feedback learning:** Can opt-in preference events be converted into a candidate reward model with separate training and evaluation groups?
- **Experimental validity:** Do apparent improvements hold on unseen examples, and what uncertainty surrounds those measurements?

| Conventional chatbot | AlignServe |
|---|---|
| Generates text from a fixed model | Compares models and candidate responses |
| Returns one answer | Records candidate scores, chosen model and computational work |
| May only log user feedback | Can train a candidate reward head from consented preferences |
| Shows successful examples | Evaluates held-out pairs and reports negative results |
| Uses a model as an API | Runs compact pretrained transformer models locally |
| Evaluates response time alone | Separates generation, reward scoring and serving policy work |

The application visualizes the underlying research; it is not evidence of production-scale conversational quality.

### 1.2 Hypotheses and success criteria

| Hypothesis | Test | Evidence needed |
|---|---|---|
| Learned reward improves preference ranking over a length heuristic | Held-out pairwise accuracy and paired bootstrap | Improvement with quantified uncertainty |
| Post-training improves preference ordering | Base, SFT, DPO and RL on identical held-out pairs | Generalization improvement, not training loss alone |
| Routing improves the quality/latency trade-off | Controlled policy comparisons and independent preference evaluation | Better quality at acceptable computational work |
| KV caching improves generation efficiency | Fixed prompt/model/token count, cache on/off | Faster generation with compatible output |
| INT8 improves efficiency | Benchmark throughput and serialized size | Measured resource reduction, with independent quality evaluation |
| Feedback improves the reward model | Original vs candidate on separated groups | Held-out preference improvement |

These are questions to investigate, not predetermined conclusions.

## 2. Design and architecture

### 2.1 Building the system in logical stages

| Stage | Main design decision | Result |
|---|---|---|
| 1. Formulate the problem | Study preference alignment and inference trade-offs on CPU | Research hypotheses and baselines |
| 2. Select models and data | Compact pretrained models and public paired preferences | Pinned revisions and dataset |
| 3. Implement shared model operations | Tokenization, response masks and log probabilities | `model.py` |
| 4. Build reward learner | Frozen features, trainable preference head | Reward checkpoint and accuracy |
| 5. Build post-training | LoRA, SFT, DPO, reward-guided policy gradient | Adapter checkpoints |
| 6. Build inference strategies | Baselines, retries, alternating blend, escalation | Candidate traces |
| 7. Implement controlled measurements | Fixed prompts, seeds, grouped tests, timing | JSON and CSV evidence |
| 8. Build application | FastAPI, typed contracts, local runtime, frontend | Interactive workbench |
| 9. Learn from feedback | Consent, grouped splits, candidate reward version | Feedback training pipeline |
| 10. Verify and document | Tests, report renderer and limitations | Reproducible study |

This is the engineering dependency order and recommended reading sequence, not a claim about the exact historical order of individual commits.

### 2.2 Architecture

~~~mermaid
flowchart TD
    A["Public preference pairs"] --> B["Parse and group-split"]
    B --> C["Frozen transformer features"]
    C --> D["Neural reward head"]
    B --> E["Pretrained 135M + LoRA"]
    E --> F["SFT"]
    F --> G["DPO"]
    G --> H["Reward-guided RL research checkpoint"]
    D --> H
    G --> I["DPO adapter for serving"]
    I --> K["Local runtime"]
    L["Pretrained 360M"] --> K
    D --> J["Reward scorer"]
    J --> K
    K --> M["Serving policies and candidate selection"]
    M --> N["FastAPI workbench and UI"]
    N --> O["Opt-in comparison / retry labels"]
    O --> P["SQLite preference store"]
    P --> Q["Grouped candidate reward training"]
    Q --> R["Explicit candidate version selection"]
    R --> J
    M --> S["Benchmark and conversation records"]
    S --> T["JSON, CSV and HTML reports"]
~~~

Text equivalent: data preparation feeds both reward training and policy post-training. A frozen reward scorer and the small DPO-adapted language model, together with a larger comparison model, power the inference policies. The application collects consented feedback for a separate reward-head training path. Experiments persist metrics independently of the interactive application.

### 2.3 Model choices

| Component | Purpose |
|---|---|
| SmolLM2-135M-Instruct | Small generator, backbone for reward features and LoRA post-training |
| SmolLM2-360M-Instruct | Larger unmodified comparison generator and escalation target |
| Neural reward head | Scalar preference evaluator, not a third language generator |
| SFT adapter | Supervised checkpoint and fixed reference for DPO and RL |
| DPO adapter | Adapted small policy used by the default serving path |
| RL adapter | Separate exploratory policy checkpoint; not the default served policy |

The foundation models are downloaded pretrained open-weight models; this project does not pretrain them from scratch. Compact models make local experiments practical, but results cannot automatically be generalized to much larger models.

### 2.4 Experimental variables and controls

The independently changed variables include training stage, serving strategy, threshold, cache setting, attention backend and numerical precision. Measurements include preference accuracy, loss, reward, latency, throughput, candidate count, serialized size and human comparison ratings.

Controls include fixed model revisions, recorded seeds, CPU thread count, held-out examples and a fixed microbenchmark prompt/token length. Conversation policies share scripted user messages but their generated histories can diverge. Routing uses separate calibration and test prompts. The study is exploratory because its sample sizes and compute budget are small.

## 3. Repository and source-code map

~~~text
AlignServe/
├── alignserve/      Model, training, inference, feedback and HTTP service
│   └── web/        Browser interface and assets
├── artifacts/      Reference model adapters and reward head, manifest
├── docs/           Guides and static reports
├── results/        Recorded aggregate evidence and verification records
├── scripts/        Downloads, smoke checks, review scoring, report generation
├── tests/          Automated mathematical and application tests
├── deploy/         Experimental gateway Docker/Kubernetes examples
├── gpu/            Optional GPU probe
├── setup_local.py
├── start_local.py
├── project_environment.py
├── pyproject.toml
├── requirements.txt
├── requirements-service.txt
├── requirements-dev.txt
├── constraints.txt
└── README.md
~~~

### 3.1 Research and model code

| File | Major entry points | Responsibility |
|---|---|---|
| [data.py](../alignserve/data.py) | `extract`, `prompt_id`, `read_pairs`, `split_pairs`, `group_bootstrap` | Preference parsing, exact prompt-group separation, uncertainty |
| [model.py](../alignserve/model.py) | `load`, `prompt_ids`, `encode_pair`, `pack`, `logps`, `LoRA`, `add_adapters`, `adapter_state`, `restore`, `adapters_off` | Model IO, masks, log-probabilities and adapters |
| [reward.py](../alignserve/reward.py) | `NeuralReward`, `embeddings`, `pair_embeddings`, `pair_loss`, `fit`, `evaluate`, `score` | Train and apply neural preference ranking |
| [posttrain.py](../alignserve/posttrain.py) | `train`, `dpo_loss`, `eval_pairs`, `reinforce_loss`, `rl_step` | SFT, DPO and reward-guided learning |
| [run.py](../alignserve/run.py) | `main` | Assemble the dataset, training stages, checkpoints and JSON |
| [inference.py](../alignserve/inference.py) | `sample_ids`, `generate`, `select_turn`, `evaluate_conversations` | Real generation, timing and conversation execution |
| [live_policy.py](../alignserve/live_policy.py) | `respond` | Candidate generation, conditional routing, winner and token accounting |
| [bench.py](../alignserve/bench.py) | `timed_generate`, `measure`, `size_bytes`, `main` | CPU runtime and conversation-policy measurements |
| [routing_probe.py](../alignserve/routing_probe.py) | `main` | Separate threshold calibration and test scenarios |
| [review.py](../alignserve/review.py) | `main` | Export randomized blind review records |
| [score_review.py](../scripts/score_review.py) | `main` | Validate ratings and calculate descriptive win rates |

### 3.2 Application and engineering code

| File | Responsibility |
|---|---|
| [setup_local.py](../setup_local.py) | Build isolated environment, install pinned requirements, run checks and download models |
| [project_environment.py](../project_environment.py) | Process-local cache and environment configuration |
| [start_local.py](../start_local.py) | Launch the local workbench using the venv interpreter |
| [contracts.py](../alignserve/contracts.py) | Typed and bounded request payloads |
| [runtime.py](../alignserve/runtime.py) | Load models and checkpoints once; provide model operations |
| [workbench.py](../alignserve/workbench.py) | FastAPI route definitions, lifespan and static files |
| [workbench_service.py](../alignserve/workbench_service.py) | Orchestration, validation, model operation locking and errors |
| [interaction.py](../alignserve/interaction.py) | Consent, votes, preference rows and prompt-group splitting |
| [sqlite_store.py](../alignserve/sqlite_store.py) | Transaction handling and deterministic connection closure |
| [feedback_learning.py](../alignserve/feedback_learning.py) | Train a copied reward head; evaluate against original |
| [replay.py](../alignserve/replay.py) | Replay public human-labeled preferences through feedback path |
| [artifact_io.py](../alignserve/artifact_io.py) | Atomic artifact and JSON writes |
| [integrity.py](../alignserve/integrity.py) | Verify bundled checkpoint checksums |
| [http_security.py](../alignserve/http_security.py) | Local HTTP security controls |
| [reporting.py](../alignserve/reporting.py) | Render aggregate evidence as visual HTML |
| [build_results.py](../scripts/build_results.py) | Load selected study's JSON files and generate HTML |
| [download_data.py](../scripts/download_data.py) | Fetch public preference data |
| [download_models.py](../scripts/download_models.py) | Fetch exact model revisions |
| [export_feedback.py](../scripts/export_feedback.py) | Export eligible local preferences when explicitly requested |
| [smoke_workbench.py](../scripts/smoke_workbench.py) | Live HTTP functional checks |
| [index.html](../alignserve/web/index.html) | Workbench interface |
| [workbench.js](../alignserve/web/assets/workbench.js) | Browser requests, control state and statistics |
| [workbench.css](../alignserve/web/assets/workbench.css) | Responsive presentation |
| [server.py](../alignserve/server.py), [feedback.py](../alignserve/feedback.py) | Separate early gateway and session assignment/feedback path |

### 3.3 Generated versus version-controlled files

| Directory | Purpose | Treatment |
|---|---|---|
| `artifacts/` | Bundled small reference adapters/head and manifest | Include reference artifacts |
| `results/` | Reference/published aggregate evidence | Include reviewed evidence |
| `docs/` | Documentation and reports | Include |
| `.venv/` | Installed Python packages | Ignore |
| `.cache/` | Downloads, temporary files and raw preference data | Ignore |
| `models/` | Base pretrained weights and tokenizer files | Ignore |
| `runs/` | Fresh experiments/checkpoints/raw comparison records | Ignore |
| `local_runs/` | Feedback database and candidate head | Ignore; private by default |
| `replay_runs/` | Isolated replay output | Ignore |

The guide adds documentation only. It does not change training, serving, dependencies or measured results.

## 4. Environment and model lifecycle

### 4.1 Dependency isolation

The bootstrap checks for 64-bit Python 3.12, constructs a project-local virtual environment using `venv.EnvBuilder(with_pip=True)`, and invokes its interpreter for package installations and tests. Dependencies are pinned by requirements and constraints; the setup/start scripts configure caches and temporary storage under the project's ignored directory using process-local environment variables.

The host interpreter runs the bootstrap, but package installation occurs in the venv. A venv isolates Python dependencies; it is not a separate OS or a guarantee that every platform is supported.

### 4.2 Model loading

`scripts/download_models.py` uses these exact revisions:

| Model | Pinned revision |
|---|---|
| SmolLM2-135M-Instruct | `12fd25f77366fa6b3b4b768ec3050bf629380bac` |
| SmolLM2-360M-Instruct | `a10cc1512eabd3dde888204e902eca88bddb4951` |

It fetches configuration/tokenizer JSON and safetensors weights and records the revision locally. The essential loader in `model.py` is:

~~~python
def load(root, name=SMALL, implementation="sdpa"):
    path = Path(root) / name
    tokenizer = AutoTokenizer.from_pretrained(
        path, local_files_only=True, trust_remote_code=False
    )
    model = AutoModelForCausalLM.from_pretrained(
        path,
        local_files_only=True,
        dtype=torch.float32,
        attn_implementation=implementation,
        use_safetensors=True,
        trust_remote_code=False,
    ).eval()
    model.requires_grad_(False)
    return model, tokenizer
~~~

The path identifies the selected model. The tokenizer loads its token vocabulary and chat formatting. The model loads pretrained weights in FP32, selecting the requested attention implementation, from local safetensors. Evaluation mode changes training-sensitive modules such as dropout; freezing parameters disables their gradients. New trainable adapters may still be differentiated through the frozen network.

### 4.3 Operating profiles

| Profile | Capabilities |
|---|---|
| Offline evidence | Read the HTML dashboard without Python or models |
| Small | 135M baseline, same-model rejection, sampled comparisons and feedback learning |
| Full | Also 360M baseline, model blend, adaptive escalation and full benchmark workflow |

See the README for hardware planning estimates. The full profile needs enough memory for two models, working buffers and other processes. Supported platforms and throughput depend on the system. Initial packages/models and optional dataset require downloads; normal local inference needs no hosted LLM service or API key.

At application startup, `runtime.load_service` checks the bundled artifact manifest, loads 135M, attaches adapters, restores the bundled DPO checkpoint, loads the original reward head, optionally loads 360M, and loads an existing candidate reward head from the local runs directory if present. The FastAPI lifespan preserves loaded models until shutdown.

**Important:** the default live workbench loads bundled reference artifacts from `artifacts/`. Transforming or reproducing a study in a fresh `runs/` directory does not automatically replace those artifacts. Live scores therefore need not equal scores from the separately recorded Windows study.

## 5. Preference data and experimental design

### 5.1 What is a preference pair?

The experiment uses public human-labeled Anthropic HH-RLHF helpful-base preference pairs. Each pair consists of a common history and two final responses:

$$
(x,y_w,y_l)
$$

Here x is shared input, y_w the preferred completion and y_l the rejected completion.

**Illustration, not a recorded example:**

| Input/label | Text |
|---|---|
| Prompt | Why does ice float on water? |
| Preferred | Ice's crystalline structure makes it less dense than liquid water. |
| Rejected | Ice floats because all frozen objects are lighter than water. |

The label establishes relative preference for the pair. It is not a universal correctness guarantee.

### 5.2 Parsing and normalizing input

`extract` uses `rpartition("\n\nAssistant:")` on chosen and rejected strings. It discards missing delimiters, different histories, empty replies and identical replies. Consequently, training compares two final completions for the same input history.

The grouping helper is:

~~~python
def prompt_id(prompt):
    return hashlib.sha256(
        " ".join(prompt.lower().split()).encode()
    ).hexdigest()
~~~

Lowercasing and collapsing whitespace creates a normalized history; SHA-256 produces a deterministic group key. It is not semantic deduplication or anonymization.

### 5.3 Group separation and evaluation

`read_pairs` reads validated records, permutes them using a seeded generator and supplies bounded candidate samples (3,000 train, 2,000 test). `split_pairs` removes candidate training groups appearing in the test sample and assigns whole remaining groups to validation using a deterministic hash modulo rule. Exact normalized histories do not cross these reward fit/validation/test partitions.

The policy updates use rows after the reward-fit slice, so exact fit rows are not reused. This row-level separation does not guarantee that reward-fit and policy-training histories are themselves disjoint groups. The policy evaluation still uses held-out test pairs. Semantic paraphrases may remain across partitions.

| Recorded setting | Value |
|---|---|
| Reward training pairs | 128 |
| Validation pairs | 32 |
| Held-out test pairs | 64 |
| Total reward study pairs | 224 |
| Policy evaluation pairs | 24 (subset of held-out test pairs) |
| Reward fit epochs | 12 |
| SFT/DPO/RL updates | 12 / 10 / 4 |
| Torch/NumPy training seed | 31 |
| CPU threads | 4 |
| Runtime | Python 3.12.10; PyTorch 2.16.0+cpu; Transformers 5.27.1 |
| CPU identifier | GenuineIntel, Intel64 Family 6 Model 78 Stepping 3 |

Training updates parameters. Validation helps choose the reward-head checkpoint. Held-out test examples evaluate after fitting. Repeatedly tuning to the holdout invalidates its independence.

### 5.4 Reproducibility and uncertainty

Dataset SHA-256 hashes and the base-model revision are stored in `training_metrics.json`. Seeds and version records improve reproducibility, but floating-point computations, model generation and hardware can vary.

The grouped bootstrap resamples normalized history groups with replacement for 1,000 draws (seed 99). It divides the sum of sampled correctness values by sampled pair counts, obtaining an approximate 95% interval from the 2.5th and 97.5th quantiles. For the advantage over the length heuristic, the method bootstraps paired correctness differences from the same held-out rows. This is a pair-weighted group-resampled estimator, not evidence about all users.

## 6. Language modeling foundations

### 6.1 Tokenization and conditional probabilities

A token may be a word, word fragment, punctuation or special marker. A tokenizer maps text into model-specific integer IDs.

A decoder-only language model generates text by repeatedly predicting the next token. Its response probability factorizes:

$$
\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(y_t\mid x,y_{1:t-1})
$$

Here theta represents model parameters and $y_{1:t-1}$ is the preceding response prefix. For the first generated token it is empty.

**Illustration:** next-token probabilities 0.50, 0.80 and 0.60 combine to sequence probability 0.24. Products can become numerically tiny for long sequences, so the code works in log space:

$$
\ell_\theta(x,y)=\sum_{t=1}^{T}\log\pi_\theta(y_t\mid x,y_{1:t-1})
$$

A high model likelihood is not necessarily high factual correctness or user preference.

### 6.2 Logits and log-softmax

Logits are unnormalized vocabulary scores. For logits z, the probability and log-probability of token i are:

$$
p_i=\frac{e^{z_i}}{\sum_j e^{z_j}}
$$

$$
\log p_i=z_i-\log\sum_j e^{z_j}
$$

For batch size B, sequence length L and vocabulary V, model logits have shape [B, L, V].

### 6.3 Chat templates, response masks and context limits

`prompt_ids` converts the Human/Assistant history to role-tagged messages and invokes the tokenizer's chat template with a generation prompt. `encode_pair` tokenizes the reply and appends EOS (end of sequence). Its default training/reward limit is 96 total tokens, with at least 24 positions reserved for recent history when available. The interactive generator independently retains the last 256 prompt tokens and has a separate new-token cap.

`pack` builds padded token IDs, an attention mask and a response mask.

~~~text
Position:         0    1    2    3    4     5
Token:           P0   P1   Y0   Y1   EOS   PAD
Attention mask:   1    1    1    1    1     0
Response mask:    0    0    1    1    1     0
~~~

The prompt informs predictions but only response targets contribute to the relevant completion log-probability. Padding is excluded.

### 6.4 Line-by-line sequence log-probability calculation

The core operation in `model.py` is:

~~~python
def logps(model, batch):
    ids, attn, response = batch
    logits = model(
        input_ids=ids, attention_mask=attn, use_cache=False
    ).logits[:, :-1].float()
    chosen = logits.log_softmax(-1).gather(
        -1, ids[:, 1:].unsqueeze(-1)
    ).squeeze(-1)
    mask = response[:, 1:]
    return (chosen * mask).sum(-1), mask.sum(-1)
~~~

| Operation | Purpose | Shape/result |
|---|---|---|
| Unpack batch | Retrieve token IDs and masks | Three [B,L] tensors |
| Model forward pass | Compute vocabulary predictions | [B,L,V] |
| `use_cache=False` | Evaluate a complete sequence rather than serial cached generation | No decoding cache |
| `[:, :-1]` | Remove last prediction; position i predicts i+1 | [B,L-1,V] |
| `.float()` | Use FP32 for probability computation | Floating logits |
| `log_softmax(-1)` | Log-probabilities over vocabulary | [B,L-1,V] |
| `ids[:, 1:]` | Shift actual next-token targets | [B,L-1] |
| `unsqueeze(-1)` | Make target indices gather-compatible | [B,L-1,1] |
| `gather(-1, ...)` | Extract actual target token log-probabilities | [B,L-1,1] |
| `squeeze(-1)` | Remove singleton vocabulary dimension | [B,L-1] |
| `response[:, 1:]` | Align mask to targets | [B,L-1] |
| Masked sum | Exclude prompt/padding targets | Sequence log-probability per row |
| Mask count | Count completion targets | Token count per row |

SFT uses length-normalized completion loss; DPO uses summed completion log-probabilities; the common held-out policy evaluation uses length-normalized differences.

## 7. LoRA adaptation

### 7.1 Low-rank update

Full fine-tuning requires gradients and optimizer state for many parameters. LoRA freezes the original matrix and learns a factorized update:

$$
W'=W_0+\frac{\alpha}{r}BA
$$

For input width d_in and output width d_out:

$$
A\in\mathbb{R}^{r\times d_{in}},\qquad B\in\mathbb{R}^{d_{out}\times r}
$$

The original matrix has d_in times d_out values; the adapter introduces $r(d_{in}+d_{out})$ trainable values. This reduces trainable state, not the entire backbone memory requirement.

### 7.2 Code and gradient behavior

~~~python
self.base = base.requires_grad_(False)
self.a = nn.Parameter(torch.randn(rank, base.in_features) * 0.02)
self.b = nn.Parameter(torch.zeros(base.out_features, rank))
self.scale = alpha / rank
self.active = True
~~~

The forward pass is:

~~~python
y = self.base(x)
return y + (x @ self.a.T @ self.b.T) * self.scale if self.active else y
~~~

The first term is the original linear projection. The two matrix multiplications project down to rank r and back to the original output width. Default rank 8 and alpha 16 give a scale of 2. Because the B matrix initially contains zeros, the adaptation initially has no effect. B can receive a gradient even when A's initial gradient is zero; as B changes, A can learn.

`add_adapters` wraps query and value projections in the last four decoder blocks. `adapter_parameters` selects trainable parameters, `adapter_state` clones their values, `restore` copies a checkpoint back, and `adapters_off` temporarily disables adapters for consistent frozen reward features.

| Recorded statistic | Value |
|---|---:|
| Total model parameters including adapters | 134,576,448 |
| Trainable adapter parameters | 61,440 |
| Frozen parameters | 134,515,008 |
| Trainable share | 0.04565% |

$$
\frac{61440}{134576448}\times100\approx0.04565\%
$$

The reduction in trainable parameter count is substantial. It is not a claimed 99.95% reduction in total runtime memory, wall time or compute.


## 8. Neural reward modeling

### 8.1 A generator and a reward model solve different problems

A language model predicts the next token and generates a response. A reward model estimates a preference score for a completed candidate:

$$
r_\phi(x,y)\in\mathbb{R}
$$

Phi denotes the reward-head parameters. The raw scalar is not constrained to [0,1], is not a probability of user satisfaction, and has no universal quality threshold. A higher score means the fitted model assigns a stronger preference proxy to that candidate under its input encoding.

A separate pairwise probability can be constructed from **the difference** between two scores.

### 8.2 Neural architecture and frozen feature extraction

~~~text
Prompt + candidate response
             |
  Frozen 135M transformer (adapters disabled)
             |
       Last hidden states
             |
 Mean pool response-token positions, including EOS
             |
  LayerNorm(hidden width)
             |
  Linear(hidden width -> 64)
             |
           GELU
             |
       Linear(64 -> 1)
             |
       Scalar reward
~~~

The real head is:

~~~python
class NeuralReward(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)
~~~

LayerNorm normalizes features, the first linear layer maps the hidden width into a small trainable representation, GELU adds nonlinearity, and the final layer produces one unbounded score per item.

The feature extractor uses the transformer's last hidden state:

~~~python
h = backbone.model(
    input_ids=ids,
    attention_mask=mask,
    use_cache=False,
).last_hidden_state
~~~

Then it pools only response positions:

~~~python
(h * response.unsqueeze(-1)).sum(1) / response.sum(1, keepdim=True)
~~~

For H valid response positions and a hidden vector h_t at each position, mean pooling is:

$$
z=\frac{1}{H}\sum_{t=1}^{H}h_t
$$

The transformer is causal: each response-position representation includes preceding context. Pooling excludes prompt positions and padding but includes EOS. Feature extraction is performed under no-grad with adapters disabled; this keeps the head's feature space consistent even after updating the language-model policy. The head only receives the encoded/truncated view of the response, not necessarily every token of a long displayed completion.

`pair_embeddings` arranges data as preferred, rejected, preferred, rejected and returns the even and odd rows separately. Precomputing frozen embeddings reduces repeated backbone work during head training.

### 8.3 Bradley–Terry-style pairwise preference objective

For preferred reward r_w and rejected reward r_l, define the margin d:

$$
d=r_w-r_l
$$

$$
P(y_w\succ y_l\mid x)=\sigma(d),\qquad
\sigma(d)=\frac{1}{1+e^{-d}}
$$

The individual pair loss is negative log-likelihood of the preferred ranking:

$$
\mathcal{L}_{RM}=-\log\sigma(r_w-r_l)
$$

In `reward.py`:

~~~python
def pair_loss(rw, rl):
    return -torch.nn.functional.logsigmoid(rw - rl).mean()
~~~

The subtraction calculates preference margin; log-sigmoid maps this margin to log probability; negation produces a loss to minimize; mean aggregates the batch.

**Illustration:** r_w = 1.2 and r_l = 0.4.

- Margin d = 0.8.
- Sigmoid(d) is approximately 0.6900.
- Pair loss is approximately 0.3711.
- Reversing the scores produces d = -0.8 and loss approximately 1.1711.
- Equal scores give probability 0.5 and loss approximately 0.693147.

This probability belongs to a comparison, not a calibrated probability that an individual response is acceptable.

### 8.4 Calculus and gradient direction

Differentiate the loss with respect to its two scalar inputs:

$$
\frac{\partial\mathcal{L}_{RM}}{\partial r_w}=\sigma(d)-1
$$

$$
\frac{\partial\mathcal{L}_{RM}}{\partial r_l}=1-\sigma(d)
$$

For d = 0.8, the gradients are approximately -0.3100 and +0.3100. If the scores themselves could be updated by simple gradient descent with illustrative learning rate 0.1, preferred score would move from 1.2 to 1.2310 and rejected score from 0.4 to 0.3690. In the actual neural network, backpropagation applies the chain rule to head weights and biases instead of directly editing the scores.

The general gradient descent principle for a parameter w is:

$$
w_{\mathrm{new}}=w_{\mathrm{old}}-\eta\frac{\partial \mathcal{L}}{\partial w}
$$

AdamW uses adaptive moment estimates and decoupled weight decay rather than this simple unadapted step. The gradient example explains the objective's local direction, not the exact AdamW update.

### 8.5 How the reward head is fitted

`fit` computes frozen embeddings for 128 training pairs, 32 validation pairs and 64 held-out pairs, initializes a neural reward head and runs 12 epochs. It uses AdamW with learning rate 0.0003, weight decay 0.03 and batches of up to 16 pairs. Each epoch traverses a seeded random permutation of the training examples.

~~~python
opt.zero_grad()
loss = pair_loss(head(tr[0][idx]), head(tr[1][idx]))
loss.backward()
opt.step()
~~~

- Clear old gradients.
- Score the preferred and rejected features in the batch.
- Compute the pairwise objective.
- Backpropagate through the head.
- Update only trainable head parameters.

The full training-set loss and validation accuracy are logged after each epoch. When validation accuracy strictly improves, clone the head state. Restore the best validation checkpoint, then evaluate once on the held-out test pairs. A later epoch with lower training loss need not be the best checkpoint.

### 8.6 Accuracy and baseline

For margin m_i, a positive value earns one point, zero earns half a point, and a negative value earns zero.

$$
\mathrm{Acc}=\frac{1}{n}\sum_{i=1}^{n}
\left(\mathbf{1}(m_i>0)+\frac{1}{2}\mathbf{1}(m_i=0)\right)
$$

The length heuristic predicts the longer response (number of regex word tokens) as the preferred one. Equal lengths receive half credit. This tests whether the neural reward head offers something beyond a trivial preference for length, but it is only a weak baseline.

### 8.7 Recorded reward model results

| Epoch | Training loss | Validation accuracy | Checkpoint note |
| --- | --- | --- | --- |
| 1 | 0.668872 | 53.125% |  |
| 2 | 0.644764 | 53.125% |  |
| 3 | 0.619254 | 50.000% |  |
| 4 | 0.593288 | 53.125% |  |
| 5 | 0.564754 | 56.250% |  |
| 6 | 0.535704 | 56.250% |  |
| 7 | 0.506488 | 62.500% | Best validation |
| 8 | 0.477495 | 59.375% |  |
| 9 | 0.449183 | 59.375% |  |
| 10 | 0.421567 | 59.375% |  |
| 11 | 0.395433 | 59.375% |  |
| 12 | 0.369627 | 59.375% |  |

| Result | Value |
|---|---:|
| First recorded training loss (after epoch 1) | 0.668872 |
| Final training loss (after epoch 12) | 0.369627 |
| Training loss reduction | 44.74% |
| Best validation checkpoint | Epoch 7 |
| Best validation accuracy | 62.50% |
| Held-out reward accuracy | 64.0625% |
| Length heuristic accuracy | 53.90625% |
| Difference | +10.15625 percentage points |
| Reward accuracy 95% grouped bootstrap interval | 51.56% to 75.00% |
| Paired gain 95% grouped bootstrap interval | -3.91 to +24.22 percentage points |

The decrease is calculated as:

$$
100\left(1-\frac{0.369627}{0.668872}\right)\approx44.74\%
$$

The held-out head earns 41 equivalent correct rankings out of 64 when ties receive half credit. The length heuristic earns 34.5 equivalent correct rankings out of 64. The best validation checkpoint earns 20 equivalent correct rankings out of 32. The training loss decreases consistently; validation peaks at epoch 7, then falls to 59.375%. This is why final training loss is not used as evidence of the selected checkpoint's generalization.

The observed advantage is 64.0625 - 53.90625 = 10.15625 percentage points, not a relative gain of 10.16%.

**Interpretation:** the head learns to fit preference labels and shows a promising observed improvement over the length heuristic. However, the gain interval includes zero. The experiment cannot establish conclusive statistical superiority. Increasing sample size, stronger baselines and repeated seeds are necessary to assess this evidence.

**Source:** [training_metrics.json](../results/v2_study/training_metrics.json). For charts of these values, see the [Windows CPU study dashboard](experiments/windows-cpu-study.html).

## 9. Supervised fine-tuning

### 9.1 Why SFT?

Supervised fine-tuning (SFT) increases the model probability of desired target completions. In this implementation, the preferred completion alone is used for a supervised update. The model is not trained to reproduce rejected replies.

For a preferred response of T_w contributing completion tokens, the per-example loss is negative average log-probability:

$$
\mathcal{L}_{SFT}=-\frac{1}{T_w}\sum_{t=1}^{T_w}\log\pi_\theta(y_{w,t}\mid x,y_{w,1:t-1})
$$

This loss decreases when the assigned probability of actual preferred response tokens increases. It is averaged by the number of unmasked targets, including EOS.

### 9.2 Implementation walkthrough

The following is the relevant loop from `posttrain.train`, with surrounding logging omitted:

~~~python
opt = torch.optim.AdamW(adapter_parameters(model), lr=8e-4)

for i in range(sft_steps):
    p, c, r = train_rows[i]
    batch = pack([encode_pair(tok, p, c)], tok)
    opt.zero_grad()
    lp, n = logps(model, batch)
    loss = -(lp / n).mean()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        adapter_parameters(model), 1.0
    )
    opt.step()
~~~

| Line | Meaning |
|---|---|
| Construct optimizer | AdamW updates trainable adapters, not frozen base weights |
| Unpack p, c, r | Prompt, chosen, rejected; rejected unused in this objective |
| Encode and pack | Convert preferred example to token IDs and response mask |
| Clear gradients | Prevent unintended accumulation |
| Compute lp and n | Summed sequence log-probability and completion target count |
| Divide by n and negate | Mean token negative log-likelihood |
| Backpropagate | Differentiate the loss through model activations to adapters |
| Clip norm to 1.0 | Bound total gradient norm |
| Step optimizer | Update the trainable parameter values |

The recorded run executes 12 steps, each using one preferred pair's chosen completion, learning rate 0.0008 and gradient clipping norm 1.0. After evaluation, `adapter_state` snapshots this adapter as the reference for DPO and reward-guided RL.

### 9.3 What SFT does not establish

The SFT loop learns desirable text from preferred completions. It does not explicitly contrast rejected completions, train a reward head or prove preference accuracy gains. That motivates DPO and held-out evaluation.

## 10. Direct preference optimization

### 10.1 Why compare against a reference?

DPO learns from both preferred and rejected responses. It increases relative preference under the trainable policy compared with the fixed SFT reference. The reference encodes prior behavior and anchors the preference objective.

Let the trainable policy be pi_theta and the fixed reference pi_ref. Define:

$$
m_\theta=\ell_\theta(x,y_w)-\ell_\theta(x,y_l)
$$

$$
m_{\mathrm{ref}}=\ell_{\mathrm{ref}}(x,y_w)-\ell_{\mathrm{ref}}(x,y_l)
$$

$$
\Delta=m_\theta-m_{\mathrm{ref}}
$$

Then:

$$
\mathcal{L}_{DPO}=-\log\sigma(\beta\Delta)
$$

Equivalent ratio form:

$$
\Delta=\log\frac{\pi_\theta(y_w\mid x)}{\pi_\theta(y_l\mid x)}
-\log\frac{\pi_{\mathrm{ref}}(y_w\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
$$

Here the code uses **summed** completion log-probabilities, not the length-normalized policy evaluation margins described later.

### 10.2 Core code

~~~python
def dpo_loss(pc, pr, rc, rr, beta=0.2):
    return -F.logsigmoid(beta * ((pc - pr) - (rc - rr))).mean()
~~~

- pc: policy log-probability of the chosen completion.
- pr: policy log-probability of the rejected completion.
- rc: fixed reference log-probability of the chosen completion.
- rr: fixed reference log-probability of the rejected completion.
- Beta controls the scale of the reference-relative margin.

The training function clones SFT adapter parameters, encodes both replies per DPO example, precomputes reference log-probabilities under no-grad, then optimizes policy log-probabilities through the same LoRA parameters using AdamW at learning rate 0.0004 and gradient clipping norm 1.0. The recorded run has 10 DPO steps and beta 0.2. The reference scores remain fixed during those updates.

### 10.3 Initial loss of 0.693147

At the start of DPO the policy equals its SFT reference, so the margins are equal:

$$
\Delta=0,\qquad
-\log\sigma(0)=\log2\approx0.693147
$$

This is the correct initial numerical behavior. It is also a useful automated regression test.

**Illustration:** Suppose policy chosen/rejected log-probabilities are -5 and -7, reference probabilities are -6 and -7. The policy margin is 2, reference margin is 1, and the scaled difference is 0.2. DPO loss becomes approximately 0.5981. This is lower than the reference-equality value; it is not evidence that a real response is factually better.

DPO is an offline preference objective. It does not itself generate on-policy rollouts or need the separately trained reward head for its updates. Its connection to a KL-regularized preference objective does not mean it guarantees an arbitrary bound on policy drift.

## 11. Reward-guided reinforcement learning

### 11.1 Distinguish SFT, DPO and RL

| Method | Training signal | Policy samples new responses? | Reference |
|---|---|---|---|
| SFT | Preferred labeled completion | No | None in the supervised objective |
| DPO | Preferred/rejected labeled pair | No | Fixed SFT |
| Reward-guided RL | Learned reward of sampled completions | Yes | Fixed SFT |

The project implements a small REINFORCE-style policy-gradient experiment, not full PPO, not GRPO and not a production RLHF pipeline.

### 11.2 Policy sampling and reference penalty

At each recorded RL step, two completions are sampled from the current adapted model with a maximum of 16 new tokens. Temperature is 1, top-p is 1 and top-k is 0 for sampling. A frozen reward head evaluates both candidates.

Use the per-completion sampled log-probability difference:

$$
k_i=\ell_\theta(x,y_i)-\ell_{\mathrm{ref}}(x,y_i)
$$

The adjusted return is:

$$
G_i=r_i-\gamma k_i
$$

The code uses gamma = 0.02 (named beta in the implementation). The sample-group centered advantage is:

$$
A_i=G_i-\frac{1}{N}\sum_{j=1}^{N}G_j
$$

For the score-function update, advantages are treated as detached constants:

$$
\mathcal{L}_{RL}=-\frac{1}{N}\sum_{i=1}^{N}\mathrm{stopgrad}(A_i)\,\ell_\theta(x,y_i)
$$

The log-ratio is a sampled sequence quantity. Individual values and small sample means can be negative; they are not exact nonnegative KL divergence estimates. A finite group-mean baseline changes the scale/bias of the gradient estimator. The implementation is a bounded experiment.

### 11.3 Core code and data flow

~~~python
def reinforce_loss(logp, reference_logp, reward, beta=0.02):
    advantage = reward - beta * (
        logp.detach() - reference_logp.detach()
    )
    advantage = advantage - advantage.mean()
    return -(advantage.detach() * logp).mean()
~~~

`rl_step` first samples responses under no-grad, packs generated token IDs and response masks, and scores their text using the frozen head. It clones the current adapter, temporarily restores the fixed SFT reference to obtain reference log-probabilities without gradients, then restores the current adapter in a finally block. The current sampled sequence log-probabilities are recomputed with gradients. The training loop backpropagates the surrogate, clips adapter gradient norm at 1.0 and takes an AdamW step with learning rate 0.0002.

Detaching the rewards, penalty and centered advantages prevents backpropagation through the weighting term. The model is differentiated through its current sequence log-probability. Samples with positive centered advantage receive a gradient that tends to increase their likelihood; samples with negative advantage receive the opposite signal.

**Illustration:** suppose two returns are 0.8 and 0.2. Mean return is 0.5. Centered advantages are +0.3 and -0.3. With hypothetical log-probabilities -4 and -6, the surrogate is -0.3. The negative sign of the loss is not an error: unlike negative log-likelihood alone, a policy-gradient surrogate can be negative.

### 11.4 What RL is and is not optimizing

The reward model approximates the fitted preference signal. A policy can increase this score without improving independently evaluated quality; this is an example of reward-proxy optimization and potential reward hacking. The experiment does not recruit users, optimize measured retention, use a value network, or implement PPO clipping.

## 12. Post-training experiment results

### 12.1 Evaluation method

The same 24 held-out preferred/rejected pairs are evaluated at base, SFT, DPO and RL checkpoints. For each pair, the code computes length-normalized preference margin:

$$
m_i=\frac{\ell_\theta(x_i,y_{w,i})}{T_{w,i}}-\frac{\ell_\theta(x_i,y_{l,i})}{T_{l,i}}
$$

Dividing each response log-probability by its own unmasked token count limits the effect of raw sequence length. A positive margin predicts the preferred completion. Exact equality receives half credit.

$$
\overline{m}=\frac{1}{n}\sum_{i=1}^{n}m_i
$$

This is a different metric from scalar reward-head accuracy. It is also a different normalization from the DPO training loss.

| Checkpoint | Held-out accuracy | Mean normalized preference margin |
| --- | --- | --- |
| Base | 54.17% | 0.052367 |
| SFT | 54.17% | 0.053387 |
| DPO | 54.17% | 0.053676 |
| Reward-guided RL | 54.17% | 0.053535 |

### 12.2 Per-update training losses

| Update step | SFT loss | DPO loss |
| --- | --- | --- |
| 1 | 3.462144 | 0.693147 |
| 2 | 1.472049 | 0.693157 |
| 3 | 3.306972 | 0.691155 |
| 4 | 3.670705 | 0.703181 |
| 5 | 3.403828 | 0.697276 |
| 6 | 3.249953 | 0.702765 |
| 7 | 2.816566 | 0.697243 |
| 8 | 3.172715 | 0.693631 |
| 9 | 2.930990 | 0.703569 |
| 10 | 3.175481 | 0.694123 |
| 11 | 2.285085 | — |
| 12 | 2.853287 | — |

The SFT and DPO loss values are per-example update logs, not losses over one identical evaluation batch at every step. Different examples and lengths can cause fluctuations. The DPO first-step loss is the expected 0.693147 because the reference and policy initially agree. The remainder does not constitute evidence of convergence.

Recorded reward-guided updates:

| Update | Mean sampled reward | Reward standard deviation | Mean sampled log-ratio | Surrogate loss |
| --- | --- | --- | --- | --- |
| 1 | 0.530841 | 0.202598 | 0.031021 | -1.474956 |
| 2 | 0.313009 | 0.448078 | 0.018116 | 2.330118 |
| 3 | 0.788067 | 0.040793 | 0.008583 | 0.631442 |
| 4 | 0.387776 | 0.081198 | 0.010519 | 1.013960 |

Reward mean is the mean score of two sampled responses. Reward standard deviation is the population standard deviation over those two scores (unbiased=False). Sampled log-ratio mean is the mean policy-minus-reference sequence log-probability on those samples. The loss is the signed surrogate used to produce a gradient, not a prediction error or accuracy. Four samples of training-update statistics cannot establish a trend in human preference.

### 12.3 Interpretation

All four stages achieve the same held-out preference accuracy, 54.1667% (13 equivalent correct rankings of 24). Mean margins change slightly, but no measured improvement in ranking generalization is established. The largest observed margin is after DPO; the RL margin is marginally lower. The pipeline demonstrates actual optimization and a working evaluation procedure, not proof of superior policy quality.

The recorded training-stage elapsed time is 199.6059 seconds. It starts after the base model has loaded and covers reward feature extraction/head fitting and policy post-training, including their recorded evaluations and artifact writes. It is not one-request inference latency or runtime per optimizer step.

The script writes `reward_head.pt`, `sft_adapter.pt`, `dpo_adapter.pt` and `rl_adapter.pt` along with training metadata. It saves stages separately so that different objectives can be assessed. None should be selected as a production improvement solely from these numbers.

## 13. Inference and serving strategies

### 13.1 Response generation

`sample_ids` in `inference.py` applies the chat template, keeps the most recent 256 prompt tokens, constructs a one-row input tensor and calls `model.generate` under no-grad. A baseline call uses greedy decoding (do_sample=False). A sampled alternative uses temperature 1, top-p 1 and top-k 0. KV caching is enabled by default.

The model can terminate before the interactive token cap. Its generated suffix is decoded with special tokens skipped; the count is based on generated token IDs, not words or characters.

~~~python
@dataclass
class Reply:
    model: str
    text: str
    tokens: int
    seconds: float
~~~

`generate` times the generation operation using `time.perf_counter()`, returning the text, model label, generated-token count and elapsed seconds. The timed region includes the token preparation and decode in `sample_ids`; separate microbenchmarks use a prepared input tensor.

### 13.2 Five serving policies

| Display name | Internal identifier | Selection behavior |
|---|---|---|
| 135M baseline | small | One small-model greedy response |
| 360M baseline | large | One large-model greedy response |
| Reward rejection (135M) | reject | Score small response; if low, sample a second small response |
| Alternating model blend | blend | Alternate 135M and 360M between turns |
| Adaptive escalation | adaptive | Score small response; if low, also generate a large response |

Baselines still receive a learned reward for research instrumentation. The 360M candidate is evaluated using the same reward head and frozen 135M backbone, rather than a separate model-specific reward scale.

### 13.3 Bounded rejection sampling

~~~mermaid
flowchart TD
    A["Prompt and history"] --> B["Generate 135M candidate 1"]
    B --> C["Score candidate 1"]
    C --> D{"Reward below threshold?"}
    D -->|No| E["Return candidate 1"]
    D -->|Yes| F["Sample 135M candidate 2"]
    F --> G["Score both candidates"]
    G --> H["Return candidate with greater reward"]
~~~

The relevant shared path in `live_policy.respond` is:

~~~python
if strategy in ("adaptive", "reject"):
    attempts.append(gen(0))
    scores = score(
        reward_model, reward_tok, head, prompt, [attempts[0].text]
    )
    if scores[0] < threshold:
        attempts.append(
            gen(1) if strategy == "adaptive" else gen(0, True)
        )
        scores = score(
            reward_model, reward_tok, head, prompt,
            [a.text for a in attempts]
        )
~~~

This first generates a small response, evaluates it and optionally generates one alternative. If the branch fires, both responses are scored again. The loop is bounded to two attempts.

The selected index is:

~~~python
win = max(range(len(attempts)), key=lambda i: scores[i])
~~~

The highest reward wins; an exact tie chooses the earlier candidate due to the behavior of max over the ordered indices. The selected response can still be below the threshold. The threshold is a trigger for additional generation, not a minimum acceptable quality guarantee.

**Illustration using observed UI reward scores from an earlier run, separate from the Windows study:**

| Candidate | Reward | Generated tokens |
|---|---:|---:|
| First 135M response | 1.364 | 48 |
| Second sampled 135M response | 1.338 | 48 |

At a threshold of 10, the first score is below threshold so a second response is generated. The first response still wins because 1.364 is larger than 1.338. The user sees one selected answer but total generated token work is 96.

At a threshold of -10, if the first score is 1.364, no second candidate is required. The first response is returned and work is 48 tokens. Reward scores are unbounded; even a threshold of 10 is just a practical forced-branch test when the first reward really is below it.

This explains why visual text can appear unchanged while measured latency and token work increase.

### 13.4 Adaptive escalation

Adaptive escalation shares the same branch condition, but the second attempt uses 360M. The larger model is not automatically selected. Both responses are scored, and the higher-scoring candidate is returned. If the 360M response loses, the generation work still occurred.

The strategy requires the full profile. Otherwise the service rejects the request and the application disables that option.

### 13.5 Alternating model blending

The implementation uses:

~~~python
if strategy == "blend":
    return turn % 2
~~~

Turn indices are zero-based. The first turn uses 135M, the second 360M, the third 135M, and so on. In a new conversation the index restarts. Each model receives accumulated conversation text, subject to the prompt token limit.

**Illustrative sequence:**

| User turn | Prompt | Model |
|---:|---|---|
| 1 | How can I grow basil indoors? | 135M |
| 2 | How often should I water it? | 360M |
| 3 | Why might its leaves turn yellow? | 135M |
| 4 | What should I change? | 360M |

Model blending here means alternating separate model instances over one conversation. It does not merge model weights, average logits, transfer the same KV cache between models or implement a learned router.

### 13.6 Accounting for inference work

The response contains:

- `selected` and `selected_index`: returned candidate and position.
- `attempts`: each generated response, its model, time, token count and score.
- `generated_tokens`: sum across all attempts, including discarded replies.
- `policy_seconds`: wall-clock time from start of selection to selected result, including generation and scoring.
- `threshold`: configured branch trigger.

For n policy decisions, with k_i attempts for decision i, and T_ij generated tokens in attempt j:

$$
\mathrm{TPS}_{policy}=
\frac{\sum_{i=1}^{n}\sum_{j=1}^{k_i}T_{ij}}
{\sum_{i=1}^{n}t_i}
$$

Aggregate policy throughput differs from a fixed-length generation microbenchmark because it includes all attempts and reward evaluation. More generated tokens per second need not mean more useful selected tokens or better user experience.

## 14. Inference performance engineering

### 14.1 Transformer attention

Given queries Q, keys K and values V:

$$
\mathrm{Attention}(Q,K,V)=\mathrm{softmax}
\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

The dot product gives query-key compatibility, scaling controls magnitude, softmax normalizes attention weights, and multiplication by V aggregates information. Causal masking limits attention to the available prefix.

CPU eager attention is the explicit implementation and SDPA is the scaled dot-product attention interface/backend selection used by the transformer library. CPU SDPA does not mean that a GPU FlashAttention kernel was used.

### 14.2 KV caching

Autoregressive decoding adds one token at a time. Without caching, key and value representations for preceding tokens are repeatedly computed during generation. With caching, previously computed K and V representations are reused and new ones appended. The new token still attends to previous tokens; attention itself is not eliminated.

~~~text
Decoding step      Without KV cache          With KV cache
1                  Compute prefix K,V        Compute prefix K,V; store
2                  Recompute prefix + new    Reuse prefix; compute new
3                  Recompute longer prefix   Reuse stored K,V; append
...
~~~

Approximate cache storage for batch B, layers L, sequence length T, H_kv key/value heads, head dimension d_h and b bytes per scalar:

$$
M_{KV}\approx2BLTH_{kv}d_hb
$$

The factor 2 accounts for separate keys and values. Caching trades memory for avoided recomputation; actual memory also includes metadata, allocator behavior, model weights and temporary buffers.

### 14.3 Dynamic INT8 quantization

A conceptual symmetric scalar quantization is:

$$
q=\mathrm{clip}\left(\mathrm{round}\left(\frac{w}{s}\right),-128,127\right)
$$

$$
\hat w=sq
$$

Here w is a floating weight, s a scale and q the integer approximation. Rounding introduces numerical error; real backend scale/zero-point and kernel choices can be more complex.

The actual benchmark uses dynamic quantization:

~~~python
q = torch.ao.quantization.quantize_dynamic(
    model, {torch.nn.Linear}, dtype=torch.qint8, inplace=False
)
~~~

Supported linear weights are quantized, activations are quantized during computation where applicable, and other components (including embeddings) remain floating-point. The base model is preserved because the call is not in-place. A changed token sequence is possible, and acceleration depends on hardware/backend and workload. The API used here emitted deprecation warnings in verification; future versions may require migration.

### 14.4 Controlled benchmark methodology

`bench.py` loads the unadapted 135M base model for the runtime microbenchmark and compares:

1. FP32 SDPA, cache enabled.
2. FP32 SDPA, cache disabled.
3. FP32 eager attention, cache enabled.
4. Dynamic INT8, cache enabled.

It uses a prepared fixed input (109 prompt tokens in the recorded run), 12 minimum/maximum generated tokens, greedy decoding, seed 51, four CPU threads, one warm-up per measurement configuration and three serial measured repeats. A separate one-token call is timed during each repetition. Model loading is excluded.

`timed_generate` uses `time.perf_counter()` around `model.generate` and returns only the generated token IDs and elapsed time. `measure` records the median generation time and calculates throughput from the fixed output count divided by that median. `size_bytes` saves the state dictionary to a temporary file and measures bytes; it does not measure peak process RAM.

| Configuration | Median generation (s) | Throughput (tokens/s) | One-token median (s) | Measured generation repetitions (s) |
| --- | --- | --- | --- | --- |
| FP32 SDPA + cache | 1.747892 | 6.865411 | 0.474992 | 1.510248, 1.784169, 1.747892 |
| FP32 SDPA, no cache | 3.616837 | 3.317816 | 0.292815 | 3.710290, 3.613968, 3.616837 |
| FP32 eager + cache | 1.229967 | 9.756362 | 0.310889 | 1.229967, 1.225183, 1.237754 |
| Dynamic INT8 + cache | 1.260578 | 9.519443 | 0.351171 | 1.329220, 1.122405, 1.260578 |

### 14.5 Reading the inference statistics

For an identical fixed-length generation workload:

$$
\mathrm{TPS}=\frac{T_{\mathrm{generated}}}{t_{\mathrm{median}}}
$$

For cached SDPA, 12 / 1.747892 = 6.8654 tokens/s.

**KV cache speedup:**

$$
\frac{6.865411}{3.317816}\approx2.069
$$

The matching time ratio is 3.616837 / 1.747892. Cached SDPA was about 2.07 times as fast in throughput as uncached SDPA, with identical generated token IDs.

**Cached eager versus cached SDPA:**

$$
\frac{9.756362}{6.865411}\approx1.421
$$

The eager backend outperformed SDPA for this CPU workload, with identical token IDs. This illustrates the importance of measuring actual backends rather than assuming one is universally fastest.

**INT8 versus cached FP32 SDPA:**

$$
\frac{9.519443}{6.865411}\approx1.387
$$

INT8 was about 1.39 times the throughput of cached SDPA but approximately 2.43% lower throughput than cached eager. Always identify the baseline configuration.

**Serialized model size:**

| State format | Bytes | Decimal MB |
|---|---:|---:|
| FP32 | 538,167,007 | 538.167 |
| Dynamic INT8 | 248,137,617 | 248.138 |

$$
100\left(1-\frac{248137617}{538167007}\right)\approx53.89\%
$$

This is state serialization size, not measured peak RAM, shipping archive size, GPU VRAM or speedup. Decimal MB means bytes divided by 1,000,000.

**One-token call median:** the separate one-token generation call is a proxy for initial generation cost. It is not streaming time-to-first-token measured on a real serving connection. The cached configuration can have more overhead at one token yet win in longer decoding.

**Token equivalence:** the cache-on/off and eager/cache token equality flags are true. INT8 positional token match fraction is 0.0 (0 of 12 positions) for the recorded completion. Exact token match measures numerical output equivalence for this input, not semantic quality or factual accuracy. Neither degradation nor quality parity can be concluded.

**Interpretation:** the benchmark provides concrete CPU engineering evidence for the tested configurations. Three repetitions, one prompt and a 12-token completion are insufficient for production tail latency, concurrent throughput, energy or actual cloud cost conclusions.

## 15. Conversation and calibrated routing studies

### 15.1 Original conversational pilot

After the separate base-model microbenchmark, `bench.py` installs the run's DPO adapter in 135M, loads the unmodified 360M model, restores the trained reward head and warms both models. `evaluate_conversations` runs each serving policy against two scripted three-turn conversations (growing basil on a windowsill and planning a weekend picnic). Each policy is evaluated for six turns with a 12-new-token cap and threshold zero.

The selected response enters subsequent history; the user messages are fixed but histories can differ across policies. These are scripted conversations, not measured user engagement.

| Policy | Turns | Candidates | Mean generator time (s) | Mean policy time (s) | Mean tokens | Mean reward |
| --- | --- | --- | --- | --- | --- | --- |
| 135M baseline | 6 | 6 | 1.0645 | 1.4311 | 12.0 | 0.747397 |
| 360M baseline | 6 | 6 | 1.9527 | 2.1879 | 12.0 | 0.368839 |
| Alternating blend | 6 | 6 | 1.3502 | 1.5832 | 12.0 | 0.614105 |
| Adaptive escalation | 6 | 6 | 1.0522 | 1.2856 | 12.0 | 0.747397 |
| Reward rejection | 6 | 6 | 1.0568 | 1.2916 | 12.0 | 0.747397 |

The learning-based reward and the mean generator time are different from policy latency, which includes scoring. Each policy generated six total candidates and averaged 12 generated tokens per turn. Blending selected 135M four times and 360M twice because each three-turn conversation restarts with the small model.

Blending versus large:

$$
100\left(1-\frac{1.5831547}{2.1879317}\right)\approx27.64\%
$$

Blending versus small:

$$
100\left(\frac{1.5831547}{1.4311164}-1\right)\approx10.62\%
$$

Blending had 27.64% lower mean policy latency than the large baseline, but 10.62% higher latency than the small baseline. Its reward lies between the two baselines on this pilot.

### 15.2 The zero-threshold experimental limitation

The original test threshold was zero. All initial small-model responses in the pilot met it. Adaptive escalation and rejection therefore generated no additional alternatives. They selected the same small-model replies and the same mean reward. The small timing differences between these equivalent decisions reflect measurement variability, not established routing speedup.

This is a research design issue rather than a failed conditional statement. A forced-branch functional check is useful, but a research threshold should instead be calibrated separately from evaluation.

### 15.3 Calibration protocol

`routing_probe.py` uses a separate seed (53), four calibration prompts and two new two-turn evaluation conversations (an indoor hobby and planning a nature walk). The small model first generates one 12-token response per calibration prompt. The median learned reward becomes a threshold.

| Calibration prompt | First response reward |
| --- | --- |
| How can I keep a notebook organized? | 0.655010998 |
| Explain one way to save water at home. | -0.163986847 |
| What are two ways to prepare for a spoken presentation? | 0.509090841 |
| Give a simple recipe idea using beans. | 0.385442257 |

Sorted rewards have middle values 0.3854422569 and 0.5090908408:

$$
\tau=\frac{0.3854422569+0.5090908408}{2}\approx0.447267
$$

The threshold is then held fixed for fresh test turns. This does not optimize the threshold for a target latency, cost or human satisfaction level; it is a simple exploratory rule.

### 15.4 Calibrated routing results

| Policy | Turns | Extra turns | Candidates | Extra candidate rate | Mean policy time (s) | Mean reward |
| --- | --- | --- | --- | --- | --- | --- |
| 135M baseline | 4 | 0 | 4 | 0.00% | 1.208846 | 0.248255 |
| Adaptive escalation | 4 | 3 | 7 | 75.00% | 2.814450 | 0.275820 |
| Reward rejection | 4 | 3 | 7 | 75.00% | 2.369940 | 0.428739 |

The extra candidate rate is the fraction of decisions that invoked a second generation:

$$
\mathrm{ExtraCandidateRate}=\frac{n_{extra}}{n_{total}}
$$

For either adaptive or rejection, three of four turns required a second attempt:

$$
\frac{3}{4}\times100=75\%
$$

Here n_extra counts turns with a second generated candidate and n_total counts all evaluated turns. The total of seven candidates is four initial candidates plus three alternatives. Adaptive selected 360M only once, despite generating it three times. Rejection selected a sampled small alternative twice and the initial small candidate twice.

| Derived comparison vs small baseline | Adaptive escalation | Reward rejection |
|---|---:|---:|
| Absolute mean reward delta | +0.02757 | +0.18048 |
| Mean latency ratio | 2.33× | 1.96× |
| Extra candidate rate | 75% | 75% |

A positive reward difference is a change on the learned proxy scale, not a percentage improvement in quality or probability. Rejection gave a stronger proxy score change at lower measured mean latency than adaptive in this tiny trial; both cost more time than one small generation.

**Inference:** on the recorded workload, reward-based selection exposed a measurable reward/compute trade-off. Because the same learned evaluator selects and scores candidates, higher selected reward is partly expected when taking the maximum. Independent human ratings of the calibrated trial are missing. Thus, it is not established that rejection or escalation improved human preference.

### 15.5 Forced-branch smoke results

The routing script additionally executes one separate request per conditional strategy with a deliberately infinite threshold, asserting two candidates. This is not an application threshold (the API bounds thresholds to finite values).

| Strategy | Turns | Extra turns | Candidates | Mean time (s) | Mean reward | Selected |
| --- | --- | --- | --- | --- | --- | --- |
| Adaptive escalation | 1 | 1 | 2 | 3.124132 | 0.518042 | 135M |
| Reward rejection | 1 | 1 | 2 | 2.384358 | 0.518042 | 135M |

Both selected the first 135M candidate in this smoke check. Those numbers validate the branch, not the general effectiveness of a threshold or serving policy. They are excluded from the calibrated policy summaries.

## 16. Blinded preference evaluation

### 16.1 Why a separate evaluation?

A reward head cannot independently validate decisions optimized to maximize its own score. The project therefore exports randomized response comparisons with hidden strategy identity. A reviewer can judge each history-plus-response pair without seeing the answer key, model identity or reward values.

### 16.2 Review data flow

`review.py` reads `conversation_records.json` from the **original conversation pilot**. It matches strategy outputs using conversation and turn indices, retains each candidate's full context, and randomly assigns sides with seed 59.

- `blind_review.csv` includes id, history_A, response_A, history_B, response_B, winner_A_B_TIE and reason.
- `review_key.csv` maps each id to target, baseline and target_side. Keep it hidden until the ratings are complete.

A legitimate reviewer reads the histories and completions, uses A or B for a meaningful preference, and uses TIE when neither is meaningfully preferred. Consider correctness, relevance, completeness, instruction following and clarity. Do not reward verbosity by default. Leave the generated IDs, text and headers unchanged.

`scripts.score_review` checks IDs and validates that every review row has A, B or TIE. The target wins when the selected side matches the hidden target side; a tie remains a tie.

### 16.3 Win-rate calculation and recorded results

$$
\mathrm{WinRate}=\frac{W+0.5D}{W+L+D}
$$

W is target wins, L losses, D ties. The denominator counts all comparisons. This tie-adjusted rate differs from strict wins divided by all decisions.

| Target vs baseline | Wins | Losses | Ties | Strict win rate | Half-tie adjusted rate |
| --- | --- | --- | --- | --- | --- |
| blend vs small | 1 | 2 | 3 | 16.67% | 41.67% |
| blend vs large | 4 | 0 | 2 | 66.67% | 83.33% |
| adaptive vs small | 0 | 0 | 6 | 0.00% | 50.00% |
| reject vs small | 0 | 0 | 6 | 0.00% | 50.00% |

For blending versus 360M, (4 + 0.5 times 2) / 6 = 5/6 = 83.33%. Strict wins were four of six, or 66.67%.

For adaptive and rejection versus 135M, the 50% adjusted rate is six ties, not three wins and three losses. Both strategies failed to trigger a second candidate at the initial zero threshold, so the all-tie outcome is consistent with equivalent outputs.

There are 24 completed recorded ratings, six per comparison category. Reviewer independence/provenance and inter-rater agreement are not established. The original 12-token cap can truncate answers, and turns from the same conversation are correlated. This is a descriptive pilot review, not a controlled large user experiment. The ratings do not cover the separate calibrated routing probe.

A stronger study would recruit independent reviewers, blind condition identities, define a rubric before evaluation, use longer responses, report reviewer agreement, account for repeated conversation groups and report uncertainty.

## 17. Feedback learning and reward-head versioning

### 17.1 Feedback versus post-training

Feedback training updates the small reward evaluator. It does not update the generative model's LoRA adapter or pretrain a new large language model. The effect of a changed head is on response selection and the branch decisions that consume its scores.

~~~mermaid
flowchart TD
    A["Enable consent before comparison"] --> B["Generate candidates"]
    B --> C["Blind A/B or ordered retry"]
    C --> D["Record eligible comparison"]
    D --> E["Vote once"]
    E --> F{"Non-tie usable preference?"}
    F -->|No| G["Exclude from fit pairs"]
    F -->|Yes| H["Chosen/rejected pair with source"]
    H --> I{"At least 12 distinct groups?"}
    I -->|No| J["Collect more eligible prompts"]
    I -->|Yes| K["Grouped train/validation/test split"]
    K --> L["Clone and train reward head"]
    L --> M["Compare baseline and candidate"]
    M --> N["Manually select reward version"]
~~~

### 17.2 Interaction modes and consent

| Mode | Generation | Preference meaning |
|---|---|---|
| Conversation + inference | Serving policy generates and selects automatically | No normal chat text stored in the feedback journal |
| Blind preference comparison | Full uses 135M vs 360M; small uses greedy vs sampled 135M; A/B randomized | Direct comparison preference |
| Retry | Original greedy 135M vs sampled 135M in order | Weak interaction-derived preference affected by order/novelty |

Blind and retry modes are separate from the serving-strategy selection path: they generate their own comparison candidates. During comparison generation, consent must be enabled to persist eligible text; a vote also requires consent. Missing consent, identical/empty responses or a repeated vote do not create a usable new pair. A TIE can be recorded but is excluded from chosen/rejected training. A vote may continue the conversation using the selected response.

This local application records explicit preferences (and an ordered retry proxy), not implicit retention labels or a real production user population.

### 17.3 Storage and candidate training

`InteractionStore` persists the unique comparison ID, prompt, two replies, source and vote in local SQLite. Parameterized SQL statements and a one-vote condition prevent duplicate rating of an existing comparison. The stats report consented comparisons, votes, usable non-tie pairs, distinct normalized prompt-history groups and signal-source counts.

`grouped_split` sorts deterministic normalized group hashes and assigns distinct groups to partitions. Minimum 12 groups yields 8 train, 2 validation and 2 held-out groups. This is an engineering safety threshold, not a scientifically adequate sample size. `train_candidate` limits each partition to 64 rows, clones the original head, then applies six fixed epochs of pairwise preference training using AdamW (learning rate 0.0001, weight decay 0.01, mini-batches of up to eight pairs, default seed 73).

The original head remains frozen and is not overwritten. Candidate state and metrics are written under `local_runs/`; no automatic promotion is performed. Baseline and candidate validation and held-out ranking accuracies are computed on the same corresponding groups. Repeated training/inspection of the same holdout requires new groups for a valid subsequent study.

### 17.4 Earlier public-preference replay result

The earlier reference replay used existing public labeled preferences, not new recruited users, and separate storage from live feedback. It exercises the full event-to-training path.

| Candidate training epoch | Training loss |
| --- | --- |
| 1 | 0.587477 |
| 2 | 0.571300 |
| 3 | 0.555394 |
| 4 | 0.540187 |
| 5 | 0.525492 |
| 6 | 0.511303 |

The replay used 16 distinct groups (10 fit, 3 validation, 3 held-out), six fixed epochs and seed 73. Baseline and candidate both achieved 33.33% validation accuracy and 66.67% holdout accuracy. Candidate training loss declined from 0.587477 to 0.511303. These are **training loss values**, not holdout loss values. The replay validates the learning loop and separation; it does not show a ranking accuracy improvement.

Source: [reference feedback replay metrics](../results/feedback_replay_metrics.json). Keep this result separate from the newer Windows CPU study, which did not establish new live feedback outcomes.

### 17.5 Privacy and versioning

Normal chat is not written to the preference store. Opted-in comparison text is stored locally before voting; withdrawing consent later does not retroactively remove stored comparisons. Use non-sensitive test prompts, keep the ignored feedback data out of Git, and only remove local feedback/checkpoints deliberately after stopping the server and preserving anything needed. See [SECURITY.md](../SECURITY.md).


## 18. Application architecture and engineering

### 18.1 Request-to-response lifecycle

~~~mermaid
sequenceDiagram
    participant Browser
    participant API as FastAPI
    participant Service as WorkbenchService
    participant Runtime as LocalRuntime
    participant Policy as Generation and reward
    Browser->>API: POST /turn
    API->>API: Validate request contract
    API->>Service: turn(request)
    Service->>Service: Acquire lock and construct history
    Service->>Runtime: conversation(request, prompt, turns)
    Runtime->>Policy: respond(models, head, strategy, threshold)
    Policy->>Policy: Generate, score, optionally generate, select
    Policy-->>Runtime: Candidate traces and selected reply
    Runtime-->>Service: Result
    Service-->>API: Release lock and return
    API-->>Browser: JSON
    Browser->>Browser: Render conversation and live metrics
~~~

The FastAPI route accepts the validated request, passes it to the service and returns a structured result. The service constructs the history and checks model availability. The runtime selects the reward version and invokes the inference policy. In blind/retry modes it instead generates comparison candidates, returning A/B text and any eligible stored comparison ID. A subsequent vote request saves that preference when consent and ID are valid.

### 18.2 API surface and bounded inputs

| Method/path | Purpose |
|---|---|
| GET / | Serve the workbench |
| GET /research | Serve earlier static evidence in `docs/index.html` |
| GET /status | Profile, models, candidate availability, feedback and operation counts |
| POST /turn | Conversation inference or comparison generation |
| POST /vote | Record an eligible A/B/TIE rating |
| POST /train | Train candidate reward head if data prerequisites are satisfied |
| GET /assets/... | Local JavaScript and CSS |

The Pydantic contracts disallow unknown fields. History is limited to 24 messages, new message to 1–1,000 characters, output cap to 8–96 tokens per candidate, and reward threshold to finite values from -10 to 10. The app's default threshold is 0.4519 from the reference configuration, not the initial Windows conversation pilot threshold zero or the separately calibrated Windows threshold 0.4472665489.

### 18.3 Why controls are disabled

In small profile, the 360M baseline, model blend and adaptive escalation require an unavailable larger model. A candidate reward version requires an existing candidate. The train button requires at least 12 distinct consented usable non-tie history groups. Controls may also be temporarily busy during generation or training.

These requirements are enforced on the server; simply enabling a browser control does not supply a missing model or create valid preferences. A usable interface explains the prerequisites while preserving correct logic.

### 18.4 Reliability and separation of responsibilities

- HTTP routes validate and delegate; training math resides in model/reward/post-training modules.
- The service accepts runtime and store dependencies via protocols, enabling model-free tests.
- A single lock serializes model operations. Busy requests can return HTTP 503 rather than allowing conflicting state changes.
- Invalid input is rejected with HTTP 422; unavailable candidate and conflicting vote conditions use HTTP 409. Unexpected model errors use controlled client messages and local log information.
- SQL parameters, transactions and deterministic connection closure protect persistence invariants.
- Candidate artifacts and report generation use atomic writes; bundled checkpoint checksums are verified on load.
- Checkpoint weights-only loading, local pretrained safetensors and disabled remote code reduce unnecessary execution risks.
- Ruff lint/formatting, pinned requirements and tests support maintainability.
- Reference evidence and fresh experiment output remain separate.
- Candidate work includes discarded generations instead of hiding compute.

These practices support a maintainable local system; they do not establish universal standards compliance or a production deployment guarantee.

### 18.5 Gateway and deployment scope

The separate `server.py` gateway exposes `/health`, `/generate` and `/feedback` and uses stable hash-based session assignment to small or blend. It provides a mechanism for assigning experimental arms, not evidence of a population-level A/B test.

The [Dockerfile](../deploy/Dockerfile) and [Kubernetes manifest](../deploy/local-kubernetes.yaml) are exploratory gateway deployment examples, not a verified distributed workbench deployment. The [GPU RMSNorm probe](../gpu/rmsnorm_probe.py) is optional GPU work. No recorded CPU-study result establishes custom CUDA speedup, GPU FlashAttention performance, large-scale batching or multi-region orchestration.

The default application binds to loopback, runs in a single process and does not have production authentication, TLS, encrypted feedback storage or comprehensive safety controls. Do not expose it publicly without additional design and testing. A static host, including GitHub Pages, can serve HTML evidence but does not execute the Python inference engine.

## 19. Local installation and interactive verification

### 19.1 Prerequisites and environment

Install supported 64-bit Python 3.12 and ensure sufficient free disk and memory. Internet is needed for initial dependencies, pretrained weights and optional dataset. All following commands run from the cloned repository root; substitute the actual local path. No personal account details or hosted API key is necessary for inference.

Windows PowerShell:

~~~powershell
Set-Location path\to\AlignServe
py -3.12 setup_local.py --profile small
~~~

For full-model experiments:

~~~powershell
py -3.12 setup_local.py --profile full
~~~

On macOS/Linux with supported Python:

~~~bash
cd path/to/AlignServe
python3.12 setup_local.py --profile full
~~~

Setup creates/reuses the project venv, installs pinned dependencies, checks packages, runs Ruff/tests and downloads models. The optional `--skip-model-download` performs setup checks without fetching model weights.

Verify isolation:

~~~powershell
.\.venv\Scripts\python.exe -c "import sys; print(sys.executable); print(sys.prefix); print(sys.base_prefix)"
.\.venv\Scripts\python.exe -m pip --version
.\.venv\Scripts\python.exe -m pip check
~~~

The executable, environment prefix and package path should resolve to the project venv. The base prefix points to the host installation. On macOS/Linux use `.venv/bin/python` for subsequent module commands.

### 19.2 Run the workbench

~~~powershell
py -3.12 start_local.py --profile full
~~~

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) once startup completes. Use `--profile small` if only small models are installed, `--threads 4` to specify thread count, or `--port 8001` to change port. Stop with Ctrl+C.

From another PowerShell window at the repository root:

~~~powershell
Invoke-RestMethod http://127.0.0.1:8000/status
.\.venv\Scripts\python.exe scripts/smoke_workbench.py --tokens 12
~~~

Status identifies loaded models; the live smoke test exercises relevant real generation and consent behaviors. Generated text and timing may differ from published results.

### 19.3 Experiment A — 135M baseline

| Setting | Value |
|---|---|
| Strategy | 135M baseline |
| Mode | Conversation + inference |
| Reward head | Original trained reward |
| Maximum new tokens | 48 |
| Threshold | Not used by this baseline |

Start a new conversation and submit:

~~~text
Explain why ice floats on water in simple terms.
~~~

Expect one candidate and up to 48 generated tokens. Observe text, model identity, reward, candidate generation seconds, policy seconds and total generated token count. The correct scientific idea is lower ice density due to its crystal structure; the model can generate incomplete or incorrect explanations. This test establishes functional inference, not factual reliability.

### 19.4 Experiment B — Reward rejection

Start a new conversation with the same prompt and the same head/token settings. Select Reward rejection (135M) and threshold 10.

- If initial reward is below 10, verify two candidates.
- Confirm candidate 2 is a sampled 135M output.
- Confirm the selected index corresponds to the maximum reward.
- Inspect total tokens and policy seconds; discarded candidates count too.

Repeat from a new conversation at threshold -10. If the first score meets that threshold, only one candidate should be generated. The scores are unbounded and the actual condition matters.

Two full 48-token attempts mean 96 generated tokens even if the selected text is identical to baseline. The operation is not failed merely because the first response wins.

### 19.5 Experiment C — Adaptive escalation

In full profile, choose adaptive and threshold 10. Start a new conversation:

~~~text
Explain the difference between supervised fine-tuning and direct preference optimization.
~~~

When the branch triggers, verify the first candidate is 135M, the second 360M, both scores are available and the higher-scoring reply is selected. The extra candidate cost remains even when 135M wins.

### 19.6 Experiment D — Alternating model blend

Choose blending. Submit these messages one at a time in a single conversation:

~~~text
I am planning to start a small vegetable garden. What should I grow first?
How frequently should I water these plants?
What should I do if their leaves become yellow?
How can I improve the plants' growth?
~~~

Expect the selected model labels 135M, 360M, 135M, 360M, with previous conversation text retained up to the context limit. Do not start a new conversation between these turns.

### 19.7 Experiment E — Feedback and candidate reward learning

Enable explicit consent before generating a blind comparison. Use different prompt histories, read both answers, and record genuine A/B/TIE preferences. The requirement is at least 12 distinct usable non-tie groups, not merely 12 clicks.

Inspect feedback counts, then select Train candidate reward head when eligible. Wait for the fixed six-epoch training run. Compare original and candidate validation/held-out accuracies and training loss. Start a new conversation and explicitly select the candidate version; repeat matched tests against the original.

For a negative test, generate a comparison without consent and verify stored comparisons/pairs do not increase. Do not submit fabricated votes to unlock controls. Candidate results may be worse or unchanged, which is valid evidence.

### 19.8 Record an observation log

For manually explored scenarios, keep one row per decision or a linked candidate-level table:

| Field | Record |
|---|---|
| Run ID/time | Unique identifier |
| Profile and reward version | Small/full; original/candidate |
| Prompt/history | Nonsensitive prompt or identifier |
| Inputs | Strategy, threshold, token cap |
| Candidates | Ordered models, reward scores, token counts and generation times |
| Selected answer | Index and model |
| Total work | Candidate count and generated tokens |
| Policy latency | Total measured seconds |
| Preference | Genuine review rating or rubric if collected |
| Observation | Branch fired, same candidate won, truncation, error, etc. |
| Environment | CPU, threads, versions, seed if applicable |

Matched comparisons must use identical history, profile, head and token cap. Refreshing the workbench clears the browser's descriptive session statistics. Use the formal research scripts for saved, reproducible observations.

## 20. Reproduce the complete research study

### 20.1 Inspect recorded evidence first

From the repository root:

~~~powershell
Start-Process .\docs\experiments\windows-cpu-study.html
~~~

This is the separately recorded Windows study. The workbench's research link serves the earlier reference dashboard (`docs/index.html`), not the latest experiment by default. If the published Windows files are absent in a checkout, obtain them or generate new evidence rather than substitute unrelated numbers.

For a new study, install full profile and stop the running workbench to avoid resource interference. Keep previous results. Every study should use a separate output directory.

### 20.2 Data preparation and new run

~~~powershell
$run = "runs\study_$(Get-Date -Format yyyyMMdd_HHmmss)"
New-Item -ItemType Directory -Path $run -ErrorAction Stop

.\.venv\Scripts\python.exe scripts/download_data.py
~~~

The downloaded public preference data can contain upsetting text; it is treated only as dataset material and kept in ignored cache storage.

### 20.3 Reward and policy training

~~~powershell
.\.venv\Scripts\python.exe -m alignserve.run `
    --models models `
    --data .cache `
    --out $run `
    --train 128 `
    --val 32 `
    --test 64 `
    --sft-steps 12 `
    --dpo-steps 10 `
    --rl-steps 4 `
    --threads 4 `
    --seed 31
~~~

The model/data directory arguments identify inputs; --out keeps study artifacts isolated; train/val/test specify reward pair budgets; SFT/DPO/RL arguments specify update counts; threads and seed control important runtime/sampling settings.

~~~powershell
Get-Content "$run\training_metrics.json"
Get-ChildItem $run
~~~

Expected outputs: `training_metrics.json`, `reward_head.pt`, `sft_adapter.pt`, `dpo_adapter.pt` and `rl_adapter.pt`. Confirm sample counts, versions, histories, evaluation stages and all checkpoints. Reproduced numeric values may differ from the Windows record.

### 20.4 Benchmark and conversation pilot

~~~powershell
.\.venv\Scripts\python.exe -m alignserve.bench `
    --models models `
    --run $run `
    --threads 4 `
    --tokens 12 `
    --repeats 3
~~~

Expected: `inference_metrics.json`, `conversation_metrics.json` and `conversation_records.json`. The microbenchmark uses the base model, then conversation evaluation uses the run's DPO adapter and reward head. If quantization is unsupported, `int8_error` may be recorded. Check completion; the script writes partial metric outputs incrementally.

### 20.5 Separate calibrated routing study

~~~powershell
.\.venv\Scripts\python.exe -m alignserve.routing_probe `
    --models models `
    --run $run `
    --threads 4
~~~

Expected: `routing_metrics.json` and `routing_records.json`. Inspect the calibration scores and median, test policy statistics and separately recorded forced-branch checks. Newly calibrated thresholds need not exactly match the prior study.

### 20.6 Export, complete and score blind review

~~~powershell
.\.venv\Scripts\python.exe -m alignserve.review --run $run
Get-ChildItem $run -Filter "*.csv"
Invoke-Item "$run\blind_review.csv"
~~~

The files are created in the directory passed through --run. They are not necessarily under the root `results/` directory. Keep the key hidden from reviewers. Complete every `winner_A_B_TIE` field with a sincere A, B or TIE rating; optionally fill reason. Retain original row IDs, text, quoting and headers. Save the file as CSV, not a spreadsheet format. Do not regenerate the worksheet after rating unless intentionally starting a new review.

~~~powershell
.\.venv\Scripts\python.exe -m scripts.score_review --run $run
~~~

Expected: `blind_review_metrics.json`. A ValueError reporting incomplete review rows means there are missing/invalid ratings. Fix them legitimately; never fabricate preferences.

### 20.7 Build and inspect the dashboard

~~~powershell
.\.venv\Scripts\python.exe -m scripts.build_results --source $run
Start-Process "$run\report.html"
~~~

The builder reads only recognized JSON from the selected output directory; it never fills missing experiments with historical aggregate data. Fresh report output is inside the selected run directory, unless a different --html path is explicitly requested. The root reference results build to `docs/index.html`.

Inspect each raw metric file:

~~~powershell
Get-ChildItem $run -Recurse
Get-Content "$run\training_metrics.json" -Raw | ConvertFrom-Json
Get-Content "$run\inference_metrics.json" -Raw | ConvertFrom-Json
Get-Content "$run\conversation_metrics.json" -Raw | ConvertFrom-Json
Get-Content "$run\routing_metrics.json" -Raw | ConvertFrom-Json
Get-Content "$run\blind_review_metrics.json" -Raw | ConvertFrom-Json
~~~

### 20.8 Equivalent POSIX shell workflow

~~~bash
run="runs/study_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$run"
.venv/bin/python scripts/download_data.py
.venv/bin/python -m alignserve.run --models models --data .cache --out "$run" \
  --train 128 --val 32 --test 64 --sft-steps 12 --dpo-steps 10 \
  --rl-steps 4 --threads 4 --seed 31
.venv/bin/python -m alignserve.bench --models models --run "$run" \
  --threads 4 --tokens 12 --repeats 3
.venv/bin/python -m alignserve.routing_probe --models models --run "$run" --threads 4
.venv/bin/python -m alignserve.review --run "$run"
~~~

After completing the CSV ratings:

~~~bash
.venv/bin/python -m scripts.score_review --run "$run"
.venv/bin/python -m scripts.build_results --source "$run"
~~~

Open the resulting HTML in a browser. Linux functional verification and a separate Windows study are recorded; other environments may need supported wheel/backend configurations.

### 20.9 Optional independent public preference replay

~~~powershell
$replay = "replay_runs\study_$(Get-Date -Format yyyyMMdd_HHmmss)"
.\.venv\Scripts\python.exe -m alignserve.replay --out $replay --groups 16 --threads 4
.\.venv\Scripts\python.exe -m scripts.build_results --source $replay
~~~

This exercises the preference event-to-training pipeline with public labels, not recruited user behavior. Keep its storage and metrics separate. Do not merge replay and live user records indiscriminately.

### 20.10 Research completion checklist

- [ ] Requested profile loads and model revision metadata is recorded.
- [ ] Correct preference counts and splits are present.
- [ ] Training checkpoints and stage evaluations are generated.
- [ ] Runtime configurations complete or unsupported configurations are recorded honestly.
- [ ] Conversation traces and summary exist.
- [ ] Calibration and test prompts are separate.
- [ ] Forced branches are functional checks, excluded from policy research means.
- [ ] Blind ratings completed before viewing the key.
- [ ] Scored review and fresh HTML exist.
- [ ] Research claims include actual sample sizes, uncertainty and limitations.
- [ ] Raw aggregate metrics preserved; no private feedback or large downloaded models committed.


## 21. Research reports and metric reference

### 21.1 Evidence provenance

| Evidence | Source | Scope |
|---|---|---|
| Live workbench metrics | Current runtime | Real local requests, descriptive session observations |
| `docs/index.html` | Earlier reference results | Historical experiment |
| `docs/experiments/windows-cpu-study.html` | Windows study aggregates | Recorded study explained here |
| `runs/study_.../report.html` | Newly selected run | Fresh research results |
| Replay report | Separate replay outputs | Public-data feedback training, not newly recruited users |

The static HTML can be opened locally. A GitHub source file view may display HTML code; use a configured static host such as GitHub Pages if desired.

### 21.2 Raw metrics dictionary

Raw accuracy/rates are generally fractions (0.640625 means 64.0625%). Durations are seconds, sizes are bytes, throughput is tokens/second. Learned reward is an unbounded scalar. This dictionary describes the recorded JSON fields and what their values establish.

| Field | Meaning |
|---|---|
| `seed`, `threads`, `device` | Experimental configuration, not performance |
| `torch`, `transformers`, `python`, `hardware` | Runtime provenance |
| `dataset`, `train_sha256`, `test_sha256`, `model_revision` | Dataset/model provenance |
| `train_pairs`, `val_pairs`, `test_pairs` | Reward learning partition sample counts |
| `history[].epoch` | Full reward-fit pass over training pairs |
| `history[].training_loss` | Mean pair loss over fit data after epoch |
| `history[].validation_accuracy` | Correct-order accuracy on validation |
| `best_validation_accuracy` | Best validation accuracy; selects head checkpoint |
| `heldout_accuracy` | Selected reward-head accuracy on test pairs |
| `length_accuracy` | Test accuracy of predicting the longer reply |
| `heldout_ci95` | Approximate grouped bootstrap 95% accuracy interval |
| `delta_vs_length_ci95` | Paired grouped bootstrap interval of accuracy difference |
| `sft_steps`, `dpo_steps`, `rl_steps` | Optimizer update counts |
| `sft_loss`, `dpo_loss` | Per-update objectives on changing training examples |
| `stage_metrics` | Base/SFT/DPO/RL holdout evaluations |
| `normalized_preference_accuracy` | Pair accuracy by length-normalized policy likelihood |
| `mean_normalized_margin` | Mean chosen minus rejected normalized log-probability |
| `trainable_parameters` | Trainable LoRA scalar count |
| `total_parameters` | Base plus adapters' parameter count |
| `rl_updates[].reward_mean` | Mean reward of sampled completions |
| `rl_updates[].reward_std` | Population reward standard deviation on sampled completions |
| `rl_updates[].sampled_log_ratio_mean` | Sampled policy vs reference log-probability ratio mean; not exact KL |
| `rl_updates[].loss` | Signed detached-advantage policy-gradient surrogate |
| `eval_pairs_posttraining` | Held-out policy pair count |
| `elapsed_seconds` | Training-stage orchestration time after model load |
| `measurements` | Runtime configurations with timing, token and throughput observations |
| `prompt_tokens`, `output_tokens` | Model input and fixed benchmark output token lengths |
| `generation_seconds` | Individual warmed repetition times |
| `median_generation_seconds` | Median generation latency |
| `median_throughput_tps` | Fixed output tokens / median generation seconds |
| `one_token_call_median_seconds` | Median separate one-token generation; initial latency proxy |
| `cache_token_match` | Token equality cache on vs off |
| `eager_token_match` | Token equality eager vs SDPA |
| `int8_token_match_fraction` | Fraction of generated token positions matching the reference |
| `base_fp32_serialized_bytes`, `int8_serialized_bytes` | Serialized state-dictionary bytes |
| `int8_error` | Unsupported/error condition if present, not a timing result |
| `turns` | Policy decisions on scripted conversation turns |
| `candidate_count` | Total replies generated, including discarded replies |
| `mean_generator_seconds` | Mean summed generator time per decision |
| `mean_policy_seconds` | Mean whole serving decision time including reward work |
| `mean_generated_tokens` | Mean total generation work across all candidates per decision |
| `mean_learned_reward` / `mean_reward` | Mean selected reply's learned reward |
| `selected_models` | Ordered model labels for selected replies |
| `calibration_scores` | Initial small reply rewards on separate calibration prompts |
| `threshold` | Median-derived trigger for test policy |
| `calibration_rule` | Threshold selection method |
| `escalation_or_retry_turns` | Number of turns generating extra candidate |
| `forced_branch_smoke` | Separate functional executions, excluded from policy evaluation |
| `win`, `loss`, `tie` | Target-vs-baseline preference counts |
| `descriptive_win_rate_with_half_ties` | (wins + half ties) / all comparisons |
| `source_counts` | Feedback signal origins |
| `pair_counts`, `group_counts` | Feedback fit/validation/holdout pair/group counts |
| `epochs`, `train_loss` | Candidate learning epoch budget and fit loss curve |
| `baseline_validation_accuracy`, `candidate_validation_accuracy` | Original vs candidate held-out-from-fit validation ranks |
| `baseline_test_accuracy`, `candidate_test_accuracy` | Original vs candidate holdout ranks |
| `protocol`, `scope`, `warning` | Definitions and qualifications constraining use of metrics |

### 21.3 Derived quantities and direction

| Statistic | Calculation | Interpretation |
|---|---|---|
| Percentage-point change | New accuracy % minus baseline accuracy % | Absolute accuracy change |
| Relative improvement | (new - baseline) / baseline | Only for meaningful nonzero baselines |
| Speedup | New TPS / baseline TPS on matched output length | Greater than one is faster |
| Latency reduction | 100 × (1 - new time / baseline time) | Positive means reduced measured time |
| Size reduction | 100 × (1 - new bytes / baseline bytes) | Positive means smaller serialized state |
| Extra-candidate rate | Turns with extra attempt / all turns | Extra inference work |
| Larger-model selection rate | Turns selecting 360M / all turns | Different from 360M invocation rate |
| Mean reward delta | Target mean learned reward minus baseline | Proxy difference, not quality percentage |
| Tie-adjusted win rate | (W + 0.5 ties) / total | Descriptive reviewer preference |

Interactive session evidence groups observations by strategy, reward version, token cap and applicable threshold, reporting count, mean/median latency, mean token work, aggregate throughput, extra candidate rates and selected-model counts. Nearest-rank P95 is displayed only when at least 20 observations exist; for sorted durations use rank ceil(0.95 × n) with one-based indexing. Twenty observations are a display prerequisite, not sufficient proof of production tail latency. Browser session metrics are descriptive unless matched workload controls are maintained.

### 21.4 Interpretation errors to avoid

| Incorrect conclusion | Correct reading |
|---|---|
| 64% reward accuracy means 64% satisfied users | Held-out pair ranking accuracy |
| Reward 1.36 means 136% quality | Unbounded preference proxy |
| 44.74% lower loss means 44.74% better quality | Training optimization only |
| Fewer trainable parameters mean equal total memory savings | Parameter count is not peak RAM |
| Extra-candidate rate equals larger-model winning rate | Generation and selection are different |
| 83.33% adjusted wins equals strict wins | Ties receive half credit |
| 50% adjusted rate means equal wins/losses | Could be all ties |
| Serialized size equals measured runtime memory | Different measurement |
| INT8 output changes prove semantic degradation | Exact tokens and semantic quality differ |
| One-token call equals end-user streaming TTFT | Only an approximate proxy |
| All studies can be combined | Compare like-for-like runtime, artifacts, samples and protocols |

## 22. Tests and failure investigation

### 22.1 Quality checks

~~~powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pytest -q
~~~

For individual test names run `.\.venv\Scripts\python.exe -m pytest -v`. A formatting check is non-mutating; `ruff format .` changes files and should be used intentionally.

The upgraded source's earlier Linux verification recorded 27 passing model-free tests plus dependency, Ruff lint and format checks. The CI matrix is configured for Windows/Linux; hosted CI success and other platform behavior should not be inferred without execution evidence.

| Test module | Behavior illustrated |
|---|---|
| [test_core.py](../tests/test_core.py) | LoRA identity/gradient, reward gradient, DPO equality, RL direction, context and prompt separation |
| [test_policy.py](../tests/test_policy.py) | Branch behavior, selection and candidate accounting |
| [test_feedback.py](../tests/test_feedback.py) | Consent/vote/export, stable gateway arm |
| [test_interactions.py](../tests/test_interactions.py) | Preference eligibility, group splits, insufficient groups |
| [test_workbench_http.py](../tests/test_workbench_http.py) | HTTP validation, capability gates, feedback and errors |
| [test_artifact_integrity.py](../tests/test_artifact_integrity.py) | Checksum verification and rejection of modified checkpoints |
| [test_reporting.py](../tests/test_reporting.py) | Source-specific reporting and evidence handling |

A **unit test** verifies a mathematical or software invariant with bounded inputs. A **smoke check** exercises the working model/API pipeline. A **research experiment** measures a hypothesis under defined controls and quantifies uncertainty. None alone proves production-quality language generation.

### 22.2 Failure investigation

| Symptom | Cause / investigation | Resolution and verification |
|---|---|---|
| Windows WinError 32 during SQLite test cleanup | A transaction context does not automatically close SQLite connections; open handles prevent file deletion on Windows | Deterministic explicit connection closure, rerun persistence tests |
| Larger-model options disabled | Small profile lacks 360M | Full setup/start and confirm /status |
| Candidate training disabled | Fewer than 12 distinct eligible consented groups or busy state | Collect meaningful preferences and inspect group count |
| Rejection appears to return same text | Second response has lower reward, or branch did not fire | Inspect actual threshold, candidates, scores and selected index |
| Zero-threshold study never escalated/retried | All first rewards met the threshold | Fresh calibration and separate routing evaluation |
| Blind review scorer ValueError | Missing/invalid A/B/TIE or IDs changed | Complete genuine ratings and retain original ID mapping |
| Post-training accuracy unchanged | Tiny training budget and evaluation set; margin changes insufficient to alter ranking | Report negative result and design larger study |
| INT8 slower than fastest FP32 configuration | Hardware/backend/workload effects | Name baseline and compare matched measures |
| Dashboard doesn't match new run | Source or artifact versions differ | Open run-specific report; preserve evidence separation |
| Missing report section | Source lacks recognized completed metric JSON | Inspect run outputs; don't silently fill with old statistics |

The explicit SQLite helper is:

~~~python
@contextmanager
def connect(path: Path) -> Iterator[sqlite3.Connection]:
    with closing(sqlite3.connect(path, timeout=5)) as database, database:
        yield database
~~~

The database context handles commit/rollback. The outer closing context closes the actual database handle. This addresses the Windows cleanup failure rather than merely ignoring it.

### 22.3 Regression scenarios

Verify unavailable strategy rejection, invalid request fields/ranges, too few feedback groups, duplicate votes, non-consented comparison, identical/empty alternatives, unavailable reward version, candidate tie selection, discarded token accounting, busy service behavior and reports with absent evidence. These complement the mathematical tests and help preserve unaffected behavior.

## 23. Conclusions and future experiments

### 23.1 Summary of supported findings

| Area | Observation | Qualification |
|---|---|---|
| Reward optimization | Training loss down 44.74% | Fit only |
| Reward ranking | 64.06% vs 53.91% length baseline | Advantage CI crosses zero |
| Policy post-training | SFT, DPO and reward-guided RL all executed with 61,440 trainable parameters | 54.17% unchanged test ranking accuracy |
| KV caching | 2.069× throughput over uncached SDPA | One short CPU workload |
| Eager attention | 1.421× throughput over cached SDPA | Device/backend dependent |
| INT8 | 53.89% smaller serialized state | Different output tokens; no quality conclusion |
| Model blend | 27.64% lower latency than 360M-only | 10.62% higher than small-only |
| Original routing | No branches at threshold zero | Revealed need for separate calibration |
| Calibrated routing | Rejection increases selected learned reward at higher latency | Four evaluated turns, no independent calibrated review |
| Blinded review | 83.33% half-tie adjusted rate for blend vs large | Six comparisons per category; limited reviewer metadata |
| Feedback replay | Candidate trained and original preserved | Earlier replay with unchanged holdout accuracy |

The strongest conclusions concern implementation, reproducibility and workload-specific measured behaviors. The evidence does not establish universal model quality gains.

### 23.2 Scope coverage

| Area | Coverage |
|---|---|
| SFT, DPO, reward learning | Actual implementation/pilot evaluation |
| Reward-guided RL | Lightweight policy-gradient, not PPO/GRPO |
| Rejection, adaptive escalation, blending | Real inference policies and observations |
| Learning from preferences | Local opt-in feedback and public replay |
| Caching, quantization, attention backends | CPU benchmarks |
| GPU FlashAttention and custom kernels | Optional exploration; not benchmarked |
| Docker/Kubernetes | Example gateway configuration, not demonstrated scale |
| Distributed multi-region inference | Not measured |
| Monetization, engagement, retention | Not measured |
| Production A/B test | Assignment prototype only; no user outcome evidence |

### 23.3 Threats to validity

- One training seed, small preference data, small update budget and 24 policy evaluation pairs.
- Exact groups do not remove semantic overlap; separate reward/policy row ranges do not guarantee disjoint groups between those training stages.
- Length heuristic is weak. A learned proxy may learn shortcuts and cannot independently validate its own maximizing policy.
- Short completion cap can truncate text. Repeated turns are correlated and generated histories differ.
- Calibration on only four prompts cannot represent a broad deployment workload.
- Blind review has only 24 rows, with reviewer independence and agreement not recorded.
- Serial CPU microbenchmark of one prompt and three repeats is not a capacity or tail-latency study.
- Exact token agreement differs from semantic quality; serialization size differs from peak memory.
- Bundled serving artifacts and newly trained offline artifacts are different experimental objects.
- Local validation, consent and integrity controls are not full production security.

### 23.4 Future research plan

| Next question | Experimental design |
|---|---|
| Is the reward head genuinely better? | More independent groups; stronger baselines; repeated seeds; group-level confidence intervals and calibration metrics |
| Does post-training improve generalization with more updates? | Budget sweeps; predeclared evaluation sets; learning curves; avoid repeated holdout tuning |
| Does a calibrated policy improve human preference? | Longer responses, blinded independent reviewers, predefined rubric, fresh conversations and agreement analysis |
| Which threshold has the best quality/latency trade-off? | Sweep on calibration data; freeze decisions; evaluate a Pareto frontier on fresh held-out workloads |
| Can routing be learned? | Train a cost/quality predictor and compare against alternating and simple-threshold baselines |
| Does INT8 improve runtime memory and quality? | Peak memory instrumentation; multiple backends, context lengths and models; semantic evaluation |
| Can GPU kernels improve throughput? | Compatible hardware, profiling, baseline kernels, reproducible measurements |
| How does serving scale? | Concurrent load, batching, queue and tail latencies, memory and failure recovery |
| What about user-level product metrics? | With consent, properly assigned groups, predefined user-benefit measures, sufficient statistical power and safeguards |

A Pareto frontier studies quality and resource trade-offs together rather than maximizing a single proxy. A real product experiment should optimize user benefit, not conversation duration alone.

## 24. Technical questions and answers

The following reference answers summarize frequently raised technical questions. The preceding sections provide source-code and quantitative detail.

### Model and learning foundations

**What is the purpose of AlignServe?**\
To investigate language-model preference learning, post-training and adaptive inference with compact local models, measurable decisions and reproducible evidence.

**Did the project pretrain its own foundation models?**\
No. It loads pinned pretrained SmolLM2 models. Its learning work is the neural reward head and parameter-efficient adaptation.

**Why choose compact CPU models?**\
They make the mechanisms accessible without expensive GPU hosting. The results are intentionally model- and hardware-specific rather than claims about very large models.

**What is the difference between a generator and a reward model?**\
A generator produces tokens. The reward head estimates a scalar preference signal for a completed candidate. It doesn't generate a separate response.

**Why use sequence log-probabilities?**\
Autoregressive likelihood multiplies conditional token probabilities. Summing their logarithms is numerically stable and useful for likelihood objectives.

**Why shift logits and targets?**\
The prediction at position i is for token i+1. Slicing and shifting aligns next-token labels. The response mask restricts optimization to completion targets.

**What does LoRA change?**\
A low-rank additive update in selected query/value projections. The record updates only 61,440 adapter parameters; frozen pretrained weights remain in memory.

**Why initialize B to zeros?**\
It preserves original layer behavior initially. B can learn first, then A learns as the update becomes nonzero.

**Why compare preferred and rejected rewards?**\
Preference data provides relative ranking labels. Negative log-sigmoid of the score difference learns that ranking without requiring absolute rewards.

**Can negative rewards be legitimate?**\
Yes. The final head outputs an unrestricted real number. Pairwise sigmoid probability is derived from differences and is distinct from the raw score.

**Why disable adapters while obtaining reward embeddings?**\
It keeps the reward head's feature space fixed as the generative policy changes. Frozen embeddings can be precomputed for head fitting.

**Why select epoch 7 instead of epoch 12?**\
Validation accuracy peaked at epoch 7 despite decreasing training loss afterward. The best validation checkpoint is selected before testing.

**How do you prevent prompt leakage?**\
Normalize and hash histories; remove sampled test group overlap; assign complete groups to reward fit/validation/test. This doesn't detect all semantic duplicates. Policy updates use a separate row range; stronger group-level protection between training stages is a future improvement.

**How is SFT different from DPO?**\
SFT learns from chosen tokens. DPO compares chosen/rejected sequence likelihood margins relative to a fixed SFT checkpoint.

**Why does DPO start at loss 0.693147?**\
Policy and reference initially match, making their margin difference zero. Negative log-sigmoid of zero is log 2.

**Does DPO use the learned reward head?**\
Not for this offline objective. It uses pair labels and fixed reference likelihoods. The reward head is used separately by RL and serving.

**Is the reinforcement learning implementation PPO?**\
No. It uses sampled responses, frozen rewards, a reference log-ratio penalty and a detached centered-advantage score-function update. No value model or PPO clipping.

**Why can the RL loss be negative?**\
The signed advantage multiplies policy log-probability. This is a gradient surrogate, not a nonnegative classification loss.

**What did post-training improve?**\
Preference margins changed slightly. Measured held-out ranking accuracy did not improve from 54.17% on the 24-pair evaluation. That negative result must be preserved.

### Serving and inference

**What does reward rejection do?**\
Generate one small-model reply, score it and, only below threshold, sample one extra reply. Return the higher-scoring one.

**What does adaptive escalation change?**\
The extra candidate is generated by 360M instead of resampling 135M. Both candidates are still compared.

**Why might the first answer win after rejection or escalation?**\
Its reward may exceed the new candidate's score. The additional generation is still counted as work.

**Can the returned score remain below threshold?**\
Yes. The threshold controls additional generation, not guaranteed acceptability.

**Does blending merge model weights?**\
No. It alternates separate generators per turn and passes text history. There is no learned router or weight merging.

**Why did the original routing study fail to trigger another candidate?**\
All initial rewards met zero threshold. Calibration on separate prompts addressed this experimental assumption.

**Why not always use a high threshold?**\
That may generate alternatives unnecessarily. A production-quality threshold would require a calibrated objective and fresh evaluation.

**What does reward hacking mean in this context?**\
Maximizing a learned preference signal can exploit shortcuts such as verbosity. Independent review is needed to establish real quality benefits.

**What is inference cost here?**\
Latency, candidate counts and generated tokens are computational proxies. The project did not measure dollar cost or energy.

**How does KV caching speed up generation?**\
It reuses previous keys/values rather than repeatedly computing them. It consumes memory in exchange for reduced work.

**Is CPU SDPA a FlashAttention benchmark?**\
No. The recorded runtime uses CPU attention backends. It supplies no GPU-specific performance evidence.

**Does quantization guarantee speedup and equal quality?**\
No. INT8 beat cached SDPA but was slightly behind cached eager. Serialized state was smaller and tokens differed; independent quality is unmeasured.

**Why compare output tokens?**\
It checks exact behavioral equivalence on the fixed prompt. Exact matches are not general semantic-quality measurements.

### Experimental results and engineering

**Why is the reward confidence interval important?**\
The gain interval includes zero, so a promising 10.16 percentage-point observed difference is not statistically conclusive.

**What does a half-credit review rate of 83.33% mean?**\
For blend vs 360M it is four wins and two ties, or five equivalent wins of six. Strict wins are four of six.

**Why does 50% not necessarily mean equal wins and losses?**\
Six ties also give 50%. The initial adaptive and rejection comparisons all tied.

**What is the key measured engineering result?**\
Approximately 2.07× caching throughput compared with uncached SDPA and 53.89% INT8 serialized size reduction on the recorded CPU workload.

**Does better proxy reward prove better human satisfaction?**\
No. The calibrated study selected and evaluated through the learned reward itself. It lacked independent review for those turns.

**Why is the training action gated?**\
At least 12 distinct eligible groups are needed to exercise isolated fit/validation/holdout. It is a minimum functional gate, not a guarantee of adequate statistical power.

**How is a new reward head deployed?**\
It is trained separately, evaluated, persisted locally and selected explicitly. The original remains available.

**Are unit tests enough to prove research effectiveness?**\
No. Tests validate behavior and math; experiments estimate quality/performance with uncertainty.

**Can every system run it?**\
The local profile and offline report accommodate different resource levels, but supported wheels, memory and CPU performance vary. Universal compatibility is not established.

**Can it run publicly in production without changes?**\
No. Production identity, TLS, encrypted data, scaling, monitoring and safety controls require additional engineering.

**Did the project measure actual user retention?**\
No. Public preference data, scripted conversations and local comparisons are not evidence of real population-level engagement or commercial outcomes.

**What would improve the scientific evidence?**\
Larger held-out data, stronger baselines, repeated seeds, blinded independent reviewers, longer outputs, calibrated thresholds and richer workload measurements.

## 25. Practical exercises

These small exercises improve understanding without changing recorded evidence.

### 25.1 Verify reward gradients

~~~python
import torch
import torch.nn.functional as F

preferred = torch.tensor(1.2, requires_grad=True)
rejected = torch.tensor(0.4, requires_grad=True)
loss = -F.logsigmoid(preferred - rejected)
loss.backward()

print("Loss:", loss.item())
print("Preferred gradient:", preferred.grad.item())
print("Rejected gradient:", rejected.grad.item())
~~~

Predict the outcome first: margin 0.8, loss approximately 0.3711, gradients approximately -0.3100 and +0.3100. Explain how gradient descent tends to move the two rewards apart. Reverse or equalize the scores and repeat.

### 25.2 Verify DPO equality

~~~python
import torch
from alignserve.posttrain import dpo_loss

pc = torch.tensor(-5.0)
pr = torch.tensor(-7.0)
rc = pc.clone()
rr = pr.clone()

print(dpo_loss(pc, pr, rc, rr).item())
~~~

Expected 0.693147. Change rc to -6.0 and explain why loss becomes approximately 0.5981.

### 25.3 Verify LoRA initial behavior

~~~python
import torch
from torch import nn
from alignserve.model import LoRA

torch.manual_seed(31)
base = nn.Linear(4, 3)
wrapped = LoRA(base, rank=2, alpha=4)
x = torch.randn(2, 4)

print("Identity initially:", torch.allclose(base(x), wrapped(x)))
wrapped(x).sum().backward()
print("B has gradient:", wrapped.b.grad is not None)
print("Frozen base:", base.weight.grad is None)
~~~

The first comparison should be true. Explain the matrix dimensions and why the base weight remains frozen. This is a mathematical fixture, not a study result.

### 25.4 Independently calculate inference statistics

~~~powershell
$m = Get-Content .\results\v2_study\inference_metrics.json -Raw |
    ConvertFrom-Json

$cache = $m.measurements.sdpa_cache.median_throughput_tps
$uncached = $m.measurements.sdpa_no_cache.median_throughput_tps

"KV speedup: {0:F3}x" -f ($cache / $uncached)
"Size reduction: {0:F2}%" -f (
    100 * (1 - $m.int8_serialized_bytes / $m.base_fp32_serialized_bytes)
)
~~~

Expected with recorded Windows aggregates: 2.069× and 53.89%. Replace the source path if calculating fresh results.

### 25.5 Design an independent routing study

Choose diverse calibration prompts and fresh held-out conversations. Record first rewards and try several candidate thresholds on calibration. Fix a policy before evaluating unseen prompts. Collect independent blinded preferences, latency, token work and extra-candidate rate. Report a quality/latency trade-off with uncertainty rather than maximizing reward alone.

### 25.6 Recommended reading and implementation order

Trace `model.py` and predict tensor shapes; derive reward loss and gradients; trace `posttrain.py` including fixed SFT reference; implement miniature objectives independently; predict branch outcomes in `live_policy.py`; compute metrics from `bench.py` and `routing_probe.py`; finally trace HTTP and persistence. Reproduce a small experiment and explain both its supported findings and its limits.

## 26. Evidence and reference index

### Recorded project evidence

- [Windows CPU study methodology and conclusions](../results/v2_study/README.md)
- [Windows training metrics](../results/v2_study/training_metrics.json)
- [Windows inference metrics](../results/v2_study/inference_metrics.json)
- [Windows conversation metrics](../results/v2_study/conversation_metrics.json)
- [Windows calibrated routing metrics](../results/v2_study/routing_metrics.json)
- [Windows blinded review metrics](../results/v2_study/blind_review_metrics.json)
- [Windows visual dashboard](experiments/windows-cpu-study.html)
- [Earlier reference feedback replay](../results/feedback_replay_metrics.json)
- [Earlier visual dashboard](index.html)
- [Workbench functional verification](../results/WORKBENCH_VERIFICATION.md)
- [Research protocol](RESEARCH_PROTOCOL.md)
- [Experiment walkthrough](EXPERIMENT_WALKTHROUGH.md)
- [Security boundaries](../SECURITY.md)

If the separate Windows publication files are absent in a checkout, obtain that study or reproduce a new study and interpret its own metrics. Do not substitute measurements from an earlier runtime.

### Foundational reading

- Bradley–Terry pairwise comparison modeling — relative preference scores.
- *Attention Is All You Need* — transformer attention.
- *LoRA: Low-Rank Adaptation of Large Language Models* — parameter-efficient updates.
- *Learning to summarize from human feedback* — preference/reward learning.
- *Training language models to follow instructions with human feedback* — instruction tuning and reward-based policy learning.
- *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* — offline preference optimization.
- *Simple Statistical Gradient-Following Algorithms for Connectionist Reinforcement Learning* — REINFORCE score-function gradients.
- SmolLM2 model cards and Anthropic HH-RLHF dataset card — model and data background.

These are background concepts, not a claim that AlignServe reproduces the scale, full implementation or published performance of any paper.

---

**Summary:** AlignServe connects preference data, reward learning, parameter-efficient post-training, local inference policies, runtime engineering, opt-in feedback and reproducible visual evidence. Its research value is the ability to observe and measure these mechanisms, including negative and inconclusive outcomes, rather than assuming that the most complex method must be best.

