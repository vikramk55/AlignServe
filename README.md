# AlignServe

**A local research workbench for language model post-training, preference learning and adaptive inference.**

AlignServe investigates how learned preference signals can guide conversational response selection and how serving strategies trade response quality against computation. It combines actual open-weight language models, neural reward training, parameter-efficient post-training, bounded candidate selection, CPU inference benchmarks and a consent-based feedback loop in one reproducible project.

The workbench runs locally without a paid inference API or GPU. A separate static research dashboard presents measured evidence, including negative results, without requiring a Python environment.

## Contents

- [Research at a glance](#research-at-a-glance)
- [Research questions](#research-questions)
- [System architecture](#system-architecture)
- [Requirements and operating profiles](#requirements-and-operating-profiles)
- [1. Install and start](#1-install-and-start)
- [2. Explore the live workbench](#2-explore-the-live-workbench)
- [3. Collect preferences and train a candidate reward head](#3-collect-preferences-and-train-a-candidate-reward-head)
- [4. Reproduce the offline research study](#4-reproduce-the-offline-research-study)
- [5. Read the graphs and metrics](#5-read-the-graphs-and-metrics)
- [6. Mathematical foundations](#6-mathematical-foundations)
- [7. Recorded results](#7-recorded-results)
- [8. Engineering and verification](#8-engineering-and-verification)
- [9. Optional serving and GPU experiments](#9-optional-serving-and-gpu-experiments)
- [10. Repository structure and generated files](#10-repository-structure-and-generated-files)
- [11. Troubleshooting](#11-troubleshooting)
- [12. Publishing and reproducibility](#12-publishing-and-reproducibility)
- [13. Limitations and future work](#13-limitations-and-future-work)
- [References](#references)

## Research at a glance

| Experiment | Recorded Windows CPU result |
|---|---|
| Neural reward model | 64.06% held-out preference accuracy vs 53.91% length heuristic; +10.16 percentage points; paired 95% interval −3.91 to +24.22 pp |
| SFT, DPO and reward-guided RL | 61,440 trainable parameters (0.046%); all four checkpoints including base scored 54.17% on 24 held-out pairs |
| KV cache | 2.07× median throughput vs uncached SDPA, identical generated token sequence |
| Dynamic INT8 | 53.89% smaller serialized state; 1.39× throughput vs cached SDPA, but output tokens differed |
| Alternating model blend | 27.64% lower mean policy latency than the 360M baseline; four wins and two ties in six blinded comparisons against 360M |
| Calibrated rejection | Mean learned reward 0.4287 vs 0.2483 for baseline; seven vs four generated candidates across four turns |

These are exploratory measurements, not production claims or statistically conclusive evidence. The current study uses one CPU, short completions and limited samples. The preference-accuracy improvement interval includes zero. Reviewer independence is not documented; the separately calibrated routing trial has no independent quality ratings.

**Research evidence**

- [Recorded Windows CPU study: configuration, results and limitations](results/v2_study/README.md)
- [Windows CPU study dashboard (HTML)](docs/experiments/windows-cpu-study.html)
- [Original reference results](results/RESULTS.md) and [reference dashboard](docs/index.html)
- [Experimental protocol](docs/RESEARCH_PROTOCOL.md) and [interactive walkthrough](docs/EXPERIMENT_WALKTHROUGH.md)

To see either dashboard without running the application, download the repository and open the corresponding HTML file in a browser. GitHub Pages can also host the dashboards under the repository site.

## Research questions

1. Can a neural reward head trained on human preference pairs outperform a transparent length-based heuristic on held-out prompt groups?
2. Can parameter-efficient SFT, direct preference optimization (DPO) and reward-model-guided reinforcement learning change the preference-ranking performance of a compact language model?
3. Does threshold-triggered response resampling or routing produce a useful quality–computation trade-off?
4. Can different compact language models serve successive turns of the same conversation at lower latency than using the larger model throughout?
5. How do KV caching, attention implementations and dynamic quantization affect CPU throughput, output-token parity and serialized state size?
6. Can real, explicitly consented preference events be converted into a new reward checkpoint through an auditable feedback pipeline?

A fluent reply, a higher learned reward, a high preference win rate and a longer conversation are different outcomes. The experiments evaluate the metrics that are actually observable in this setting; they do not substitute reward for satisfaction, retention or factual accuracy.

## System architecture

There are three distinct execution paths: the interactive workbench, the offline research pipeline and the static evidence dashboard.

```mermaid
flowchart TD
    UI[Browser workbench] --> API[Local FastAPI service]
    API --> P[Serving policy]
    P --> M[135M or 360M generation]
    M --> R[Neural reward scoring]
    R --> S[Selected response and inference trace]
    S --> UI
    UI --> F[Opt-in comparison and vote]
    F --> DB[(Local SQLite)]
    DB --> T[Grouped split and candidate reward training]
    T --> H[Separate candidate checkpoint]
    H --> R
    D[Public human preference dataset] --> O[Offline reward and policy training]
    O --> B[Inference and conversation benchmarks]
    B --> V[Blinded review and routing calibration]
    V --> J[Aggregate measurement JSON]
    J --> E[Static HTML evidence]
```

The browser invokes a local Python service; it does not call a remote LLM. The service validates requests and serializes model work. The serving policy generates one or at most two responses per conversation turn, scores them and returns an actual inference trace. The UI maintains conversational context and descriptive session statistics.

### Models, checkpoints and data

| Component | Implementation |
|---|---|
| Small generator | HuggingFaceTB/SmolLM2-135M-Instruct, revision `12fd25f77366fa6b3b4b768ec3050bf629380bac` |
| Larger generator | HuggingFaceTB/SmolLM2-360M-Instruct, revision `a10cc1512eabd3dde888204e902eca88bddb4951` |
| Load format | Local safetensors, FP32 CPU by default, remote model code disabled |
| Reward model | Frozen 135M features, pooled over response tokens; LayerNorm → Linear(64) → GELU → Linear(1) |
| Policy training | LoRA on query/value projections in the final four decoder blocks; rank 8, alpha 16 |
| Public data | Anthropic HH-RLHF helpful-base, original human chosen/rejected labels |
| Bundled artifacts | Reference reward head and SFT, DPO, reward-RL adapter states, with SHA-256 manifest |
| Live feedback | Consented A/B choices or retry-choice signals, stored locally, separate from public data |
| Runtime | Python, PyTorch, Transformers, NumPy, FastAPI, Uvicorn, SQLite and browser-native HTML/CSS/JavaScript |

The live 135M baseline already includes the bundled DPO adapter. It is **not** the untouched pretrained policy from the offline post-training comparison. The live 360M generator uses unmodified pretrained weights. The reward feature extractor disables LoRA while scoring, giving a fixed feature space. The offline training command creates new checkpoints in its own output directory; it does not replace the bundled reference artifacts or switch the live model automatically.

### Data and evaluation isolation

The public-data loader accepts pairs only when the prompt histories match and both final replies are nonempty and different. Prompt histories are normalized and hashed; exact-normalized groups are separated across fit, validation and test. The original experiment draws deterministic subsets, uses validation performance to select the reward checkpoint, and reports results on held-out groups. This reduces exact duplicate leakage; it does not prove semantic deduplication or contamination-free pretraining.

The offline policy training uses a separate range of fit pairs from the reward fit range. The live feedback split is calculated independently of the public-data study; independently chosen live prompts can still overlap semantically. Neither the local feedback database nor raw downloaded public data is published.

## Requirements and operating profiles

| Profile | Included functionality | Planning requirements |
|---|---|---|
| Static evidence | Recorded graphs, results and methodology | Browser only |
| `small` | 135M inference, bounded rejection, blind/retry preference collection, reward-head retraining | 64-bit Python 3.12, CPU, roughly 4–8 GB available RAM recommended; ~270 MB pretrained weight download |
| `full` | Both models, all five serving policies and complete offline benchmark | 64-bit Python 3.12, CPU, roughly 8–16 GB available RAM recommended; ~1 GB total base weight download |

Memory is a planning estimate, not a measured minimum, and package installs/caches, FP32 model loading, benchmarks and training require additional resources. Keep several GB of free disk space. A 16 GB system is preferable for the full profile. Performance depends on CPU and memory.

- Git is optional for downloading a ZIP, but useful for version control.
- Internet is needed for initial package/model downloads and the optional public dataset download.
- Once downloaded, model inference is local. No API key, hosted provider, Node.js build step, GPU or Kubernetes cluster is required.
- Linux x86-64 CPU was functionally verified during implementation; the updated runtime was also exercised in the recorded Windows CPU study. macOS and other architectures have not been verified.
- Python dependencies are pinned for the verified stack. Unsupported platforms or unavailable package wheels may require a separately tested environment.

## 1. Install and start

### 1.1 Obtain the source

Clone this repository using its actual HTTPS clone URL from the GitHub **Code** menu, or download and extract its ZIP into a new directory. The following prompts for the actual clone URL:

```powershell
$repoUrl = Read-Host "Paste the repository HTTPS clone URL"
git clone $repoUrl AlignServe
Set-Location AlignServe
```

For an extracted ZIP, open PowerShell and navigate to the folder that directly contains `setup_local.py`, `start_local.py` and `pyproject.toml`. All subsequent commands run from that root, not its parent.

```powershell
Get-Location
Get-ChildItem
py -3.12 --version
py -3.12 -c "import struct; print(struct.calcsize('P') * 8)"
```

Expected: Python 3.12.x, and `64` for the interpreter architecture. If the launcher cannot find Python 3.12, install a supported 64-bit Python 3.12 distribution before continuing. There is no need to uninstall existing Python versions.

### 1.2 Small profile (quickest complete interactive path)

```powershell
py -3.12 setup_local.py --profile small
py -3.12 start_local.py --profile small
```

Wait for the application startup to complete, then visit **http://127.0.0.1:8000**. The model status should show the 135M model and the small profile. Keep the terminal running; stop the server with Ctrl+C.

### 1.3 Full profile (all research experiments)

Stop the small-profile server first, then run:

```powershell
py -3.12 setup_local.py --profile full
py -3.12 start_local.py --profile full
```

The 135M download and virtual environment are reused. The full profile adds the 360M model and unlocks the remaining three strategies. Wait for both model names to appear.

If a port is already occupied, choose another local port:

```powershell
py -3.12 start_local.py --profile full --port 8001 --threads 2
```

Open http://127.0.0.1:8001 instead and adjust any HTTP smoke-test URL accordingly. Threads and timing must remain consistent for comparisons.

### 1.4 Linux/macOS command equivalents

With a locally installed, supported 64-bit Python 3.12:

```bash
python3.12 setup_local.py --profile full
python3.12 start_local.py --profile full
```

For subsequent CLI experiments replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`. Replace PowerShell timestamp/path/browser commands with shell equivalents; e.g. `run="runs/study_$(date +%Y%m%d_%H%M%S)"` and quote `"$run"` in each command. Open the generated HTML in a browser (on Linux, `xdg-open`; on macOS, `open`). Full macOS execution has not been tested.

### 1.5 What installation changes

`setup_local.py` creates or reuses the repository's `.venv/`, installs the pinned CPU stack through its own interpreter, runs dependency consistency, Ruff and model-free pytest checks, and downloads exact model revisions. The setup process and startup use project-local package/model/temp caches under `.cache/`. They do not install packages into the global interpreter or permanently change the system PATH. Direct research commands use the local interpreter; downloaded dataset/model files are directed to project paths. The shell does not need virtualenv activation.

To verify isolation:

```powershell
.\.venv\Scripts\python.exe -c "import sys; print(sys.executable); print(sys.prefix); print(sys.base_prefix)"
.\.venv\Scripts\python.exe -m pip --version
.\.venv\Scripts\python.exe -m pip check
```

The executable, prefix and package path should resolve to this repository's `.venv`; the base prefix identifies the host Python interpreter. A model-free installation/verification option is also available:

```powershell
py -3.12 setup_local.py --profile small --skip-model-download
```

It does not download model weights; it is not sufficient for real inference until model setup is completed.

## 2. Explore the live workbench

The workbench exposes the actual inference costs and candidate decisions behind each response.

### 2.1 Understand the controls

| Control | Allowed choices or meaning |
|---|---|
| Serving strategy | Five policies listed below; availability depends on loaded models |
| Interaction mode | Conversation + inference trace; Blind preference comparison; Retry: original vs alternative |
| Reward model version | Original trained reward or Feedback-trained candidate (after training) |
| Token cap per candidate | 8–96 generated tokens; default 48; a cap, not a guarantee of complete text |
| Reward threshold | Finite value from −10 to +10; default 0.4519 from the earlier reference calibration |
| Consent | Off by default; opt in to saving comparison text and preferences locally |

The threshold is used only for rejection and adaptive conversation policies. Changing it does not change the baseline, blending or comparison modes. The default threshold is historical, not an optimum for every prompt or reward-head version.

### 2.2 What each policy does

| Serving strategy | Computation | Requirements |
|---|---|---|
| 135M baseline | Always generate once with reference DPO-adapted 135M | Small or full |
| Reward rejection (135M) | Generate once; if first reward is below threshold, sample one additional 135M response and keep the higher-scoring candidate | Small or full |
| 360M baseline | Always generate once with 360M | Full |
| Alternating model blend | Alternate 135M, 360M, 135M, … by conversation turn | Full |
| Adaptive escalation | Generate with 135M; if below threshold, also generate with 360M and keep the higher-scoring reply | Full |

Rejection here is bounded threshold-triggered best-of-two selection, not unbounded rejection sampling. Blending occurs across turns, not by merging weights or averaging logits. The latest conversation history is passed to the selected model, with the model input truncated to the most recent 256 prompt tokens. Each alternative is generated independently; accumulated generation cost includes all candidates, even if the first reply wins.

### 2.3 Test baseline and rejection

Use Conversation + inference trace, Original trained reward and a 48-token cap.

| Trial | Steps | Expected evidence |
|---|---|---|
| A — baseline | New conversation → 135M baseline → enter **Why does ice float on water?** → Generate response | One 135M candidate, one learned reward, token count and actual latency |
| B — rejection branch | New conversation → Reward rejection (135M) → threshold `10` → repeat the exact prompt | If first score is below 10, two candidates; selected reward equals the maximum score; combined token cost |
| C — accept branch | New conversation → same policy → threshold `-10` → repeat prompt | If first score meets threshold, one candidate |
| D — compare | Inspect Matched baseline comparison and Session policy metrics | Reward delta, latency and token-cost differences with matching settings |

Keep reward-head version, prompt history and token cap unchanged between matched trials. `10` and `-10` are deliberate branch-testing extremes, not optimized thresholds. If the second candidate scores worse, the first wins and the reward gain is zero despite extra work. That is expected.

The actual text may be truncated or inaccurate; the UI reports learned preference scores, not verified answers. For the example prompt, a physically correct explanation should say ice is less dense because its hydrogen-bonded crystal structure spaces molecules farther apart than in liquid water.

### 2.4 Test the full-profile policies

Start a full-profile server first. With a new conversation before each separate policy:

- **360M baseline:** Submit the ice prompt with the same cap. Confirm a single 360M candidate.
- **Alternating model blend:** Send three messages in one conversation: "I want to grow basil indoors. How do I start?", "How will I know when to water it?", and "What if the leaves turn yellow?" Check the trace for 135M → 360M → 135M, with the conversation history retained.
- **Adaptive escalation:** Repeat a fresh prompt with threshold `10`, then in a separate new conversation with `-10`. Confirm an additional 360M attempt only when triggered; the 360M is not automatically the final winner.
- **Matched comparison:** Repeat identical first-turn prompts under selected policies; use consistent settings. More prompts and controlled repetitions are required for a fair performance comparison.

### 2.5 Read the live evidence

| UI section | Interpretation |
|---|---|
| Top metric cards | Last policy elapsed time, generated tokens across candidates, candidate count, selected reward and policy throughput |
| Inference trace | Candidate text, score, selected marker, model identity, generation seconds, generated tokens and policy decision |
| Matched baseline comparison | Same prompt/history/profile/cap/head version; raw differences from the 135M baseline |
| Session policy metrics | Runs, mean and median time, P95 when at least 20 observations per group, mean tokens, extra-candidate rate, aggregate throughput, selected model counts |
| Feedback learning | Consented comparisons, votes, usable pairs, distinct groups and candidate training eligibility |
| Measured research | Historical static report at `/research`; fresh studies are opened separately from their generated HTML |

Session metrics include conversation-mode requests in the current browser tab and group by policy, reward-head version, cap and applicable threshold. They are in memory: clearing or refreshing resets those observations. The **New conversation** action clears the current history; it does not delete feedback or the session table. Do not interpret mixed-prompt session means as controlled benchmarks.

### 2.6 Automated live smoke check

Keep the server running. Open a second PowerShell window in the same repository root:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/status
.\.venv\Scripts\python.exe scripts/smoke_workbench.py --tokens 12
```

The status returns profile, loaded models, candidate availability, data counters and service operation counters. The smoke script exercises real generation, forced rejection, accept-only behavior, full-profile switching/escalation where available, and confirms that non-consented comparisons are not stored. Expect a final `PASS` line. Use a different `--url` if the server started with a different port. This is functional testing; the individual timings are not benchmark conclusions.

## 3. Collect preferences and train a candidate reward head

### 3.1 Collect direct and weak preference signals

1. Select **Collect preferences** or **Blind preference comparison**.
2. Opt in using the local-storage consent checkbox before generation and keep consent enabled when voting.
3. Start a new conversation and submit a neutral prompt.
4. Compare both outputs for correctness, relevance, helpfulness, clarity and appropriate context. Select A or B if one is better; choose Tie if neither is clearly preferable.
5. Repeat with distinct prompt histories. Full compares 135M and 360M in randomized order; Small compares the greedy 135M result with a sampled alternative. Model identities and reward scores are hidden during blind review.
6. To explore weak interaction-derived preferences, select **Retry: original vs alternative**. Here original and sampled responses are shown in order. A choice is an explicit signal, but retry preference can be confounded by novelty and presentation order.

Some prompts to start with:

| | |
|---|---|
| Explain how a compass works. | Why do leaves change color? |
| Describe how plants make food. | Explain a rainbow in simple terms. |
| Suggest a way to organize study notes. | How does a battery work? |
| Explain how a lever makes work easier. | How should I plan a short nature walk? |
| Compare travelling by bicycle and bus. | Explain why seasons change. |
| Suggest a beginner indoor hobby. | Give a simple recipe idea using beans. |
| How can I prepare for a presentation? | Describe one way to save water. |
| Why does a metal spoon feel cold? | Explain why the sky looks blue. |

These are example collection prompts, not a pre-rated dataset. More may be required. Identical/empty outputs, ties, unconsented comparisons and repeated prompt groups do not increase the number of distinct usable groups. Never invent choices just to unlock training.

### 3.2 Train the feedback candidate

When **Distinct usable prompt histories** reaches at least 12:

1. Click **Train candidate reward head** and wait while the CPU performs real training.
2. Inspect the six-epoch loss curve; compare original vs candidate validation and held-out pairwise accuracy.
3. Start a new conversation, select **Feedback-trained candidate**, and test on new prompts. Repeat using **Original trained reward** with the same settings.
4. Keep the original head available as a reference. The candidate is never automatically promoted.

The candidate is initialized from the original head, not randomly initialized. Exact-normalized prompt groups are assigned deterministically to fit/validation/holdout; 12 groups produce an 8/2/2 group split. The optimizer trains only the copied reward head for six epochs (learning rate 0.0001, batch size up to 8, at most 64 rows per split). This is a small-sample functional learning experiment. A perfect two-group holdout or decreasing loss is not evidence of generalization.

The stored files are:

```text
local_runs/
  feedback.sqlite
  candidate_reward_head.pt
  feedback_learning_metrics.json
```

Normal conversation text is not persisted in SQLite. Comparison text is stored only with explicit consent and usable distinct responses; an opted-in vote is needed to contribute to training. Duplicate votes are rejected. Changing consent later does not retroactively delete old data. The database is plaintext and intended only for nonsensitive local experiments.

A clean reset can be done without losing the old feedback: stop the server and rename `local_runs` to a backup **outside the repository** (or move it there), then restart. A fresh store will be created. Do not upload the old database to GitHub. The originally bundled checkpoint is unchanged.

### 3.3 Public human-preference replay

Reproduce the pipeline without recruiting users or fabricating feedback. Stop the workbench first and download the public dataset:

```powershell
.\.venv\Scripts\python.exe scripts/download_data.py
$replay = "replay_runs\replay_$(Get-Date -Format yyyyMMdd_HHmmss)"
.\.venv\Scripts\python.exe -m alignserve.replay --out $replay --groups 16 --threads 4
.\.venv\Scripts\python.exe -m scripts.build_results --source $replay
Start-Process "$replay\report.html"
```

The replay uses existing human labels from public HH-RLHF helpful-base. Prompt groups outside the original pilot's fit/policy/evaluation ranges are selected and fed through the same feedback journal and training procedure. This is separate from real collected user telemetry. Actual earlier replay: 16 groups (10 fit / 3 validation / 3 holdout), original and candidate holdout accuracy both 66.67%, loss 0.5875 → 0.5113. See [replay aggregate](results/feedback_replay_metrics.json). Replaying into a populated database is rejected; use a new output directory.

Public dataset text may contain upsetting material. Downloaded data and replay databases are excluded from version control.

## 4. Reproduce the offline research study

The full procedure below reproduces the configuration of the recorded Windows CPU study. Exact performance and generated tokens can differ with platform, package versions and random-number implementation. No older aggregate output is used to fill new measurements.

### 4.1 Prepare a clean run

Install the full profile (section 1). Stop any workbench server with Ctrl+C before training and benchmarking. From the repository root, use a single PowerShell terminal for the steps below:

```powershell
$run = "runs\study_$(Get-Date -Format yyyyMMdd_HHmmss)"
New-Item -ItemType Directory -Path $run -ErrorAction Stop
$run
.\.venv\Scripts\python.exe scripts/download_data.py
Get-Item .\.cache\train.jsonl.gz, .\.cache\test.jsonl.gz
```

The downloads print SHA-256 digests. Save the displayed run path; if opening a new terminal, reassign `$run` to that same existing directory. Do not create a different directory between training, benchmarking, review and reporting. All results below are written there, not into the checked-in `results/` directory.

### 4.2 Train reward, SFT, DPO and reward-guided RL

```powershell
.\.venv\Scripts\python.exe -m alignserve.run --models models --data .cache --out $run --train 128 --val 32 --test 64 --sft-steps 12 --dpo-steps 10 --rl-steps 4 --threads 4 --seed 31
Get-ChildItem $run
```

The run performs actual optimization:

- Fit a neural reward head on 128 pairs; 32 validation and 64 held-out pairs; 12 training epochs; compare to the length heuristic and compute grouped bootstrap intervals.
- Evaluate the base policy, update LoRA with 12 SFT steps, evaluate again.
- Fix the SFT reference, update LoRA with 10 DPO steps, evaluate again.
- Perform four reward-guided REINFORCE updates (two sampled responses per update); evaluate the final adapter.
- Evaluate all four policy stages on the same 24 held-out preference pairs using length-normalized log-likelihood differences.

Expected files after successful completion:

```text
training_metrics.json
reward_head.pt
sft_adapter.pt
dpo_adapter.pt
rl_adapter.pt
```

Training can take minutes or longer on a CPU. The JSON includes runtime versions, seed, data digests, exact model revision, training losses and held-out metrics. A lower train loss with unchanged holdout accuracy is a valid finding, not a failed pipeline.

### 4.3 Benchmark actual CPU inference and conversation strategies

```powershell
.\.venv\Scripts\python.exe -m alignserve.bench --models models --run $run --threads 4 --tokens 12 --repeats 3
Get-ChildItem $run -Filter "*metrics.json"
```

The inference benchmark uses the same 135M pretrained weights and a fixed prompt, greedy decoding and a fixed generated token count. It warms each configuration, times three serial repeats and evaluates:

- FP32 SDPA with KV caching enabled vs disabled.
- FP32 eager attention vs cached SDPA.
- Dynamic CPU INT8 Linear quantization vs FP32 baselines.
- Serialized model state size, token identity and one-token call latency.

The convention for one-token latency is a separate timed one-token generation call; it is not measured streaming time-to-first-token. The INT8 API is deprecated upstream and may fail on unsupported builds; failures are recorded in `int8_error`, not replaced by invented speed values.

The conversation benchmark then loads the newly trained DPO adapter and reward head from `$run`, along with the pretrained 360M model. It evaluates five strategies across two scripted three-turn conversations. The initial threshold is deliberately the original default of zero. Unlike the live workbench's 48-token default, the offline pilot uses up to 12 tokens per candidate. This often truncates replies and limits quality conclusions.

Output: `inference_metrics.json`, `conversation_metrics.json`, `conversation_records.json`.

For a cache/attention/quantization-only run (small profile, no policy checkpoint needed):

```powershell
$runtime = "runs\runtime_$(Get-Date -Format yyyyMMdd_HHmmss)"
.\.venv\Scripts\python.exe -m alignserve.bench --models models --run $runtime --threads 4 --tokens 12 --repeats 3 --skip-conversations
.\.venv\Scripts\python.exe -m scripts.build_results --source $runtime
Start-Process "$runtime\report.html"
```

To benchmark bundled reference checkpoints without repeating training, use a **separate** new run folder. Copy only the reference `.pt` files before benchmarking; do not copy historical metric JSON into that folder. Such a run measures shipped weights rather than newly trained weights.

```powershell
$reference = "runs\reference_$(Get-Date -Format yyyyMMdd_HHmmss)"
New-Item -ItemType Directory -Path $reference -ErrorAction Stop
Copy-Item .\artifacts\*.pt -Destination $reference
.\.venv\Scripts\python.exe -m alignserve.bench --models models --run $reference --threads 4 --tokens 12 --repeats 3
```

### 4.4 Calibrate threshold and test new conversations

Continue with the original fresh-study variable `$run` from section 4.1, not the optional runtime/reference folders:

```powershell
.\.venv\Scripts\python.exe -m alignserve.routing_probe --models models --run $run --threads 4
Get-Content "$run\routing_metrics.json"
```

The first pilot's zero threshold did not trigger rejection or escalation. The separate routing probe calculates the median reward of four calibration prompts, then evaluates small-only, adaptive and rejection on two other two-turn conversations. It records candidate counts, additional-candidate turns, selected models, learned reward and full policy latency. It also runs forced-branch checks separately. The probe uses seed 53 and a 12-token cap; the conversation benchmark uses seed 51.

Output: `routing_metrics.json`, `routing_records.json`. The calibration is exploratory; it is not a tuned optimal threshold. The forced checks are excluded from the calibrated summaries. These routing records do not feed into the built-in blind-review export (which uses the original conversation records).

### 4.5 Export, complete and score the blinded review

```powershell
.\.venv\Scripts\python.exe -m alignserve.review --run $run
Get-Item "$run\blind_review.csv", "$run\review_key.csv"
Invoke-Item "$run\blind_review.csv"
```

The script writes both CSV files in the specified run directory. It randomizes A/B order with a fixed seed (59). **Do not look at `review_key.csv` before completing ratings.** Do not rerun the export after rating; it rewrites the worksheet and clears votes.

The worksheet has these columns:

| Column | Contents |
|---|---|
| `id` | Comparison identifier; do not change |
| `history_A`, `response_A` | Conversation context and first candidate |
| `history_B`, `response_B` | Corresponding context and second candidate |
| `winner_A_B_TIE` | Fill with exactly A, B or TIE |
| `reason` | Optional qualitative justification |

Evaluate each candidate in its own preceding history; different policies may have produced different prior replies. Rate relevance, factual correctness, helpfulness, consistency and clarity. Prefer an independent reviewer unaware of strategy identity; if self-rated, disclose it. Do not infer preference from reward or speed.

With the default conversation workload there are 24 comparisons: six each for blend vs small, blend vs large, adaptive vs small and reject vs small. Save as UTF-8 comma-separated CSV (do not convert to XLSX or alter identifiers/fields). If using Excel, keep the CSV format and do not sort or alter the answer key. Confirm all actual records have valid votes using PowerShell:

```powershell
$reviewRows = @(Import-Csv "$run\blind_review.csv")
$missing = @($reviewRows | Where-Object { ([string]$_.winner_A_B_TIE).Trim().ToUpperInvariant() -notin @("A", "B", "TIE") })
"Rows: $($reviewRows.Count); unscored or invalid: $($missing.Count)"
$missing | Select-Object id, winner_A_B_TIE
```

Expected: Rows 24; unscored or invalid 0. For any invalid rows, correct the ratings in the same CSV and save again. Do not automatically fill missing votes. The scorer expects UTF-8 without a byte-order mark (BOM). If a spreadsheet editor adds a BOM and the scorer cannot read the ID header, convert the completed CSV to UTF-8 without BOM using a text editor while preserving all contents.

```powershell
.\.venv\Scripts\python.exe -m scripts.score_review --run $run
Get-Content "$run\blind_review_metrics.json"
```

The scorer validates IDs against the key, decodes the votes and writes per-comparison wins, losses, ties and descriptive win rates. No synthetic ratings are generated. Close the worksheet before scoring if file locking occurs.

### 4.6 Build and view the fresh research dashboard

```powershell
.\.venv\Scripts\python.exe -m scripts.build_results --source $run
Start-Process "$run\report.html"
Get-ChildItem $run -Filter "*metrics.json"
```

A completed run contains five principal aggregate JSON files:

- `training_metrics.json`
- `inference_metrics.json`
- `conversation_metrics.json`
- `routing_metrics.json`
- `blind_review_metrics.json`

The builder reads only the selected run directory. Missing metrics are omitted; earlier reference values are never silently substituted. The HTML is self-contained and can be opened without a server. If the blind review is incomplete, a report without review data can be generated; regenerate after scoring to include it.

For a research dashboard containing live candidate learning only:

```powershell
.\.venv\Scripts\python.exe -m scripts.build_results --source local_runs
Start-Process .\local_runs\report.html
```

This requires a successful candidate training run. The replay directory similarly supports report generation as shown in section 3.3. The `Measured research` link in the running workbench continues to show the checked-in reference report, not the newest folder automatically.

### 4.7 Linux/macOS research command sequence

After the full-profile setup and after stopping the server, execute from the repository root in a Bash-compatible shell. The commands below use the same workload as the PowerShell study; the platform must support the pinned packages.

```bash
run="runs/study_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$run"
.venv/bin/python scripts/download_data.py
.venv/bin/python -m alignserve.run --models models --data .cache --out "$run" --train 128 --val 32 --test 64 --sft-steps 12 --dpo-steps 10 --rl-steps 4 --threads 4 --seed 31
.venv/bin/python -m alignserve.bench --models models --run "$run" --threads 4 --tokens 12 --repeats 3
.venv/bin/python -m alignserve.routing_probe --models models --run "$run" --threads 4
.venv/bin/python -m alignserve.review --run "$run"
```

Complete every rating in the generated worksheet using the procedure in section 4.5 before continuing:

```bash
.venv/bin/python -m scripts.score_review --run "$run"
.venv/bin/python -m scripts.build_results --source "$run"
```

Open the generated report with a browser. For isolated quality checks use `.venv/bin/python -m pip check`, `.venv/bin/python -m ruff check .`, `.venv/bin/python -m ruff format --check .` and `.venv/bin/python -m pytest -q`.

## 5. Read the graphs and metrics

### 5.1 Which dashboard contains what?

| Source | Location | Meaning |
|---|---|---|
| Interactive workbench | http://127.0.0.1:8000 | Real-time response decisions, matching and session-level measurements |
| Original static report | `docs/index.html` or `/research` while server runs | Earlier reference evidence; different runtime |
| Recorded Windows study | `docs/experiments/windows-cpu-study.html` | Published fresh study, backed by `results/v2_study/` |
| Fresh offline experiment | `$run\report.html` | The selected local run, created in section 4 |
| Feedback-train report | `local_runs/report.html` | Local feedback candidate metrics, after training and building |
| Replay report | `$replay\report.html` | Public human preference replay, not live user behavior |

To open the two checked-in dashboards from PowerShell:

```powershell
Start-Process .\docs\index.html
Start-Process .\docs\experiments\windows-cpu-study.html
```

### 5.2 Evaluation guide

| Metric | What it measures | How to interpret |
|---|---|---|
| Reward train loss | Pairwise logistic training objective | Lower indicates fitting; does not establish holdout improvement |
| Reward validation accuracy | Ranking accuracy on validation pairs | Select the original reward checkpoint; not the final test metric |
| Reward held-out accuracy | Correct ordering of human-labeled pairs | Compare to heuristic on same pairs; inspect grouped confidence interval |
| Normalized preference accuracy and margin | Completion log-likelihood preference, adjusted for length | Compare base/SFT/DPO/RL using the same 24 pairs; not generated reply quality |
| Generation median / tokens per second | Runtime efficiency of fixed-length output | Higher throughput or lower median latency at fixed workload |
| One-token call time | Wall time for one-token generation | Useful proxy; not streaming TTFT |
| Token identity | Exact token-position match or whole sequence equality | Tests numerical/decoding consistency, not semantic quality |
| Serialized model bytes | Saved state size | Disk/state footprint, not peak RSS or VRAM |
| Mean policy time | All attempted generations and scoring | Include rejected candidates; compare equivalent workload |
| Candidate count / extra-candidate rate | Additional serving work | Higher values may indicate extra computation, not better quality |
| Selected model distribution | Which model supplied final outputs | Inspect actual routing/blending behavior |
| Learned reward | Model-estimated preference proxy | Higher is expected with reranking; circular evidence for real quality |
| Blinded review wins/losses/ties | Human judgments with identities hidden | Descriptive at small sample sizes; use context and disclose reviewer protocol |
| Feedback validation/holdout accuracy | Candidate vs original on grouped feedback | Do not promote using loss alone; repeated tuning on the holdout compromises independence |
| Session P95 latency | Nearest-rank high-percentile latency | Only shown once at least 20 observations exist per group; still unstable at small N |
| Service counters | Model operations, failures and busy rejections | Local operational diagnostics, not service-level or scale guarantees |

Research charts summarize the aggregate measurements and training history. Individual SFT/DPO step losses use different examples and should not be interpreted as a clean convergence curve. A value marked unavailable means the experiment did not measure it.

## 6. Mathematical foundations

The equations below use GitHub's fenced math syntax. Each equation is accompanied by its meaning so the document remains readable even in previewers that do not support LaTeX. GitHub's rendered repository README is the intended Markdown target.

### 6.1 Autoregressive language modeling

For a prompt x and a completion y of T tokens, the model estimates a distribution by factoring the sequence into conditional token probabilities. The subscript 1:t-1 denotes the tokens preceding position t (an empty prefix when t = 1); the same convention applies to the preferred completion in section 6.3.

```math
\pi_\theta(y\mid x)=\prod_{t=1}^{T}\pi_\theta(y_t\mid x,y_{1:t-1})
```

The summed sequence log-probability is:

```math
\ell_\theta(x,y)=\sum_{t=1}^{T}\log\pi_\theta(y_t\mid x,y_{1:t-1})
```

The implementation in [model.py](alignserve/model.py) masks prompt and padding tokens when calculating completion log-probabilities. Training pairs use a maximum length of 96 tokens, retaining recent context and appending the end-of-sequence token. At inference, prompt tokens are limited to 256. These length limits make CPU experiments feasible but may discard relevant information.

### 6.2 Neural reward model and Bradley–Terry loss

Given human-preferred completion y_w and rejected completion y_l for the same prompt x, the reward head outputs scalars r_w and r_l. Define d as their difference. The Bradley–Terry preference probability is:

```math
\begin{aligned}
d &= r(x,y_w)-r(x,y_l) \\
\sigma(d)&=\frac{1}{1+\exp(-d)} \\
P(y_w\succ y_l\mid x)&=\sigma(d)
\end{aligned}
```

The training objective for a single pair is:

```math
\mathcal{L}_{\mathrm{RM}}=-\log\sigma(d)
=\log(1+\exp(-d))
```

Differentiating with respect to d and then applying the chain rule:

```math
\frac{\partial\mathcal{L}_{\mathrm{RM}}}{\partial d}=\sigma(d)-1
```

```math
\begin{aligned}
\frac{\partial\mathcal{L}_{\mathrm{RM}}}{\partial r_w}&=\sigma(d)-1 \\
\frac{\partial\mathcal{L}_{\mathrm{RM}}}{\partial r_l}&=1-\sigma(d)
\end{aligned}
```

Gradient descent therefore encourages a larger preferred-minus-rejected score gap. The model uses AdamW to update the head's parameters, not the frozen transformer. For example, scores 1.2 and 0.4 yield a difference of 0.8, a pairwise probability of about 0.690 and loss of about 0.371. The **individual score 1.2 is not itself a probability**.

The actual implementation uses the numerically stable negative log-sigmoid, averaged over pairs. See [reward.py](alignserve/reward.py). During scoring, the transformer runs with LoRA disabled, contextual response features are mean-pooled, and the MLP produces a scalar. The initial fit uses 12 epochs, AdamW learning rate 0.0003, weight decay 0.03 and batches of up to 16 pairs.

### 6.3 Supervised fine-tuning (SFT)

SFT minimizes the negative log-likelihood of the preferred completion. Only completion targets contribute to the loss:

```math
\mathcal{L}_{\mathrm{SFT}}=-\frac{1}{T_w}
\sum_{t=1}^{T_w}\log\pi_\theta(y_{w,t}\mid x,y_{w,1:t-1})
```

T_w denotes the number of unmasked completion tokens. The implementation uses AdamW learning rate 0.0008, gradient clipping at norm 1.0, and saves the resulting SFT adapter as a fixed reference for later policy stages.

### 6.4 Low-rank adaptation (LoRA)

An original matrix W_0 remains frozen. Only two small matrices A and B are optimized:

```math
\begin{aligned}
W'&=W_0+\frac{\alpha}{r}BA \\
A&\in\mathbb{R}^{r\times d_{\mathrm{in}}} \\
B&\in\mathbb{R}^{d_{\mathrm{out}}\times r}
\end{aligned}
```

The number of added trainable scalars for one projection is:

```math
N_{\mathrm{LoRA}}=r(d_{\mathrm{in}}+d_{\mathrm{out}})
```

A is randomly initialized and B starts at zero, so the initial effective weight equals W_0. Rank is 8 and alpha is 16. Query/value projections in the final four layers are adapted. The measured trainable fraction is:

```math
100\times\frac{61{,}440}{134{,}576{,}448}
\approx 0.04565\%
```

This reduces trainable parameters and optimizer state, but does not remove base-model forward computation or all activation memory.

### 6.5 Direct preference optimization (DPO)

DPO increases the relative log-probability of a preferred response against a rejected response, relative to the fixed SFT policy. Let the reference be the SFT checkpoint, and define:

```math
\begin{aligned}
m_\theta &= \ell_\theta(x,y_w)-\ell_\theta(x,y_l) \\
m_{\mathrm{ref}} &= \ell_{\mathrm{ref}}(x,y_w)-\ell_{\mathrm{ref}}(x,y_l) \\
z &= \beta(m_\theta-m_{\mathrm{ref}})
\end{aligned}
```

```math
\mathcal{L}_{\mathrm{DPO}}=-\log\sigma(z)
```

Equivalently, the objective compares the policy/reference log-ratios:

```math
\begin{aligned}
z=\beta\bigg[&
\log\frac{\pi_\theta(y_w\mid x)}{\pi_{\mathrm{ref}}(y_w\mid x)} \\
&-\log\frac{\pi_\theta(y_l\mid x)}{\pi_{\mathrm{ref}}(y_l\mid x)}
\bigg]
\end{aligned}
```

The margin gradient is:

```math
\frac{\partial\mathcal{L}_{\mathrm{DPO}}}{\partial m_\theta}
=\beta\bigl(\sigma(z)-1\bigr)
```

At equality between policy and reference, z = 0 and the loss is ln(2), approximately 0.6931; a gradient still favors the chosen response. This is a unit-tested property. DPO uses **summed** sequence log-probabilities, beta 0.2, a fixed precomputed reference score, AdamW learning rate 0.0004 and gradient clipping. DPO does not require a separately trained reward head in its loss.

### 6.6 Reward-model-guided reinforcement learning

The final policy stage is a minimal, real on-policy REINFORCE experiment initialized from DPO, using the frozen reward head and fixed SFT reference. It is not a PPO or GRPO implementation.

A KL-regularized population objective is:

```math
\begin{aligned}
J(\theta)=\mathbb{E}_{y\sim\pi_\theta(\cdot\mid x)}
\big[&r(x,y) \\
&-\gamma(\ell_\theta(x,y)-\ell_{\mathrm{ref}}(x,y))\big]
\end{aligned}
```

The sampled sequence log-ratio is an estimator of the reference penalty. In the implementation, two responses are sampled at temperature 1 with no top-k or nucleus filtering, scored and centered:

```math
\begin{aligned}
a_i&=r(x,y_i)-\gamma(\ell_\theta(x,y_i)-\ell_{\mathrm{ref}}(x,y_i)) \\
\bar{a}&=\frac{1}{N}\sum_{i=1}^{N}a_i \\
A_i&=a_i-\bar{a}
\end{aligned}
```

The differentiable surrogate loss uses detached advantages:

```math
\mathcal{L}_{\mathrm{RL}}=-\frac{1}{N}\sum_{i=1}^{N}
\mathrm{stopgrad}(A_i)\,\ell_\theta(x,y_i)
```

With N = 2, gamma = 0.02, a 16-token sample cap, AdamW learning rate 0.0002 and gradient clipping, the tiny experiment validates the update pipeline. A finite group-mean baseline changes the estimator's scale/bias; individual sampled log-ratios can be negative and are not exact nonnegative KL divergence values. No value model, PPO clipping or production-scale RLHF claim is made. See [posttrain.py](alignserve/posttrain.py).

### 6.7 Held-out preference evaluation and uncertainty

For a model response pair, the policy evaluation computes normalized per-token log-likelihood margin (different from the summed DPO objective):

```math
m_i=\frac{\ell_\theta(x_i,y_{w,i})}{T_{w,i}}
-\frac{\ell_\theta(x_i,y_{l,i})}{T_{l,i}}
```

For the reward head, use the reward difference instead. Correct-order accuracy grants half credit for exact score ties:

```math
\mathrm{Acc}=\frac{1}{n}\sum_{i=1}^{n}
\left[\mathbf{1}(m_i>0)+\frac12\mathbf{1}(m_i=0)\right]
```

The length heuristic predicts the longer response as preferred and gives half credit for equal word counts. The paired difference in accuracy uses the same held-out examples:

```math
\Delta=\mathrm{Acc}_{\mathrm{reward}}-\mathrm{Acc}_{\mathrm{length}}
```

The grouped bootstrap resamples complete exact-normalized prompt groups with replacement (1,000 draws, seed 99), preserving paired outcomes. Its 2.5th and 97.5th percentile estimates form the approximate 95% interval. This interval crosses zero in the recorded study; the observed gain is not conclusive.

### 6.8 Bounded rejection, routing and blending

For a first response y_1 with threshold tau, the policy creates one alternative only when its score is below threshold:

```math
\mathcal{C}(x)=
\begin{cases}
\{y_1\},&r(x,y_1)\geq\tau \\
\{y_1,y_2\},&\tau>r(x,y_1)
\end{cases}
```

```math
y^*=\arg\max_{y\in\mathcal{C}(x)}r(x,y)
```

For rejection, y_2 is a sampled response from 135M; for adaptive escalation, it is a 360M response. If there is a score tie, the first candidate is retained. The routing probe calibrates tau as the median reward on four separate prompts, then measures different test conversations.

Blending alternates generator index using the zero-based turn t:

```math
i(t)=t\bmod 2
```

The selected model re-encodes the shared text history. This is not shared KV state across models.

### 6.9 Attention and KV caching

Scaled dot-product attention transforms queries Q, keys K and values V:

```math
\mathrm{Attention}(Q,K,V)=
\mathrm{softmax}\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V
```

The causal model attends to prior tokens. KV caching preserves past key/value tensors so decoding does not repeatedly compute the prefix's representations. For approximate cache memory, with batch size B, L layers, sequence length T, H_kv key/value heads, head dimension d_h and b bytes per scalar:

```math
M_{\mathrm{KV}}\approx 2BLTH_{\mathrm{kv}}d_hb
```

Caching trades memory for computation. It does not eliminate attention to past tokens. The measured CPU SDPA and eager attention paths are not evidence of CUDA FlashAttention execution.

### 6.10 Quantization

For a conceptual symmetric INT8 weight quantizer with scale s:

```math
q=\mathrm{clip}\left(\mathrm{round}\left(\frac{w}{s}\right),-128,127\right),
\qquad \hat{w}=sq
```

This illustrates the basic scale-and-round operation, not the exact PyTorch kernel's quantizer. The dynamic CPU implementation quantizes supported Linear weights and quantizes activations at execution; embeddings and other components remain floating point. Quantization can change generated tokens and may or may not reduce latency on a given CPU.

### 6.11 Serving and review metrics

For one policy decision, total generated tokens include discarded responses. Aggregate throughput divides the sum of generated tokens by the sum of measured policy times:

```math
\mathrm{TPS}_{\mathrm{policy}}=
\frac{\sum_{i=1}^{n}\sum_{j=1}^{k_i}T_{ij}}
{\sum_{i=1}^{n}t_i}
```

The fixed-length runtime microbenchmark instead divides generated tokens by median generation time. Do not compare that measure directly to whole-policy throughput without accounting for reward scoring.

```math
\begin{aligned}
\mathrm{Speedup}&=\frac{\mathrm{TPS}_{\mathrm{new}}}{\mathrm{TPS}_{\mathrm{baseline}}} \\
\mathrm{LatencyReduction}(\%)&=
100\left(1-\frac{t_{\mathrm{new}}}{t_{\mathrm{baseline}}}\right) \\
\mathrm{SizeReduction}(\%)&=
100\left(1-\frac{S_{\mathrm{new}}}{S_{\mathrm{baseline}}}\right)
\end{aligned}
```

```math
\begin{aligned}
\mathrm{ExtraCandidateRate}&=\frac{\sum_i\mathbf{1}(k_i>1)}{n} \\
\mathrm{ReviewWinRate}&=\frac{W+0.5D}{W+L+D}
\end{aligned}
```

Here k_i is the number of candidates in a turn, and W, L, D count target wins, losses and ties. The blinded descriptive win rate is 50% if every comparison is a tie; that is not evidence of superiority. Timing quantiles use the observed latency distribution; session P95 is the nearest-rank 95th percentile.

More mathematical and experimental notes: [Research protocol](docs/RESEARCH_PROTOCOL.md).

## 7. Recorded results

### 7.1 Study provenance

The following results were recorded on 24 December 2026 with Python 3.12.10, PyTorch 2.16.0+cpu, Transformers 5.27.1, four CPU threads and training seed 31. Five raw aggregate JSON files are stored under [results/v2_study](results/v2_study/README.md); exact data and model fingerprints are in the training record. The original reference runtime and study are kept separately, not overwritten or mixed into the fresh run.

### 7.2 Reward learning and post-training

| Metric | Recorded value |
|---|---:|
| Reward train / validation / held-out pairs | 128 / 32 / 64 |
| Best validation reward accuracy | 62.50% |
| Held-out neural reward accuracy | 64.06% |
| Held-out length heuristic | 53.91% |
| Paired gain | +10.16 pp |
| 95% interval for reward accuracy | 51.56%–75.00% |
| 95% paired interval for gain | −3.91 to +24.22 pp |
| Reward train loss, first → last epoch | 0.668872 → 0.369627 |
| Trainable / total parameters | 61,440 / 134,576,448 |
| Training-stage elapsed time | 199.61 s |

| Policy stage | Held-out preference accuracy (24 pairs) | Mean normalized margin |
|---|---:|---:|
| Base | 54.17% | 0.052367 |
| SFT | 54.17% | 0.053387 |
| DPO | 54.17% | 0.053676 |
| Reward-guided RL | 54.17% | 0.053535 |

Reward optimization reduced fit loss by 44.74%. The observed held-out reward advantage is uncertain. The post-training stages did not produce a measured improvement in held-out preference accuracy. This negative result is retained; one pair in the 24-pair policy test corresponds to approximately 4.17 percentage points.

Source: [training_metrics.json](results/v2_study/training_metrics.json).

### 7.3 CPU inference performance

Same 109-token prompt, 12 fixed generated tokens, warmed serial repeats (three) with four threads.

| Configuration | Median generation time (s) | Median tokens/s | One-token call median (s) |
|---|---:|---:|---:|
| SDPA + KV cache | 1.748 | 6.865 | 0.475 |
| SDPA without cache | 3.617 | 3.318 | 0.293 |
| Eager + KV cache | 1.230 | 9.756 | 0.311 |
| INT8 + cache | 1.261 | 9.519 | 0.351 |

- Cache produces 2.07× throughput vs uncached SDPA; generated tokens match exactly.
- Cached eager is 1.42× faster in throughput than cached SDPA; generated tokens match exactly.
- Dynamic INT8 reduces serialized state from 538.167 MB to 248.138 MB (decimal MB), a 53.89% reduction. It is 1.39× faster than cached SDPA but slightly slower than cached eager in this workload.
- INT8 token-position identity is zero for this 12-token sample. Neither equal quality nor decreased semantic quality has been established; independent output-quality evaluation is needed.

Source: [inference_metrics.json](results/v2_study/inference_metrics.json).

### 7.4 Conversation serving policies

Six turns per strategy (two three-turn conversations), up to 12 output tokens:

| Policy | Candidates | Mean policy time (s) | Mean learned reward |
|---|---:|---:|---:|
| 135M only | 6 | 1.4311 | 0.7474 |
| 360M only | 6 | 2.1879 | 0.3688 |
| Alternating blend | 6 | 1.5832 | 0.6141 |
| Adaptive, threshold 0 | 6 | 1.2856 | 0.7474 |
| Rejection, threshold 0 | 6 | 1.2916 | 0.7474 |

Alternating blending selected 135M on four turns and 360M on two. It reduced mean policy latency by 27.64% relative to 360M-only, but was 10.62% slower than 135M-only. Neither adaptive nor rejection triggered a second candidate under the original zero threshold. The slight latency variation between these one-candidate strategies is descriptive, not evidence of a speed advantage.

| Blinded comparison (target vs baseline) | Wins | Losses | Ties | Half-tie win rate |
|---|---:|---:|---:|---:|
| Blend vs 135M | 1 | 2 | 3 | 41.67% |
| Blend vs 360M | 4 | 0 | 2 | 83.33% |
| Adaptive vs 135M | 0 | 0 | 6 | 50.00% |
| Rejection vs 135M | 0 | 0 | 6 | 50.00% |

These 24 ratings are blinded with respect to comparison identity, but reviewer independence and inter-rater agreement are not documented. Turns within a conversation are correlated. The small sample and truncated replies cannot establish general quality parity or superiority.

Sources: [conversation_metrics.json](results/v2_study/conversation_metrics.json), [blind_review_metrics.json](results/v2_study/blind_review_metrics.json).

### 7.5 Calibrated routing

A separate probe used four calibration prompts and median threshold 0.447267. Four new evaluation turns per policy:

| Policy | Candidates | Extra-candidate rate | Mean policy time (s) | Mean learned reward |
|---|---:|---:|---:|---:|
| 135M baseline | 4 | 0% | 1.2088 | 0.2483 |
| Adaptive escalation | 7 | 75% | 2.8145 | 0.2758 |
| Reward rejection | 7 | 75% | 2.3699 | 0.4287 |

Rejection raises mean learned reward by about 0.1805 with 1.96× baseline policy latency. Adaptive raises learned reward by about 0.0276 with 2.33× baseline latency. The adaptive policy invoked 360M on three turns and selected it once; rejection selected the sampled alternative twice. The scoring model is the same proxy used to select candidates, so this does not demonstrate a corresponding human quality improvement. The calibrated probe has no independent quality ratings. Forced-branch checks are separate.

Source: [routing_metrics.json](results/v2_study/routing_metrics.json).

### 7.6 Original reference study and feedback evidence

The earlier CPU experiment ([results/RESULTS.md](results/RESULTS.md)) includes:

- The same headline reward/policy accuracy values on the small public-data pilot; older training elapsed time 298.0 seconds.
- A 2.87× cache throughput gain with token parity and a 4.24× INT8 throughput gain vs cached FP32 SDPA, with changed output tokens and the same serialized-size reduction.
- A separate original routing calibration of 0.4519, used as the current UI default.
- Public human-preference replay ([feedback_replay_metrics.json](results/feedback_replay_metrics.json)): equal original and candidate holdout accuracy, with reduced training loss.

The old timings are tied to their old runtime; the new study is not a controlled before/after software performance comparison. Functional fixtures verify feedback training and consent, not population-level satisfaction. Fresh live user feedback and replay metrics should remain separately attributed.

## 8. Engineering and verification

The project separates request validation, HTTP routes, service orchestration, model execution, inference policies, storage, training and report generation. Model-free unit/contract tests use dependency injection; real-model smoke checks exercise the complete local runtime.

### 8.1 Quality checks

Run from the repository root using the project environment:

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe -m pytest -q
```

Expected for the verified source revision: dependency consistency passes, Ruff lint and format pass, 27 automated tests pass. Model downloads and a running server are not required for these tests. If editing Python source, use `ruff format .` within the venv to apply formatting, inspect the diff, then rerun all checks. The tests cover loss/gradient direction, adapter initialization and gradients, sequence context, prompt split isolation, consent, duplicate votes, policy behavior/accounting, API contracts, checkpoint integrity and reporting.

The `.github/workflows/ci.yml` workflow defines Linux and Windows quality checks on pushes/pull requests using model-free setup. It also scans installed dependencies. A point-in-time audit is not a security guarantee; hosted CI must be observed after a push. To run the dependency check locally (requires advisory service access):

```powershell
.\.venv\Scripts\python.exe -m pip_audit --local
.\.venv\Scripts\python.exe -c "from importlib.metadata import version; from pathlib import Path; Path('torch-audit.txt').write_text('torch=='+version('torch').split('+')[0]+'\n')"
.\.venv\Scripts\python.exe -m pip_audit --no-deps --disable-pip -r torch-audit.txt
```

The second scan handles CPU-specific version notation by checking the normalized public Torch version. Report failures rather than suppressing them.

See [current workbench verification](results/WORKBENCH_VERIFICATION.md), [earlier local verification](results/LOCAL_VERIFICATION.md) and [pilot verification](results/VERIFICATION.md) for execution records, not guarantees of every platform.

### 8.2 Runtime and failure handling

- The workbench initializes models and verifies shipped checkpoint digests at startup; CPU inference uses local files only.
- The FastAPI boundary validates types, lengths, supported enums and threshold bounds. Unknown request fields are rejected.
- Model operations are serialized with a lock; busy requests return HTTP 503 rather than starting uncontrolled concurrent inference/training. Failures are logged without reflecting arbitrary prompt text.
- SQLite connections explicitly close, including after transaction use, to avoid Windows file-handle cleanup errors.
- Consent is required for comparison storage and voting; unknown or duplicate votes are rejected. Normalized prompt groups cannot cross the feedback split.
- Candidate checkpoints and metric files are written separately; feedback training never overwrites the shipped head.
- The UI uses responsive layouts, explicit prerequisites for disabled options, live busy/error states, candidate traces, matching, and accessible status labels. Browser interaction and desktop/mobile dimensions were functionally checked during implementation.

| Workbench endpoint | Purpose |
|---|---|
| GET `/` | Workbench UI |
| GET `/status` | Loaded models, feedback eligibility and service counters |
| POST `/turn` | Conversation inference or blind/retry comparison |
| POST `/vote` | Save one consented preference |
| POST `/train` | Train a separate candidate reward head |
| GET `/research` | Checked-in reference evidence |

### 8.3 Local security boundary

The application is intended for one trusted local user, on loopback only. It does not provide authentication, TLS, multi-user isolation, encrypted feedback storage, comprehensive moderation or production guarantees. Do not expose the workbench through public tunnels, port forwarding or public hosting. Generated text is rendered as text, and Host/origin/request-size controls limit local HTTP misuse. Shipped checkpoint hashes verify integrity against the included manifest, not independently signed provenance. Use only trusted checkpoints.

See [SECURITY.md](SECURITY.md).

## 9. Optional serving and GPU experiments

### 9.1 Experimental local inference gateway

The original serving gateway in [server.py](alignserve/server.py) is distinct from the interactive workbench. It loads both compact models and a DPO adapter from `RUN_DIR`, assigns sessions deterministically (SHA-256 modulo 2) to small-only or alternating model blending, exposes `/health`, `/generate` and `/feedback`, and supports opt-in randomized comparisons.

To explore it locally after full setup, stop the workbench first. Use a separate ignored directory so the gateway's database is not mixed with live workbench feedback.

```powershell
$gateway = "runs\gateway_$(Get-Date -Format yyyyMMdd_HHmmss)"
New-Item -ItemType Directory -Path $gateway -ErrorAction Stop
Copy-Item .\artifacts\dpo_adapter.pt -Destination $gateway
$env:RUN_DIR = (Resolve-Path $gateway).Path
$env:MODELS_DIR = (Resolve-Path .\models).Path
$env:TORCH_THREADS = "4"
.\.venv\Scripts\python.exe -m uvicorn alignserve.server:app --host 127.0.0.1 --port 8001 --no-access-log
```

In a second terminal, from the root:

```powershell
Invoke-RestMethod http://127.0.0.1:8001/health
$body = @{ session_id="demo-001"; message="Explain a rainbow."; turn=0; max_tokens=24; compare=$false; consent=$false } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8001/generate -ContentType "application/json" -Body $body
```

The gateway returns the assigned arm, reply, token count, selected model and wall time. Set `compare=$true` in a new request for randomized A/B candidates; consent is required to store a comparison and vote. A real opt-in vote uses `/feedback` with a valid comparison ID, winner and consent.

The original gateway's separate export script uses its `comparisons` database schema, **not** the newer workbench's interactions schema. With the gateway stopped, in the original terminal that holds the `$gateway` variable, its database and output in the same ignored directory can be passed explicitly:

```powershell
.\.venv\Scripts\python.exe -m scripts.export_feedback --db "$gateway\feedback.sqlite" --output "$gateway\opt_in_preferences.jsonl"
```

After stopping the gateway, close the shell to discard process-only environment overrides (or restore any original values). This is an optional developer path, not required for the main research results.

### 9.2 Container and Kubernetes sketches

[Dockerfile](deploy/Dockerfile) and [local-kubernetes.yaml](deploy/local-kubernetes.yaml) describe the original gateway, not the workbench. The manifest requires pre-provisioned model and run PVCs, a local image and a cluster that supports network policy. The model volume is read-only; the run volume contains a trusted DPO adapter. The configuration specifies non-root execution, resource limits, probes, dropped capabilities and a deny-all network policy.

For an optional image build, use a clean source-only checkout as the context (the repository has no dedicated Docker ignore file; a working directory with models, caches and databases is inappropriate). Docker and network access are required:

```powershell
docker build -f deploy/Dockerfile -t alignserve:local .
```

The manifest is a single-node development sketch and has not been deployed or load-tested. Its deny-all network policy and local HTTP security mean it is not a ready public-serving deployment. No multi-region GPU orchestration, distributed model mesh, autoscaling or production A/B infrastructure is implemented. No Kubernetes installation is needed for the main workflow. See [SECURITY.md](SECURITY.md) before adapting it.

### 9.3 Optional CUDA and FlashAttention probe

[gpu/rmsnorm_probe.py](gpu/rmsnorm_probe.py) includes a CUDA RMSNorm kernel and a CUDA SDPA FlashAttention comparison. It checks numeric parity against a PyTorch reference and measures CUDA-event latency after warmup. It requires a compatible NVIDIA GPU, CUDA-enabled PyTorch, CUDA toolkit/compiler and supported build environment.

Use a separately configured project-local GPU environment; do not replace the CPU environment merely to try this probe. From that environment, run `python -m gpu.rmsnorm_probe` at the repository root. A CPU-only runtime reports CUDA unavailable and produces no GPU evidence. No GPU performance numbers were collected in the recorded CPU studies.

## 10. Repository structure and generated files

```text
AlignServe/
  alignserve/
    data.py                 Public preference parsing and grouped splits
    model.py                Local model loading, token masks and LoRA
    reward.py               Neural reward head and pairwise training
    posttrain.py            SFT, DPO, reward-guided REINFORCE
    run.py                  Offline reproducible training entry point
    inference.py            Actual generation and scripted conversations
    live_policy.py          Candidate generation/ranking and routing
    bench.py                Cache, attention, INT8 and conversation evaluation
    routing_probe.py        Threshold calibration and forced-branch tests
    review.py               Randomized comparison worksheet and key
    interaction.py          Consent and distinct prompt-group journal
    feedback_learning.py    Candidate head training
    replay.py               Public preference replay
    runtime.py              Local model/checkpoint lifecycle
    workbench.py            FastAPI workbench routes
    workbench_service.py    Request orchestration and locking
    reporting.py            Static measured report rendering
    contracts.py            Validated request schemas
    sqlite_store.py         Explicit database connection lifecycle
    integrity.py            Reference artifact integrity checks
    artifact_io.py          Atomic file writes
    http_security.py        Local request protections
    server.py               Separate original inference gateway
    feedback.py             Original gateway feedback store and assignment
    web/                    Canonical workbench HTML, CSS and JavaScript
  artifacts/                Small reference weights and manifest
  scripts/                  Downloads, reporting, scoring, export, smoke checks
  tests/                    Model-free test suite
  docs/                     Protocol, walkthrough, static dashboards
  results/                  Reference aggregate evidence and verification
    v2_study/               Recorded Windows study and five aggregate JSONs
  gpu/                      Optional CUDA kernel/FlashAttention source
  deploy/                   Optional Docker/Kubernetes gateway sketches
  .github/                  CI and dependency update configuration
  .gitignore
  requirements.txt
  requirements-service.txt
  requirements-dev.txt
  constraints.txt
  pyproject.toml
  project_environment.py
  setup_local.py
  start_local.py
  SECURITY.md
  README.md
```

The following are generated locally and excluded from Git:

| Directory/file | Contents |
|---|---|
| `.venv/` | Project-local interpreter environment and dependencies |
| `.cache/` | Download caches, temporary files and public dataset |
| `models/` | Downloaded base pretrained model weights |
| `runs/` | Fresh offline checkpoints, raw conversation records, reviews and HTML |
| `local_runs/` | Consented workbench database, candidate weights and metrics |
| `replay_runs/` | Public preference replay data, metrics and candidate weights |
| `.pytest_cache/`, `.ruff_cache/`, `__pycache__/` | Quality-tool/interpreter caches |
| SQLite files, logs and `.env` files | Local runtime and potentially sensitive data |

Keep `artifacts/` (small verified reference weights), `results/` (reviewed evidence), `docs/`, `tests/` and `.github/` to make the repository usable and reproducible. Do not delete downloaded models or the virtual environment merely to produce a source archive; instead omit them from a separate archive or use Git's tracked source.

## 11. Troubleshooting

| Symptom | Cause and next action |
|---|---|
| Only two serving strategies enabled | Small profile has no 360M model. Stop server, setup full, start full and reload. |
| Candidate reward selection disabled | No valid candidate checkpoint yet. Collect preferences and train, or verify the candidate file in the active local run directory. |
| Train candidate reward head disabled | Fewer than 12 distinct usable opted-in non-tie histories, or current operation running. Progress indicator explains remaining groups. |
| Generated text incomplete | Token cap or small-model limitations. Try 64–96 tokens for interactive inspection; keep benchmark cap fixed. |
| Threshold 10 still produces one candidate | Check the first score and active strategy. A second attempt occurs only if the score is below threshold. |
| Chosen reply is identical to the baseline | The alternative scored lower/tied, or a retry was not triggered. Inspect candidate count and reward; zero delta is valid. |
| `WinError 32` during temporary SQLite cleanup | An old version may leave connections open, or another process holds the file. Stop the server/other processes and use the updated SQLite connection wrapper. Do not bypass the test or disable cleanup. |
| `No module named ...` | Use the repository-local `.venv\Scripts\python.exe`, run from root and rerun setup if dependencies are missing. |
| Cannot load 360M or missing model revision | Confirm the full setup completed; retry the model download via setup with full profile. |
| Low memory/long CPU runs | Close competing processes; try Small or fewer threads; keep the workload and thread count consistent when comparing. |
| HTTP 503 / model busy | Wait for the current inference/training to finish; avoid parallel benchmarks and workbench use. |
| `Complete all review rows with A, B or TIE` | Open the correct run's CSV, fill every vote, save as CSV and rerun score (not export). |
| Cannot locate review CSV | Print `$run`; list that directory, not the checked-in results directory. |
| Report says no recognized measurement JSON | Complete the intended experiment and supply its actual source directory. |
| Graphs look outdated | `/research` shows original reference measurements; build/open fresh `$run/report.html` or the published Windows dashboard. |
| Equations display as raw text | View the rendered README on GitHub or in a Markdown preview that supports GitHub math fences. Plain-text previews still show the formulas and accompanying definitions. |

If the workbench shows an error, consult the server terminal and repeat the matching smoke test. Preserve previous output folders. Do not clear local feedback or regenerate a completed review worksheet to make tests pass.

## 12. Publishing and reproducibility

The source repository should contain the application, configuration, tests, reproducible scripts, small trusted reference checkpoints, and deliberately reviewed static evidence. Do not include raw public training data, personal conversation logs, databases, model weight downloads, virtual environments, answer keys from ongoing reviews or fresh unreviewed run directories. The checked-in historical review worksheet/key are reference examples, not newly rated evidence. Inspect content before publication.

### 12.1 Prepare evidence from a new run

Keep the original reference results unchanged. To publish a separate study, create a new named directory under `results/` and copy **only reviewed aggregate JSON** files into it. Record runtime, hardware, sample sizes, commands, seed, reviewer protocol and limitations in a study-specific Markdown file. The published Windows study is an example of this approach.

A fresh run can also yield a static report for a public dashboard. Build from its actual reviewed source; `--html` lets the output path be explicit:

```powershell
.\.venv\Scripts\python.exe -m scripts.build_results --source results/v2_study --html results/v2_study/report.html
```

This is an optional local re-render of the aggregate-only study. The published `docs/experiments/windows-cpu-study.html` has labels clarified to describe blinded rather than documented independent review. Do not replace that file blindly or claim independent reviewers without evidence. The generic builder from this source may use independent-review wording; inspect labels before publishing any new report. Rebuilding with `--source results` intentionally regenerates the original `docs/index.html` rather than the Windows dashboard.

### 12.2 Verify before committing

Run section 8.1 and the live smoke test. If Git is already initialized, preserve the existing history and origin. Confirm the project root and check which files would be committed:

```powershell
git status
git remote -v
git config --local --get user.name
git config --local --get user.email
git check-ignore -v .venv/ .cache/ models/ runs/ local_runs/ replay_runs/
git ls-files -- .venv .cache models runs local_runs replay_runs
git add --dry-run -A
```

The `git ls-files` command should print nothing for these ignored runtime directories. If it lists files, stop and remove them from tracking deliberately after inspecting the repository; adding ignore rules does not untrack existing files. Review staged paths and data. Keep Git identity project-specific rather than changing global author configuration.

For an existing repository, commit on a feature branch or a planned existing branch, push to the intended origin and review the pull request, including CI. For a brand new repository only, initialize Git with `git init -b main`, set the intended local identity using `git config --local user.name` and `git config --local user.email` with the appropriate values, create an empty remote repository, then stage and commit the reviewed files and push to that remote. Never force-push or reinitialize a repository merely to update documentation.

### 12.3 Static GitHub Pages demo

In the GitHub repository settings, configure Pages to deploy from the desired branch's `/docs` folder. Once built, the site root presents the original static evidence, and `/experiments/windows-cpu-study.html` beneath the site URL presents the recorded Windows study. For example:

```text
https://<account>.github.io/<repository>/experiments/windows-cpu-study.html
```

GitHub Pages serves static assets only. It does not run the Python model service, execute post-training or collect real feedback. Review Actions and Pages deployment status rather than assuming success.

## 13. Limitations and future work

| Research direction | Implemented evidence | Remaining boundary |
|---|---|---|
| Reward signals | Neural ranking, public human labels, local explicit and retry preferences | No large-scale implicit user-signal corpus; reward is a proxy |
| Post-training | SFT, DPO, LoRA, small REINFORCE updates | No measured policy accuracy gain, no PPO/GRPO, limited CPU budget |
| Response selection | Bounded rejection and adaptive routing, threshold calibration, full trace | Calibrated test lacks independent ratings; explore multiple thresholds |
| Model blending | Actual turn-level switching with shared text history and blinded comparison | No proven quality parity or superiority; two small models only |
| Inference | Real CPU cache, eager/SDPA and INT8 tests | Short serial workload; no concurrency or semantic quantization quality validation |
| GPU | Optional custom RMSNorm and FlashAttention probe | Not executed on compatible hardware; no GPU performance claim |
| Infrastructure | Local FastAPI gateway, Docker and Kubernetes sketch | No production service, batching, GPU scheduling or multi-region cluster |
| Product experimentation | Deterministic session assignment and opt-in preferences | No live retention, conversation-length lift, monetization or powered A/B study |

The most valuable follow-up is a larger, preregistered comparison across seeds, independent prompt groups, longer completions, independent blinded reviewers and workload-matched latency trials. Tune routing thresholds on validation workloads only; evaluate the quality/latency/token Pareto frontier on untouched test data. Measure peak RSS/VRAM separately from serialized state size and measure actual streaming TTFT, concurrent throughput and tail latency under load.

For product-level experiments, use consented participant/session-level randomization with clear primary outcomes, guardrails and power calculations. Preference choices, satisfaction and safe user experience must be measured separately from reply length; silence is not automatically negative feedback. Retention and monetization require real users, appropriate consent and long-term measurement. No such outcomes are claimed by the current project.

## References

- [Rewarding Chatbots for Real-World Engagement with Millions of Users](https://arxiv.org/abs/2303.06135) — interaction-derived reward learning and conversational engagement.
- [Blending Is All You Need](https://arxiv.org/abs/2401.02994) — serving multiple smaller models within conversations.
- [Training Language Models to Follow Instructions with Human Feedback](https://arxiv.org/abs/2203.02155) — SFT and RLHF.
- [Training a Helpful and Harmless Assistant with Reinforcement Learning from Human Feedback](https://arxiv.org/abs/2204.05862) and [HH-RLHF dataset](https://github.com/anthropics/hh-rlhf).
- [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://arxiv.org/abs/2305.18290).
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685).
- [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135).
- [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) and [SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct).
- [GitHub mathematical expression format](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/writing-mathematical-expressions).

The public model and dataset licenses and terms apply to their respective material. Research references motivate the experiments; published outcomes in those papers are not measurements of AlignServe.
