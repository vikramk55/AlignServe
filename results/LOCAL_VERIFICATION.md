# Local workbench verification

Reference execution record for the local workbench and feedback-learning pipeline.

## Executed
- Linux x86-64 CPU: Python 3.12.16, torch 2.6.0+cpu, Transformers 4.48.3; used pinned local 135M and 360M models and included original adapter/reward artifacts.
- 14 automated tests passed, including loss gradient direction, exact prompt group isolation, opt-in feedback, retry source, duplicate rejection and insufficient-data protection.
- Real FastAPI TestClient small-profile smoke: HTML endpoint served, 135M generation, forced two-candidate rejection, no-consent comparison, real retry choice recorded, duplicate vote blocked, small-profile adaptive request correctly rejected, insufficient-feedback training blocked.
- Real full-profile smoke: both models loaded, 360M actually selected in the second alternating turn, forced adaptive escalation generated two actual candidates.
- Public human preference replay: 16 distinct public human-labelled prompt groups outside original pilot selections entered through event storage and vote formation. Real frozen-transformer features, separate candidate neural head trained for six epochs, isolated 10/3/3 splits. Baseline and candidate held-out accuracy both 66.67%; no improvement claimed. Replay metrics retained; raw database and candidate checkpoint excluded from archive.
- Full-profile HTTP smoke script exercised a running local Uvicorn service with real 135M and 360M generation, forced rejection and adaptive escalation, alternating turn selection, and a no-consent comparison. The output is in http_smoke.txt. No stored comparisons were created.
- Project environment settings checked for repository-local cache paths, virtual-environment-only installation configuration and absence of parent environment mutation.
- HTML and JavaScript syntax checked; prior evidence regenerated with replay results. Actual API tested; full browser visual rendering not verified because browser executable unavailable.

## Boundaries
- The included setup/start scripts are designed for supported 64-bit Python 3.12 platforms; Windows and macOS were not directly executed in the verification environment. Initial package and pinned weight downloads require network; local inference requires sufficient CPU/RAM/disk. No guarantee on every machine.
- Votes in the smoke test were automated functional test choices, not research labels or actual product telemetry; temporary database removed. The scientifically valid replay uses existing public human labels, not new live users. No retention or monetization metrics.
- Earlier SFT/DPO/reward-RL, CPU speed, cache and quantization measurements preserved; no new performance measurement from local workbench smoke test. GPU kernels/FlashAttention and Kubernetes remain unexecuted.
- Local UI training uses the same candidate trainer exercised by replay; endpoint low-data path tested, not a large real-user feedback training study.
- Workbench is loopback-only; no public deployment, authentication, broad safety evaluation, concurrency scalability or retention claim.
