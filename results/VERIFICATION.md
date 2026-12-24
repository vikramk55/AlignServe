# Verification record

## Executed in the CPU research environment
- Intel Xeon Platinum 8573C reported by /proc/cpuinfo; four Torch CPU threads; Python 3.12.16, PyTorch 2.6.0+cpu, Transformers 4.48.3.
- Both exact SmolLM2 model revisions downloaded and loaded. Public helpful-base HH-RLHF gzip dataset digests recorded.
- Neural reward head trained and evaluated. LoRA SFT (12 updates), DPO (10 updates), and reward-guided sequence REINFORCE (4 updates) executed, saved adapter snapshots, held-out evaluation performed. No measurable preference accuracy improvement from policy updates in the tiny evaluation.
- Real CPU inference measured with cache on/off, eager attention, dynamic INT8. Cache and eager greedy token parity passed; INT8 token identity failed in the short compared sequence, a quality limitation, not a false success claim.
- Five actual multi-turn strategies evaluated, including 135M→360M→135M alternating in each conversation. Initial threshold triggered no retries; retained the finding and ran separate fresh-prompt calibration. Calibrated routing and rejection each triggered 3/4 extra-candidate turns; forced branch real-generation checks passed.
- Actual FastAPI TestClient lifespan loaded both models; generated blind candidates, stored an explicitly consented vote, rejected duplicate vote. Temporary test feedback removed. Unit tests for consent-off also passed. No live human test or public production deployment.
- Eleven unit tests passed (see test_run.txt). Python modules compiled. Deployment YAML parsed; not deployed.
- Model artifacts from the run included in artifacts/ with SHA-256 manifest; original base model weights and public raw datasets are not packaged.
- Static HTML generated from actual JSON and checked for expected values and structure. The layout was designed responsively; live browser rendering was not verified.

## Not executed
- GPU custom RMSNorm CUDA compilation, GPU FlashAttention benchmark and actual Kubernetes/container deployment. Source supplied as extension only.
- Independent blinded review of generated replies, powered real-world A/B tests, retention or monetization. Review sheet is empty by design, not fabricated ratings.
- Multi-GPU orchestration, throughput under concurrent load, safety evaluation or production availability. Scope is single-machine research pilot.
