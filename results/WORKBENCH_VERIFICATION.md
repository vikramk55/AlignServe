# Current workbench verification

This is a functional verification record, not a new controlled research benchmark. The raw earlier measurements and four trained reference checkpoints are preserved unchanged.

## Verified environment

- Linux x86-64, Python 3.12, PyTorch 2.16.0+cpu, Transformers 5.27.1.
- Real pinned 135M and 360M SmolLM2 weights loaded from local safetensors with the original trained adapter and reward head.
- Ruff lint and formatting checks passed across the Python source; JavaScript syntax and frontend formatting checked.
- 27 automated model-free tests passed; dependency consistency check passed.
- Installed-package audit reported no known vulnerabilities among packages it could audit; the CPU-specific Torch version was skipped by the local scanner, and its normalized public release 2.16.0 was scanned separately with no known vulnerability reported. This is a point-in-time advisory result, not a security guarantee.

## Functional checks

| Check | Outcome |
|---|---|
| Small and full model loading | Passed on Linux CPU |
| Baseline and bounded rejection with real generation | Passed |
| Full-profile blend and adaptive escalation | Passed |
| Blind comparison and no-consent storage isolation | Passed |
| Candidate training below 12 groups | Rejected as expected |
| Candidate training with 12 distinct test-only fixtures | Passed; 8 fit / 2 validation / 2 holdout groups and six actual optimization epochs |
| Candidate head selection | Passed |
| Real reward fit, SFT, DPO and reward-guided RL backward | Passed with minimal test fixtures |
| Real cache on/off, eager attention, dynamic INT8 | Passed with reduced verification workload; legacy dynamic quantization emitted deprecation warnings |
| Actual Chromium workbench interactions | Passed: 1366×900 desktop and 390×844 mobile dimensions, one/two candidates, matched charts, session metrics, full-model gating, training action and six-epoch loss chart |
| Reference and isolated new-result report generation | Passed; raw result JSON not modified |

All fixture preferences are synthetic verification inputs, not recruited user feedback or evidence of engagement. Smoke results, local databases, candidate checkpoints, base models, and caches were kept outside the delivered source archive. Performance numbers from earlier research remain attributed to their original runtime. Re-run a properly controlled workload on the new stack before comparing performance.

## Open verification boundaries

Windows and macOS execution, hosted GitHub Actions, Docker/Kubernetes deployment, GPU kernels and FlashAttention were not executed here. Windows CPU wheel availability was checked; the CI matrix is configured for Windows and Linux. The complete original public-data research runs on the updated dependency stack were not repeated. Production identity, encrypted storage, TLS, signed build provenance, threat modeling, scalability/load testing and upstream service monitoring are outside the local workbench scope. See `SECURITY.md`. Dynamic INT8 works in the verified runtime but its underlying PyTorch API is deprecated.
