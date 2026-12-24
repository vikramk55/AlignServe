# Local security and deployment boundary

AlignServe is a single-user research application. Use it only on a trusted machine and with non-sensitive prompts. Start the workbench on loopback; do not expose it with a tunnel, public reverse proxy, port forwarding through an external network, or a public service. It does not provide user authentication, access isolation, TLS termination, encrypted database storage, content moderation or production service-level guarantees.

## Data and runtime controls

- The application accepts bounded typed requests, rejects unknown fields and limits request size. The workbench restricts Host values and cross-origin state-changing requests. Generated text is rendered as text, not inserted as HTML.
- Model checkpoints are loaded from local safetensors; custom model code is disabled. Bundled adapter and head files are checked against the shipped SHA-256 manifest before the workbench loads them. The manifest checks integrity but is not an independently signed supply-chain attestation. Use only trusted local checkpoints.
- Consent is required to store comparisons and preferences in SQLite. Normal chat is not persisted. The local feedback database is plaintext and ignored by Git. Do not submit secrets or personal information. Stop the server and back up or remove `local_runs/` to delete feedback and candidate files.
- Raw public datasets, downloaded weights, virtual environments, caches and local results are excluded from source control. Public data downloads use fixed HTTPS sources and bounded transfers. Model downloads target exact repository revisions through the Hugging Face client.
- Versions are pinned; run dependency audits before publishing or deploying. A clean scan does not establish absence of all vulnerabilities. The model download client may reach its provider's CDN; external network allowlisting is an infrastructure responsibility.

## Development deployment

The Dockerfile and Kubernetes manifest under `deploy/` are a separate experimental gateway, not the workbench. They use a non-root container, read-only root filesystem (Kubernetes), dropped capabilities, local model volumes and a deny-all network policy. The manifest assumes a local cluster supporting network policy and pre-created PVCs; it has not been deployed or load-tested here. For production, implement identity and authorization, TLS, secret management, encrypted persistence, signed build provenance and image digests, network controls, logging/alerting, backups, capacity planning and adversarial safety evaluation. No public cloud resources are provisioned by this repository.
