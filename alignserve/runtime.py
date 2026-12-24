"""Own model initialization, checkpoint loading and real inference operations."""

import logging
import os
import secrets
import time
import uuid
from pathlib import Path

import torch

from .contracts import Request
from .feedback_learning import train_candidate
from .inference import generate
from .integrity import verify_artifacts
from .interaction import InteractionStore
from .live_policy import respond
from .model import LARGE, add_adapters, load, restore
from .reward import NeuralReward
from .workbench_service import WorkbenchService

ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger(__name__)


class LocalRuntime:
    """Loaded model state lives for a single application lifespan."""

    def __init__(self, models, tokenizers, head, candidate, profile, store, runs):
        self.models = models
        self.tokenizers = tokenizers
        self.head = head
        self.candidate = candidate
        self.profile = profile
        self.store = store
        self.runs = runs

    @property
    def model_names(self):
        return ["135M", "360M"][: len(self.models)]

    @property
    def candidate_available(self):
        return self.candidate is not None

    def conversation(self, request: Request, prompt: str, turns: int) -> dict:
        head = self.candidate if request.head == "candidate" else self.head
        return respond(
            self.models,
            self.tokenizers,
            head,
            prompt,
            request.strategy,
            turns,
            request.max_tokens,
            request.threshold,
        )

    def comparison(self, request: Request, prompt: str) -> dict:
        started = time.perf_counter()
        first = generate(self.models[0], self.tokenizers[0], "135M", prompt, request.max_tokens)
        if request.mode == "blind" and len(self.models) == 2:
            second = generate(
                self.models[1], self.tokenizers[1], "360M", prompt, request.max_tokens
            )
        else:
            second = generate(
                self.models[0],
                self.tokenizers[0],
                "135M sampled",
                prompt,
                request.max_tokens,
                sample=True,
            )
        a, b = first.text, second.text
        if request.mode == "blind" and secrets.randbelow(2):
            a, b = b, a
        cid = str(uuid.uuid4())
        source = "blind_pair" if request.mode == "blind" else "retry_choice"
        saved = self.store.record(cid, prompt, a, b, source, request.consent)
        return {
            "mode": request.mode,
            "A": a,
            "B": b,
            "comparison_id": cid if saved else None,
            "stored": saved,
            "same_response": a.strip() == b.strip(),
            "seconds": time.perf_counter() - started,
            "generated_tokens": first.tokens + second.tokens,
        }

    def train(self, pairs):
        candidate, metrics = train_candidate(
            self.models[0], self.tokenizers[0], self.head, pairs, self.runs
        )
        self.candidate = candidate
        return metrics


def load_head(path: Path, width: int) -> NeuralReward:
    head = NeuralReward(width)
    head.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return head.eval().requires_grad_(False)


def load_service() -> WorkbenchService:
    model_dir = Path(os.environ.get("MODELS_DIR", ROOT / "models"))
    runs = Path(os.environ.get("WORKBENCH_RUNS", ROOT / "local_runs"))
    profile = os.environ.get("ALIGN_PROFILE", "small")
    threads = int(os.environ.get("TORCH_THREADS", "4"))
    if profile not in ("small", "full") or not 1 <= threads <= 32:
        raise ValueError("Use a small/full profile and 1–32 CPU threads.")
    verify_artifacts(ROOT / "artifacts", ("dpo_adapter.pt", "reward_head.pt"))
    runs.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(threads)
    model, tok = load(model_dir)
    add_adapters(model)
    restore(
        model, torch.load(ROOT / "artifacts/dpo_adapter.pt", weights_only=True, map_location="cpu")
    )
    head = load_head(ROOT / "artifacts/reward_head.pt", model.config.hidden_size)
    models, tokenizers = [model], [tok]
    if profile == "full":
        large, large_tok = load(model_dir, LARGE)
        models.append(large)
        tokenizers.append(large_tok)
    candidate_file = runs / "candidate_reward_head.pt"
    candidate = (
        load_head(candidate_file, model.config.hidden_size) if candidate_file.exists() else None
    )
    store = InteractionStore(runs / "feedback.sqlite")
    runtime = LocalRuntime(models, tokenizers, head, candidate, profile, store, runs)
    LOGGER.info(
        "model_runtime_ready profile=%s threads=%d models=%d", profile, threads, len(models)
    )
    return WorkbenchService(runtime, store)
