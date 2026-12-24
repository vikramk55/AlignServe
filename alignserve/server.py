"""Small self-hosted serving prototype. One process, serialized model calls."""

import os
import secrets
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

import torch
from fastapi import FastAPI, HTTPException
from pydantic import Field

from .contracts import StrictRequest, Winner
from .feedback import FeedbackStore, arm
from .http_security import protect_local_app
from .inference import generate, select_turn, turn_history
from .model import LARGE, add_adapters, load, restore

MODELS = Path(os.environ.get("MODELS_DIR", "models"))
RUN = Path(os.environ.get("RUN_DIR", "runs"))
lock = Lock()
state = {}


@asynccontextmanager
async def lifespan(app):
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
    RUN.mkdir(parents=True, exist_ok=True)
    small, st = load(MODELS)
    add_adapters(small)
    restore(small, torch.load(RUN / "dpo_adapter.pt", map_location="cpu", weights_only=True))
    big, bt = load(MODELS, LARGE)
    state.update(
        models=[small, big],
        tok=[st, bt],
        feedback=FeedbackStore(RUN / "feedback.sqlite"),
        requests=0,
        failures=0,
    )
    try:
        yield
    finally:
        state.clear()


app = FastAPI(
    title="AlignServe local research gateway",
    lifespan=lifespan,
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
protect_local_app(app)


class Request(StrictRequest):
    session_id: str = Field(min_length=1, max_length=128)
    history: str = Field(default="", max_length=8000)
    message: str = Field(min_length=1, max_length=1000)
    turn: int = Field(default=0, ge=0, le=100)
    max_tokens: int = Field(default=32, ge=4, le=96)
    compare: bool = False
    consent: bool = False


class Vote(StrictRequest):
    comparison_id: str = Field(min_length=1, max_length=128)
    winner: Winner
    consent: bool = False


@app.get("/health")
def health():
    return {
        "ready": bool(state),
        "requests": state.get("requests", 0),
        "failures": state.get("failures", 0),
    }


@app.post("/generate")
def complete(req: Request):
    start = time.perf_counter()
    assignment = arm(req.session_id)
    i = select_turn(assignment, req.turn)
    prompt = turn_history(req.history, req.message)
    if not state:
        raise HTTPException(503, "model startup in progress")
    if not lock.acquire(timeout=5):
        raise HTTPException(503, "model busy; retry later")
    try:
        state["requests"] += 1
        first = generate(
            state["models"][i], state["tok"][i], ("135M", "360M")[i], prompt, req.max_tokens
        )
        response = {
            "arm": assignment,
            "response": first.text,
            "generated_tokens": first.tokens,
            "model": first.model,
        }
        if req.compare:
            j = 1 - i
            second = generate(
                state["models"][j], state["tok"][j], ("135M", "360M")[j], prompt, req.max_tokens
            )
            candidates = [first.text, second.text]
            if secrets.randbelow(2):
                candidates.reverse()
            cid = str(uuid.uuid4())
            stored = state["feedback"].record(cid, prompt, *candidates, assignment, req.consent)
            response = {
                **response,
                "comparison_id": cid if stored else None,
                "A": candidates[0],
                "B": candidates[1],
                "feedback_enabled": stored,
            }
            # Do not reveal which model produced A/B in comparison mode.
            response.pop("response")
            response.pop("model")
            response.pop("generated_tokens")
        response["wall_seconds"] = time.perf_counter() - start
        return response
    except Exception as exc:
        state["failures"] += 1
        raise HTTPException(500, "generation failure") from exc
    finally:
        lock.release()


@app.post("/feedback")
def feedback(req: Vote):
    if not state:
        raise HTTPException(503, "model startup in progress")
    try:
        ok = state["feedback"].vote(req.comparison_id, req.winner, req.consent)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if not ok:
        raise HTTPException(409, "Consent missing, invalid comparison, or already rated")
    return {"stored": True}
