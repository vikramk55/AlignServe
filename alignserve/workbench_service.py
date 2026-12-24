"""Application orchestration separated from HTTP and model implementation."""

import logging
from collections.abc import Iterable
from contextlib import contextmanager
from threading import Lock
from typing import Any, Protocol

from .contracts import Request, Vote

LOGGER = logging.getLogger(__name__)


class WorkbenchError(Exception):
    """An anticipated, safe-to-display service failure."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status = status
        self.detail = detail


class ModelRuntime(Protocol):
    """Small dependency boundary so API/service tests need no model downloads."""

    profile: str

    @property
    def model_names(self) -> list[str]: ...

    @property
    def candidate_available(self) -> bool: ...

    def conversation(self, request: Request, prompt: str, turns: int) -> dict: ...

    def comparison(self, request: Request, prompt: str) -> dict: ...

    def train(self, pairs: list[tuple[str, str, str, str]]) -> dict: ...


class PreferenceStore(Protocol):
    def stats(self) -> dict: ...

    def pairs(self) -> list[tuple[str, str, str, str]]: ...

    def vote(self, cid: str, winner: str, consent: bool) -> bool: ...


def conversation_prompt(request: Request) -> str:
    history = "".join(
        "\n\n" + ("Human" if turn.role == "user" else "Assistant") + ": " + turn.content
        for turn in request.history
    )
    return history + "\n\nHuman: " + request.message


class WorkbenchService:
    """Serialize model work and keep consent, persistence and HTTP concerns separate."""

    def __init__(self, runtime: ModelRuntime, store: PreferenceStore):
        self.runtime = runtime
        self.store = store
        self._lock = Lock()
        self._metrics_lock = Lock()
        self._requests = 0
        self._failures = 0
        self._busy_rejections = 0

    @contextmanager
    def _operation(self) -> Iterable[None]:
        if not self._lock.acquire(timeout=1):
            with self._metrics_lock:
                self._busy_rejections += 1
            LOGGER.warning("model_operation_busy")
            raise WorkbenchError(503, "Model busy. Try again shortly.")
        try:
            with self._metrics_lock:
                self._requests += 1
            yield
        except ValueError as exc:
            with self._metrics_lock:
                self._failures += 1
            LOGGER.warning("model_input_validation_failed")
            raise WorkbenchError(422, "Model operation rejected invalid input.") from exc
        except Exception as exc:
            with self._metrics_lock:
                self._failures += 1
            LOGGER.error("model_operation_failed type=%s", type(exc).__name__)
            if isinstance(exc, WorkbenchError):
                raise
            raise WorkbenchError(500, "Model operation failed. Check local service logs.") from exc
        finally:
            self._lock.release()

    def status(self) -> dict[str, Any]:
        with self._metrics_lock:
            service_metrics = {
                "model_operations": self._requests,
                "failed_operations": self._failures,
                "busy_rejections": self._busy_rejections,
            }
        return {
            "profile": self.runtime.profile,
            "models": self.runtime.model_names,
            "candidate_available": self.runtime.candidate_available,
            **self.store.stats(),
            **service_metrics,
        }

    def turn(self, request: Request) -> dict:
        with self._operation():
            if request.head == "candidate" and not self.runtime.candidate_available:
                raise WorkbenchError(409, "Train a candidate reward head first.")
            prompt = conversation_prompt(request)
            turns = sum(turn.role == "assistant" for turn in request.history)
            if request.mode == "chat":
                if (
                    request.strategy in ("large", "blend", "adaptive")
                    and "360M" not in self.runtime.model_names
                ):
                    raise WorkbenchError(
                        422, "This strategy requires the full profile (360M model)."
                    )
                return {"mode": "chat", **self.runtime.conversation(request, prompt, turns)}
            return self.runtime.comparison(request, prompt)

    def vote(self, request: Vote) -> dict:
        if not self.store.vote(request.comparison_id, request.winner, request.consent):
            raise WorkbenchError(
                409, "Vote not saved (consent missing, invalid ID, or already voted)."
            )
        return {"saved": True, **self.store.stats()}

    def train(self) -> dict:
        with self._operation():
            groups = self.store.stats()["unique_prompt_groups"]
            if groups < 12:
                raise WorkbenchError(
                    422,
                    f"Collect at least 12 distinct usable prompt histories; currently {groups}.",
                )
            return self.runtime.train(self.store.pairs())
