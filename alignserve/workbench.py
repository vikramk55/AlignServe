"""FastAPI adapter for the local workbench; model work is delegated to a service."""

import argparse
import logging
import os
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi import Request as HTTPRequest
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .contracts import Request, Vote
from .http_security import protect_local_app
from .workbench_service import WorkbenchError, WorkbenchService

ROOT = Path(__file__).resolve().parents[1]
LOGGER = logging.getLogger(__name__)


def default_service() -> WorkbenchService:
    from .runtime import load_service

    return load_service()


def get_service(request: HTTPRequest) -> WorkbenchService:
    service = getattr(request.app.state, "service", None)
    if service is None:
        raise HTTPException(503, "Models loading")
    return service


def create_app(factory: Callable[[], WorkbenchService] = default_service) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = factory()
        try:
            yield
        finally:
            app.state.service = None

    app = FastAPI(
        title="AlignServe local workbench",
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    protect_local_app(app)
    app.mount("/assets", StaticFiles(directory=ROOT / "alignserve/web/assets"), name="assets")

    @app.exception_handler(WorkbenchError)
    async def service_error(_request, exc):
        return JSONResponse({"detail": exc.detail}, status_code=exc.status)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_request, exc):
        # Do not reflect arbitrary request text in validation errors.
        errors = [{"loc": error["loc"], "type": error["type"]} for error in exc.errors()]
        return JSONResponse({"detail": errors}, status_code=422)

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(ROOT / "alignserve/web/index.html")

    @app.get("/research", include_in_schema=False)
    def research():
        return FileResponse(ROOT / "docs/index.html")

    @app.get("/status")
    def status(service: WorkbenchService = Depends(get_service)):
        return service.status()

    @app.post("/turn")
    def turn(req: Request, service: WorkbenchService = Depends(get_service)):
        return service.turn(req)

    @app.post("/vote")
    def vote(req: Vote, service: WorkbenchService = Depends(get_service)):
        return service.vote(req)

    @app.post("/train")
    def train(service: WorkbenchService = Depends(get_service)):
        return service.train()

    return app


app = create_app()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile", choices=["small", "full"], default="small")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or not 1 <= args.threads <= 32:
        parser.error("Use port 1–65535 and 1–32 CPU threads.")
    os.environ["ALIGN_PROFILE"] = args.profile
    os.environ["TORCH_THREADS"] = str(args.threads)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    import uvicorn

    uvicorn.run("alignserve.workbench:app", host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
