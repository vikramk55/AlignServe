"""Defense in depth for the single-user loopback research service."""

import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

LOGGER = logging.getLogger(__name__)


def protect_local_app(app: FastAPI) -> None:
    """Block hostile Host/origin values; no public access or browser CORS permission."""

    @app.middleware("http")
    async def safe_browser_requests(request: Request, call_next):
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            length = request.headers.get("content-length")
            if length is None or not length.isdecimal():
                return JSONResponse({"detail": "Content-Length required."}, status_code=411)
            if int(length) > 512 * 1024:
                return JSONResponse({"detail": "Request exceeds size limit."}, status_code=413)
            origin = request.headers.get("origin")
            expected = f"{request.url.scheme}://{request.url.netloc}"
            if (origin and origin != expected) or request.headers.get(
                "sec-fetch-site"
            ) == "cross-site":
                LOGGER.warning("cross_origin_mutation_rejected")
                return JSONResponse(
                    {"detail": "Cross-origin requests are not allowed."}, status_code=403
                )
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; connect-src 'self'; object-src 'none'; "
            "base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
        )
        return response

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
