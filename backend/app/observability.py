"""Production monitoring for the ConverterIQ API: structured JSON logs + request tracing.

Every log line is one JSON object on stdout. Cloud Run forwards stdout to Cloud Logging,
which parses JSON automatically: `severity` becomes the log level, `message` the text,
and every other key a queryable field under jsonPayload. Locally the same lines appear in
`docker compose logs api`.

What is logged
  request    one line per HTTP request: method, path, status, latency_ms, request_id
  predict    one line per /api/predict: verdict label, confidence, n_cycles, in_distribution,
             amplitude_ok, ood_flagged, ood_fraction (CNN only), inference_ms, model_version, filename
  ood_load   once at startup (CNN): whether the OOD threshold is in use, or why not (WARNING)
  explain    one line per /api/rag/explain: label, k, n_passages, best_distance,
             generation model, latency_ms
  error      unhandled exceptions with stack trace, severity ERROR

Request id: taken from the X-Request-ID header if the client sends one, otherwise generated;
echoed back in the response header. On Cloud Run the X-Cloud-Trace-Context header is also
copied into logging.googleapis.com/trace so request and application logs group together.

Usage in main.py:
    from .observability import install_observability, log_event
    install_observability(app)
    log_event("predict", label=..., confidence=...)
"""
from __future__ import annotations

import json
import logging
import os
import sys
import time
import traceback
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

SERVICE = os.getenv("K_SERVICE", "converter-iq-api")          # set automatically on Cloud Run
REVISION = os.getenv("K_REVISION", "local")
PROJECT = os.getenv("GCP_PROJECT", "")
_request_id: ContextVar[str] = ContextVar("request_id", default="-")
_trace: ContextVar[str] = ContextVar("trace", default="")

_SEVERITY = {"DEBUG": "DEBUG", "INFO": "INFO", "WARNING": "WARNING", "ERROR": "ERROR", "CRITICAL": "CRITICAL"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "severity": _SEVERITY.get(record.levelname, "DEFAULT"),
            "message": record.getMessage(),
            "time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "service": SERVICE,
            "revision": REVISION,
            "request_id": _request_id.get(),
            "logger": record.name,
        }
        if _trace.get():
            payload["logging.googleapis.com/trace"] = _trace.get()
        extra = getattr(record, "event", None)
        if extra:
            payload.update(extra)
        if record.exc_info:
            payload["stack_trace"] = "".join(traceback.format_exception(*record.exc_info))
        return json.dumps(payload, default=str)


def configure_logging(level: str | None = None) -> logging.Logger:
    root = logging.getLogger()
    root.handlers.clear()
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(JsonFormatter())
    root.addHandler(h)
    root.setLevel(level or os.getenv("LOG_LEVEL", "INFO"))
    for noisy in ("uvicorn.access",):                 # replaced by our request line
        logging.getLogger(noisy).disabled = True
    return logging.getLogger("converteriq")


log = configure_logging()


def log_event(event: str, level: int = logging.INFO, **fields) -> None:
    """Emit one structured line, e.g. log_event("predict", label="Healthy", confidence=0.93)."""
    log.log(level, event, extra={"event": {"event": event, **fields}})


def install_observability(app: FastAPI) -> None:
    @app.middleware("http")
    async def _request_logging(request: Request, call_next):
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        _request_id.set(rid)
        tc = request.headers.get("x-cloud-trace-context", "")
        _trace.set(f"projects/{PROJECT}/traces/{tc.split('/')[0]}" if tc and PROJECT else "")
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("unhandled exception", extra={"event": {"event": "error", "method": request.method, "path": request.url.path}})
            response = JSONResponse({"detail": "internal error", "request_id": rid}, status_code=500)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        if request.url.path != "/api/health":           # keep health probes out of the request log
            log_event("request", method=request.method, path=request.url.path,
                      status=response.status_code, latency_ms=latency_ms,
                      level=logging.WARNING if response.status_code >= 500 else logging.INFO)
        response.headers["X-Request-ID"] = rid
        return response
