"""
FastAPI entrypoint.

Run with: uvicorn app.main:app --reload
"""
from contextlib import asynccontextmanager
from pathlib import Path
import sys

# Ensure repository root and backend package dir are importable regardless of launch directory
_BACKEND_DIR = Path(__file__).resolve().parent.parent
_REPO_ROOT = _BACKEND_DIR.parent
for _p in (str(_REPO_ROOT), str(_BACKEND_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import (
    get_cors_allowed_origins,
    is_ml_inference_enabled,
    is_production,
    validate_startup_config,
)
from app.services.auth_service import is_request_https
from app.db import check_db_health, dispose_engine, init_db
from app.routers import (
    auth,
    telemetry,
    consent,
    alerts,
    risk_history,
    companion,
    family,
    groups,
    safe_zones,
    model_comparison,
    wearable,
    care,
    care_phase2,
    care_phase3,
    care_phase4,
)
from app.services.external_monitoring import external_notifier
from app.services.inference_service import (
    async_warmup_inference_engine,
    is_inference_engine_warmed_up,
)
from app.services.telemetry_monitor import telemetry_silence_monitor
from app.websocket import risk_stream


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Fail closed on startup in production if JWT/CORS/WS configuration is unsafe.
    validate_startup_config()
    await init_db()
    await async_warmup_inference_engine()
    telemetry_silence_monitor.start()
    try:
        yield
    finally:
        await telemetry_silence_monitor.stop()
        await external_notifier.flush_pending(timeout_sec=2.0, cancel_on_timeout=True)
        await risk_stream.close_all_connections(code=1001, reason="Server shutting down")
        await dispose_engine()


app = FastAPI(
    title="Predictive Geofencing Backend",
    description="Ingests telemetry, runs state machines (PDR hysteresis, "
                 "battery pulse), and streams risk updates to the dashboard.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_allowed_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Companion-Token", "X-Admin-Erasure-Token"],
)

_CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com data:; "
    "img-src 'self' data: blob: https://*.tile.openstreetmap.org; "
    "connect-src 'self' ws: wss:; "
    "frame-ancestors 'none'; "
    "object-src 'none'; "
    "base-uri 'self'"
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    if is_production():
        response.headers.setdefault("Content-Security-Policy", _CSP_POLICY)
        if is_request_https(request):
            response.headers.setdefault(
                "Strict-Transport-Security",
                "max-age=31536000; includeSubDomains",
            )
    else:
        response.headers.setdefault("Content-Security-Policy-Report-Only", _CSP_POLICY)
    return response

app.include_router(auth.router, prefix="/api/auth", tags=["auth"])
app.include_router(telemetry.router, prefix="/api/telemetry", tags=["telemetry"])
app.include_router(consent.router, prefix="/api/consent", tags=["consent"])
app.include_router(alerts.router, prefix="/api/alerts", tags=["alerts"])
app.include_router(risk_history.router, prefix="/api/risk-history", tags=["risk-history"])
app.include_router(companion.router, prefix="/api/companion", tags=["companion"])
app.include_router(family.router, prefix="/api/family", tags=["family"])
app.include_router(groups.router, prefix="/api/groups", tags=["groups"])
app.include_router(safe_zones.router, prefix="/api/safe-zones", tags=["safe-zones"])
app.include_router(model_comparison.router, prefix="/api/models", tags=["models"])
app.include_router(wearable.router, prefix="/api/wearable", tags=["wearable"])
app.include_router(care.router, prefix="/api/care", tags=["care"])
app.include_router(care_phase2.router, prefix="/api/care", tags=["care"])
app.include_router(care_phase3.router, prefix="/api/care", tags=["care"])
app.include_router(care_phase4.router, prefix="/api/care", tags=["care"])
app.include_router(risk_stream.router, prefix="/ws", tags=["websocket"])


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.get("/ready")
async def readiness_check():
    """
    Readiness and operational health check reporting database connectivity,
    TelemetrySilenceMonitor status, and ML shadow inference status without exposing PHI or secrets.
    """
    db_ok = await check_db_health()
    monitor_status = telemetry_silence_monitor.status_snapshot()
    ml_enabled = is_ml_inference_enabled()
    ml_warm = is_inference_engine_warmed_up() if ml_enabled else False
    is_ready = bool(db_ok and monitor_status["running"] and monitor_status["healthy"])
    payload = {
        "status": "ready" if is_ready else "degraded",
        "deployment_mode": "single_process_sqlite",
        "checks": {
            "database": "ok" if db_ok else "error",
            "telemetry_monitor": monitor_status,
            "external_alert_webhook": external_notifier.status_snapshot(),
            "ml_shadow_inference": {
                "enabled": ml_enabled,
                "warmed_up": ml_warm,
            },
        },
    }
    return JSONResponse(status_code=200 if is_ready else 503, content=payload)
