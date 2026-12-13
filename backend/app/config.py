"""Application configuration settings for Mobility Guardian backend."""
from __future__ import annotations

import base64
import logging
import os
from pathlib import Path
import secrets
from typing import Optional
from urllib.parse import urlparse

try:
    from dotenv import load_dotenv

    _REPO_ROOT = Path(__file__).resolve().parent.parent.parent
    for _env_file in (_REPO_ROOT / ".env", _REPO_ROOT / "backend" / ".env"):
        if _env_file.is_file():
            load_dotenv(_env_file, override=False)
except ImportError:
    pass

logger = logging.getLogger(__name__)

# Centralized configuration flag for ML inference engine integration (disabled by default)
ENABLE_ML_INFERENCE_ENGINE: bool = (
    os.getenv("ENABLE_ML_INFERENCE_ENGINE", "false").lower() in ("true", "1", "yes")
)

_EPHEMERAL_TEST_JWT_SECRET: str = secrets.token_urlsafe(48)
_MIN_JWT_SECRET_BYTES: int = 32


def get_app_env() -> str:
    """Return deployment environment name; defaults and fails closed to 'production'."""
    app_env = (os.getenv("APP_ENV") or "").strip().lower()
    mob_env = (os.getenv("MOBILITY_ENV") or "").strip().lower()
    if app_env and mob_env and app_env != mob_env:
        # Conflicting environment configuration fails closed as production.
        return "production"
    val = app_env or mob_env or "production"
    return val if val in ("production", "development", "test") else "production"


def is_production() -> bool:
    """Return True unless explicitly running in 'development' or 'test'."""
    return get_app_env() not in ("development", "test")


def is_auth_required() -> bool:
    """Authentication is unconditionally required in production and default-on elsewhere."""
    if is_production():
        return True
    allow_legacy = os.getenv("ALLOW_UNAUTHENTICATED_DEV", "false").lower() in ("1", "true", "yes")
    return not allow_legacy


def is_dev_simulation_enabled() -> bool:
    """Simulation endpoints/controls are unconditionally disabled in production."""
    if is_production():
        return False
    return os.getenv("ENABLE_DEV_SIMULATION", "false").lower() in ("1", "true", "yes")


def is_public_registration_enabled() -> bool:
    """
    Public patient self-registration policy:
    - Disabled by default in production (`ALLOW_PUBLIC_REGISTRATION` must explicitly be true/1/yes);
      operator CLI provisioning (`backend/scripts/provision_user.py`) is preferred in production.
    - Enabled by default in development/test for local onboarding & testing unless set false/0/no.
    """
    raw = os.getenv("ALLOW_PUBLIC_REGISTRATION")
    if raw is None or not raw.strip():
        return not is_production()
    norm = raw.strip().lower()
    if norm in ("1", "true", "yes"):
        return True
    if norm in ("0", "false", "no"):
        return False
    if is_production():
        raise RuntimeError(
            "ALLOW_PUBLIC_REGISTRATION must be a boolean ('true' or 'false') when set in production."
        )
    return False


def is_rate_limiting_enabled() -> bool:
    """Rate limiting is unconditionally enabled in production and default-on elsewhere."""
    if is_production():
        return True
    raw = (os.getenv("RATE_LIMIT_ENABLED") or "true").strip().lower()
    return raw not in ("0", "false", "no")


def _parse_positive_int_env(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        parsed = int(raw.strip())
    except ValueError as exc:
        if is_production():
            raise RuntimeError(f"{name} must be a positive integer in production.") from exc
        logger.warning("Invalid integer for %s; falling back to default %d.", name, default)
        return default
    if parsed <= 0:
        if is_production():
            raise RuntimeError(f"{name} must be > 0 in production.")
        logger.warning("Non-positive value for %s; falling back to default %d.", name, default)
        return default
    return parsed


def get_rate_limit_settings() -> dict[str, int]:
    """
    Return sliding-window limits grounded in expected traffic:
    - Login: max 5 failed attempts per (IP, account) & 30 requests per IP per 60s window.
    - Registration: max 5 requests per IP per 60s window (when enabled).
    - Telemetry: max 180 requests per (IP, patient) (~3 req/s sustained, accommodating 1Hz active GPS + buffered catch-up bursts)
      and 600 requests per IP per 60s window.
    """
    return {
        "login_window_sec": _parse_positive_int_env("RATE_LIMIT_LOGIN_WINDOW_SEC", 60),
        "login_max_attempts": _parse_positive_int_env("RATE_LIMIT_LOGIN_MAX_ATTEMPTS", 5),
        "login_ip_max": _parse_positive_int_env("RATE_LIMIT_LOGIN_IP_MAX", 30),
        "register_window_sec": _parse_positive_int_env("RATE_LIMIT_REGISTER_WINDOW_SEC", 60),
        "register_max_attempts": _parse_positive_int_env("RATE_LIMIT_REGISTER_MAX_ATTEMPTS", 5),
        "telemetry_window_sec": _parse_positive_int_env("RATE_LIMIT_TELEMETRY_WINDOW_SEC", 60),
        "telemetry_max_requests": _parse_positive_int_env("RATE_LIMIT_TELEMETRY_MAX_REQUESTS", 180),
        "telemetry_ip_max": _parse_positive_int_env("RATE_LIMIT_TELEMETRY_IP_MAX", 600),
    }


def get_jwt_secret() -> str:
    """Retrieve HMAC JWT signing key; fail closed in production if missing or too weak."""
    configured = (os.getenv("JWT_SECRET") or "").strip()
    if is_production():
        if len(configured.encode("utf-8")) < _MIN_JWT_SECRET_BYTES:
            raise RuntimeError(
                "JWT_SECRET must be set to at least 32 bytes in production."
            )
        return configured
    if len(configured.encode("utf-8")) >= _MIN_JWT_SECRET_BYTES:
        return configured
    return _EPHEMERAL_TEST_JWT_SECRET


def get_audit_hmac_key() -> bytes:
    """
    Retrieve dedicated HMAC key for non-PII `audit_events.patient_ref_hmac`.
    If `AUDIT_HMAC_KEY` is set, fails closed if placeholder or shorter than 32 bytes.
    If unset, logs a warning in production and falls back deterministically to `JWT_SECRET`
    (never generating a new random key on restart, preserving historical audit lookups).
    """
    configured = (os.getenv("AUDIT_HMAC_KEY") or "").strip()
    if configured:
        if (
            configured.upper().startswith("REPLACE_WITH_")
            or len(configured.encode("utf-8")) < _MIN_JWT_SECRET_BYTES
        ):
            raise RuntimeError(
                "AUDIT_HMAC_KEY must be at least 32 bytes (and non-placeholder) when set."
            )
        return configured.encode("utf-8")
    if is_production():
        logger.warning(
            "AUDIT_HMAC_KEY is unset in production; falling back to JWT_SECRET. "
            "Set a dedicated AUDIT_HMAC_KEY so JWT rotation does not affect audit lookups."
        )
    return get_jwt_secret().encode("utf-8")


def get_cors_allowed_origins() -> list[str]:
    """Return explicit CORS origins (empty in production unless configured; never '*')."""
    raw = (os.getenv("CORS_ALLOWED_ORIGINS") or "").strip()
    if not raw:
        if is_production():
            return []
        return ["http://localhost:5173", "http://127.0.0.1:5173"]
    origins = [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]
    if "*" in origins:
        raise RuntimeError("Wildcard '*' CORS origin is forbidden when credentials are enabled.")
    return origins


def get_ws_allowed_origins() -> list[str]:
    """Return explicit allowed WebSocket Origin values."""
    raw = (os.getenv("WS_ALLOWED_ORIGINS") or "").strip()
    if raw:
        origins = [item.strip().rstrip("/") for item in raw.split(",") if item.strip()]
        if "*" in origins:
            raise RuntimeError("Wildcard '*' WebSocket origin is forbidden.")
        return origins
    return get_cors_allowed_origins()


def is_https_enforced() -> bool:
    """HTTPS/WSS transport is unconditionally required in production."""
    if is_production():
        return True
    return os.getenv("ENFORCE_HTTPS", "false").lower() in ("1", "true", "yes")


def get_trusted_proxy_ips() -> set[str]:
    """Return explicit peer IPs permitted to assert X-Forwarded-Proto (default loopback only, never '*')."""
    raw = (os.getenv("TRUSTED_PROXY_IPS") or "").strip()
    if not raw:
        return {"127.0.0.1", "::1"}
    ips = {item.strip() for item in raw.split(",") if item.strip()}
    if "*" in ips:
        raise RuntimeError("Wildcard '*' in TRUSTED_PROXY_IPS is forbidden.")
    return ips


def is_cookie_secure() -> bool:
    """Refresh cookies must always carry Secure=True in production."""
    if is_production():
        return True
    return is_https_enforced()


def is_ml_inference_enabled() -> bool:
    """Return whether the shadow ML inference engine is enabled.

    Reads the ENABLE_ML_INFERENCE_ENGINE environment variable dynamically,
    falling back to module-level ENABLE_ML_INFERENCE_ENGINE.
    """
    env_val = os.getenv("ENABLE_ML_INFERENCE_ENGINE")
    if env_val is not None:
        return env_val.lower() in ("true", "1", "yes")
    return ENABLE_ML_INFERENCE_ENGINE


# Centralized configuration flag for behavioral risk escalation bridge (disabled by default)
ENABLE_BEHAVIORAL_RISK_ESCALATION: bool = (
    os.getenv("ENABLE_BEHAVIORAL_RISK_ESCALATION", "false").lower() in ("true", "1", "yes")
)


def is_behavioral_risk_escalation_enabled() -> bool:
    """Return whether behavioral risk escalation to operational decisions is enabled.

    Reads the ENABLE_BEHAVIORAL_RISK_ESCALATION environment variable dynamically,
    falling back to module-level ENABLE_BEHAVIORAL_RISK_ESCALATION.
    Escalation requires ML inference to be enabled as well.
    """
    env_val = os.getenv("ENABLE_BEHAVIORAL_RISK_ESCALATION")
    if env_val is not None:
        return env_val.lower() in ("true", "1", "yes")
    return ENABLE_BEHAVIORAL_RISK_ESCALATION


def _parse_optional_positive_int_env(name: str) -> Optional[int]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return None
    try:
        parsed = int(raw.strip())
    except ValueError as exc:
        raise RuntimeError(f"{name} must be a positive integer when set.") from exc
    if parsed <= 0:
        raise RuntimeError(f"{name} must be > 0 when set.")
    return parsed


def _parse_strict_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    norm = raw.strip().lower()
    if norm in ("1", "true", "yes"):
        return True
    if norm in ("0", "false", "no"):
        return False
    raise RuntimeError(f"{name} must be a boolean ('true' or 'false') when set.")


def get_alert_auto_escalation_after_sec() -> Optional[int]:
    """
    Return optional seconds before an unacknowledged Tier-3 PENDING alert auto-escalates
    to active secondary caregivers.

    Remains `None` (disabled) by default so no arbitrary clinical timeout is assumed.
    Invalid non-positive or malformed values fail closed across all environments.
    """
    return _parse_optional_positive_int_env("ALERT_AUTO_ESCALATION_AFTER_SEC")


def is_retention_purge_enabled() -> bool:
    """Automated destructive purging is disabled by default (fail-closed) until approved."""
    return _parse_strict_bool_env("RETENTION_PURGE_ENABLED", False)


def get_retention_policy() -> dict[str, object]:
    """
    Return centralized retention configuration.

    Policy guarantees:
    - Destructive purging is disabled unless `RETENTION_PURGE_ENABLED=true`.
    - Clinical/telemetry retention days (`RETENTION_TELEMETRY_DAYS`, `RETENTION_ALERTS_DAYS`)
      are NEVER invented; they remain `None` (disabled) until explicitly configured.
    - Invalid non-positive or malformed retention settings fail closed across all environments.
    - Expired auth artifacts (`ws_tickets`, `refresh_sessions`) already have code-defined
      `expires_at` timestamps and purge only when `RETENTION_PURGE_ENABLED=true`.
    """
    purge_enabled = is_retention_purge_enabled()
    purge_auth = _parse_strict_bool_env("RETENTION_PURGE_EXPIRED_AUTH", True)
    return {
        "purge_enabled": purge_enabled,
        "purge_expired_auth_artifacts": bool(purge_enabled and purge_auth),
        "telemetry_days": _parse_optional_positive_int_env("RETENTION_TELEMETRY_DAYS"),
        "alerts_days": _parse_optional_positive_int_env("RETENTION_ALERTS_DAYS"),
    }


def get_erasure_admin_token() -> Optional[str]:
    """
    Return optional server-side administrative erasure token (`ERASURE_ADMIN_TOKEN`).

    When configured in production or dev, must be at least 32 UTF-8 bytes so an
    administrator cannot enable a weak shared erasure credential.
    """
    raw = (os.getenv("ERASURE_ADMIN_TOKEN") or "").strip()
    if not raw:
        return None
    if len(raw.encode("utf-8")) < _MIN_JWT_SECRET_BYTES:
        raise RuntimeError("ERASURE_ADMIN_TOKEN must be at least 32 bytes when configured.")
    return raw


def parse_aes256_key(raw_key: str, *, label: str = "BACKUP_ENCRYPTION_KEY") -> bytes:
    """Decode a 32-byte (256-bit) encryption key supplied as 64-char hex or base64/urlsafe-base64."""
    cleaned = (raw_key or "").strip()
    if not cleaned:
        raise RuntimeError(f"{label} must not be empty.")
    if len(cleaned) == 64:
        try:
            raw_bytes = bytes.fromhex(cleaned)
            if len(raw_bytes) == 32:
                return raw_bytes
        except ValueError:
            pass
    padded = cleaned + ("=" * ((4 - len(cleaned) % 4) % 4))
    for decoder in (base64.urlsafe_b64decode, base64.b64decode):
        try:
            decoded = decoder(padded.encode("ascii"), validate=True)
            if len(decoded) == 32:
                return decoded
        except Exception:
            continue
    raise RuntimeError(f"{label} must decode to exactly 32 bytes (64 hex chars or base64-encoded 256-bit key).")


def get_backup_encryption_settings() -> dict[str, object]:
    """
    Return active and rotation backup encryption keys without logging secrets.

    - `BACKUP_ENCRYPTION_KEY`: 32-byte hex/base64 key required in production.
    - `BACKUP_ENCRYPTION_KEY_ID`: non-secret key version identifier (default 'k1').
    - `BACKUP_ENCRYPTION_PREVIOUS_KEYS`: comma-separated `[id:]key` entries for restoring older backups.
    """
    raw_active = (os.getenv("BACKUP_ENCRYPTION_KEY") or "").strip()
    key_id = (os.getenv("BACKUP_ENCRYPTION_KEY_ID") or "k1").strip() or "k1"
    active_key = parse_aes256_key(raw_active, label="BACKUP_ENCRYPTION_KEY") if raw_active else None

    prev_keys: dict[str, bytes] = {}
    raw_prev = (os.getenv("BACKUP_ENCRYPTION_PREVIOUS_KEYS") or "").strip()
    if raw_prev:
        for idx, item in enumerate(p.strip() for p in raw_prev.split(",") if p.strip()):
            if ":" in item:
                kid, kval = item.split(":", 1)
                prev_id = kid.strip() or f"prev_{idx}"
                prev_raw = kval.strip()
            else:
                prev_id = f"prev_{idx}"
                prev_raw = item
            prev_keys[prev_id] = parse_aes256_key(prev_raw, label=f"BACKUP_ENCRYPTION_PREVIOUS_KEYS[{prev_id}]")

    return {
        "configured": active_key is not None,
        "key_id": key_id,
        "active_key": active_key,
        "previous_keys": prev_keys,
    }


def get_external_alert_webhook_settings() -> dict[str, object]:
    """
    Return optional external monitoring/alerting webhook settings.

    No provider or destination is assumed or invented if unset.
    In production, a configured webhook URL must use `https://`.
    """
    raw_url = (os.getenv("EXTERNAL_ALERT_WEBHOOK_URL") or "").strip()
    token = (os.getenv("EXTERNAL_ALERT_WEBHOOK_TOKEN") or "").strip() or None
    timeout_raw = (os.getenv("EXTERNAL_ALERT_WEBHOOK_TIMEOUT_SEC") or "").strip()
    timeout_sec = 3.0
    if timeout_raw:
        try:
            parsed_timeout = float(timeout_raw)
            if parsed_timeout <= 0 or parsed_timeout > 30.0:
                raise ValueError("out of range")
            timeout_sec = parsed_timeout
        except ValueError as exc:
            if is_production():
                raise RuntimeError(
                    "EXTERNAL_ALERT_WEBHOOK_TIMEOUT_SEC must be > 0 and <= 30 in production."
                ) from exc
            logger.warning("Invalid EXTERNAL_ALERT_WEBHOOK_TIMEOUT_SEC; using 3.0s default.")

    if not raw_url:
        return {
            "configured": False,
            "url": None,
            "bearer_token": None,
            "timeout_sec": timeout_sec,
        }

    parsed = urlparse(raw_url)
    allowed_schemes = ("https",) if is_production() else ("https", "http")
    if parsed.scheme.lower() not in allowed_schemes or not parsed.netloc:
        raise RuntimeError(
            "EXTERNAL_ALERT_WEBHOOK_URL must be a valid https:// URL in production (http/https in dev/test)."
        )

    return {
        "configured": True,
        "url": raw_url,
        "bearer_token": token,
        "timeout_sec": timeout_sec,
    }


def validate_startup_config() -> dict[str, object]:
    """Validate startup configuration fail-closed and return a sanitized diagnostics summary."""
    app_env_raw = (os.getenv("APP_ENV") or "").strip().lower()
    mob_env_raw = (os.getenv("MOBILITY_ENV") or "").strip().lower()
    resolved_env = get_app_env()
    if app_env_raw and mob_env_raw and app_env_raw != mob_env_raw:
        logger.warning(
            "Conflicting APP_ENV and MOBILITY_ENV values detected; failing closed to '%s'.",
            resolved_env,
        )

    auth_req = is_auth_required()
    if auth_req:
        get_jwt_secret()

    cors_origins = get_cors_allowed_origins()
    ws_origins = get_ws_allowed_origins()
    if resolved_env == "production" and not cors_origins and not ws_origins:
        logger.warning(
            "CORS_ALLOWED_ORIGINS and WS_ALLOWED_ORIGINS are unset in production; "
            "cross-origin requests and browser WebSockets carrying an Origin header will be rejected."
        )

    ml_enabled = is_ml_inference_enabled()
    beh_enabled = is_behavioral_risk_escalation_enabled()
    if beh_enabled and not ml_enabled:
        logger.warning(
            "ENABLE_BEHAVIORAL_RISK_ESCALATION is true while ENABLE_ML_INFERENCE_ENGINE is false; "
            "behavioral escalation has no live ML signal unless ML inference is enabled."
        )

    pub_reg = is_public_registration_enabled()
    rate_limit_on = is_rate_limiting_enabled()
    rate_limits = get_rate_limit_settings()
    retention_policy = get_retention_policy()
    auto_escalation_after_sec = get_alert_auto_escalation_after_sec()
    webhook_cfg = get_external_alert_webhook_settings()
    trusted_proxies = get_trusted_proxy_ips()
    db_url = (os.getenv("DATABASE_URL") or "").strip()
    if db_url and not db_url.lower().startswith("sqlite"):
        raise RuntimeError(
            "Unsupported DATABASE_URL scheme: Mobility Guardian requires SQLite (sqlite+aiosqlite:///...)."
        )
    backup_cfg = get_backup_encryption_settings()
    if resolved_env == "production" and not backup_cfg["configured"]:
        raise RuntimeError(
            "BACKUP_ENCRYPTION_KEY must be set to a valid 256-bit key in production."
        )
    audit_hmac_key = get_audit_hmac_key()

    summary = {
        "env": resolved_env,
        "auth_required": auth_req,
        "https_enforced": is_https_enforced(),
        "cookie_secure": is_cookie_secure(),
        "dev_simulation_enabled": is_dev_simulation_enabled(),
        "public_registration_enabled": pub_reg,
        "rate_limiting_enabled": rate_limit_on,
        "rate_limits": rate_limits,
        "ml_inference_enabled": ml_enabled,
        "behavioral_escalation_enabled": beh_enabled,
        "cors_origin_count": len(cors_origins),
        "ws_origin_count": len(ws_origins),
        "trusted_proxy_count": len(trusted_proxies),
        "retention_purge_enabled": bool(retention_policy["purge_enabled"]),
        "alert_auto_escalation_after_sec": auto_escalation_after_sec,
        "external_alert_webhook_configured": bool(webhook_cfg["configured"]),
        "audit_hmac_key_configured": bool((os.getenv("AUDIT_HMAC_KEY") or "").strip()),
    }
    logger.info("Startup configuration validated (non-secret summary): %s", summary)
    return summary
