"""
WebSocket streams pushing live updates to the React dashboard:
- /risk/{user_id}: live RiskScoreOutput stream
- /alerts/{user_id}: live AlertRecord stream
"""
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from sqlalchemy import select

from app.config import get_ws_allowed_origins, is_auth_required, is_https_enforced
from app.db import async_session, ConsentRecordRow
from app.models import validate_safe_identifier

router = APIRouter()

# Per-user connection registries + actor metadata for revocation teardown.
_risk_connections: dict[str, list[WebSocket]] = {}
_alert_connections: dict[str, list[WebSocket]] = {}
_ws_socket_actors: dict[WebSocket, tuple[str, str]] = {}


async def _has_active_consent(user_id: str) -> bool:
    """Verify user_id has active persisted consent before authorizing WebSocket streams."""
    async with async_session() as session:
        row = (
            await session.execute(
                select(ConsentRecordRow).where(ConsentRecordRow.user_id == user_id)
            )
        ).scalar_one_or_none()
    if row is None or not row.guardian_granted:
        return False
    if row.end_user_consent_applicable:
        return bool(row.end_user_granted)
    return True


async def _authorize_ws_user(
    websocket: WebSocket,
    user_id: str,
    *,
    expected_stream: str | None = None,
) -> tuple[str, str] | None:
    """Validate Origin, WSS scheme (in prod), identifier, single-use ticket, and patient consent."""
    try:
        safe_uid = validate_safe_identifier(user_id, "user_id")
    except ValueError:
        await websocket.close(code=1008, reason="Invalid user_id")
        return None

    # Validate Origin header against explicit allowlist when provided (prevents CSWSH)
    origin = (websocket.headers.get("origin") or "").strip().rstrip("/")
    if origin:
        try:
            allowed_ws = get_ws_allowed_origins()
        except RuntimeError:
            allowed_ws = []
        if origin not in allowed_ws:
            await websocket.close(code=1008, reason="Origin not allowed")
            return None

    # Validate HTTPS/WSS in production
    if is_https_enforced():
        forwarded = (websocket.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
        scheme = forwarded or (websocket.url.scheme or "").lower()
        if scheme not in ("https", "wss"):
            await websocket.close(code=1008, reason="WSS required in production")
            return None

    actor_id = "__legacy_dev__"
    if is_auth_required():
        ticket = (websocket.query_params.get("ticket") or "").strip()
        if not ticket:
            await websocket.close(code=1008, reason="Authentication ticket required")
            return None
        from app.services.auth_service import consume_ws_ticket

        actor = await consume_ws_ticket(ticket, safe_uid, stream=expected_stream)
        if actor is None:
            await websocket.close(code=1008, reason="Invalid or expired WebSocket ticket")
            return None
        actor_id = actor.user_id

    if not await _has_active_consent(safe_uid):
        await websocket.close(code=1008, reason="Consent not granted")
        return None
    return safe_uid, actor_id


async def close_user_connections(
    user_id: str,
    code: int = 1008,
    reason: str = "Consent revoked",
) -> None:
    """Immediately close and unregister active WebSocket streams for `user_id`."""
    for registry in (_risk_connections, _alert_connections):
        conns = registry.pop(user_id, None) or []
        for ws in list(conns):
            _ws_socket_actors.pop(ws, None)
            try:
                await ws.close(code=code, reason=reason)
            except Exception:
                pass


async def close_all_connections(
    code: int = 1001,
    reason: str = "Server shutting down",
) -> None:
    """Close and unregister all active risk & alert WebSockets cleanly on shutdown."""
    for registry in (_risk_connections, _alert_connections):
        for _uid, conns in list(registry.items()):
            for ws in list(conns):
                _ws_socket_actors.pop(ws, None)
                try:
                    await ws.close(code=code, reason=reason)
                except Exception:
                    pass
        registry.clear()


async def close_actor_connections(
    actor_id: str,
    code: int = 1008,
    reason: str = "Session terminated",
) -> None:
    """Immediately close all WebSockets opened by `actor_id` (logout/token revocation)."""
    for registry in (_risk_connections, _alert_connections):
        for pat_id, conns in list(registry.items()):
            for ws in list(conns):
                meta = _ws_socket_actors.get(ws)
                if meta and meta[0] == actor_id:
                    conns.remove(ws)
                    _ws_socket_actors.pop(ws, None)
                    try:
                        await ws.close(code=code, reason=reason)
                    except Exception:
                        pass
            if not conns:
                registry.pop(pat_id, None)


async def close_actor_patient_connections(
    actor_id: str,
    patient_id: str,
    code: int = 1008,
    reason: str = "Caregiver access revoked",
) -> None:
    """Immediately close sockets opened by `actor_id` specifically for `patient_id`."""
    for registry in (_risk_connections, _alert_connections):
        conns = registry.get(patient_id)
        if not conns:
            continue
        for ws in list(conns):
            meta = _ws_socket_actors.get(ws)
            if meta and meta == (actor_id, patient_id):
                conns.remove(ws)
                _ws_socket_actors.pop(ws, None)
                try:
                    await ws.close(code=code, reason=reason)
                except Exception:
                    pass
        if not conns:
            registry.pop(patient_id, None)


@router.websocket("/risk/{user_id}")
async def risk_stream(websocket: WebSocket, user_id: str):
    auth_res = await _authorize_ws_user(websocket, user_id, expected_stream="risk")
    if auth_res is None:
        return
    safe_uid, actor_id = auth_res
    await websocket.accept()
    _ws_socket_actors[websocket] = (actor_id, safe_uid)
    _risk_connections.setdefault(safe_uid, []).append(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        _ws_socket_actors.pop(websocket, None)
        conns = _risk_connections.get(safe_uid)
        if conns and websocket in conns:
            conns.remove(websocket)


@router.websocket("/alerts/{user_id}")
async def alert_stream(websocket: WebSocket, user_id: str):
    auth_res = await _authorize_ws_user(websocket, user_id, expected_stream="alerts")
    if auth_res is None:
        return
    safe_uid, actor_id = auth_res
    await websocket.accept()
    _ws_socket_actors[websocket] = (actor_id, safe_uid)
    _alert_connections.setdefault(safe_uid, []).append(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        _ws_socket_actors.pop(websocket, None)
        conns = _alert_connections.get(safe_uid)
        if conns and websocket in conns:
            conns.remove(websocket)


async def _fanout(registry: dict[str, list[WebSocket]], user_id: str, payload: dict) -> None:
    """Broadcast JSON payload strictly to sockets matching `user_id`, pruning dead sockets safely."""
    if not isinstance(payload, dict):
        return
    payload_uid = payload.get("user_id")
    if payload_uid is not None and payload_uid != user_id:
        return
    conns = registry.get(user_id)
    if not conns:
        return
    dead: list[WebSocket] = []
    for ws in list(conns):
        try:
            await ws.send_json(payload)
        except Exception:
            dead.append(ws)
    if dead:
        for ws in dead:
            if ws in conns:
                conns.remove(ws)


async def push_risk_update(user_id: str, risk_payload: dict) -> None:
    """
    Fan out a RiskScoreOutput update to connected /ws/risk clients for this user.
    """
    await _fanout(_risk_connections, user_id, risk_payload)


async def push_alert_update(user_id: str, alert_payload: dict) -> None:
    """
    Fan out an AlertRecord update to connected /ws/alerts clients for this user,
    and schedule non-blocking external alert notification if configured.
    """
    await _fanout(_alert_connections, user_id, alert_payload)
    try:
        from app.services.external_monitoring import external_notifier

        external_notifier.notify_safety_alert_nonblocking(alert_payload)
    except Exception:
        pass
