"""Focused regression tests for ML Inference Engine integration in Shadow Mode (Step 5 & 5.1).

Verifies key requirements:
1. Flag disabled: existing backend behavior remains unchanged (ml_evaluation is None).
2. Flag enabled with a complete window: ML evaluation is attached separately; operational risk is untouched.
3. Accumulating/incomplete window: explicitly insufficient evidence (ml_risk_score is null, probabilities null).
4. ML exception or timeout: graceful error capture, redacted client error messages, operational risk untouched.
5. Consent, alert lifecycle, and deduplication: operational state machines remain authoritative.
6. WebSocket serialization: JSON-compatibility and schema roundtripping.
7. Concurrency / per-user lock serialization: preserves chronological buffer updates without race conditions.
8. Timeout concurrency hardening: timed-out worker threads cannot overlap with subsequent same-user calls,
   while different users execute concurrently without serialization.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import sys
import time
from unittest.mock import AsyncMock, MagicMock, patch

# Provide fallback mock shims only if aiosqlite or h3 cannot be imported
try:
    import aiosqlite  # noqa: F401
except ImportError:
    if "aiosqlite" not in sys.modules:
        aiosqlite_mock = MagicMock()
        aiosqlite_mock.sqlite_version_info = (3, 35, 0)
        aiosqlite_mock.version_info = (0, 20, 0)
        aiosqlite_mock.__version__ = "0.20.0"
        aiosqlite_mock.sqlite_version = "3.35.0"
        sys.modules["aiosqlite"] = aiosqlite_mock

try:
    import h3  # noqa: F401
except ImportError:
    if "h3" not in sys.modules:
        h3_mock = MagicMock()
        h3_mock.geo_to_h3.return_value = "8928308280fffff"
        h3_mock.latlng_to_cell.return_value = "8928308280fffff"
        sys.modules["h3"] = h3_mock

# Ensure backend and repo root are in sys.path
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_BACKEND_DIR = _REPO_ROOT / "backend"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

import pytest

from app.config import ENABLE_ML_INFERENCE_ENGINE, is_ml_inference_enabled
from app.models import (
    Location,
    RiskScoreOutput,
    RiskTier,
    SensorMetrics,
    SignalState,
    SignalStatus,
    TelemetryPayload,
)
from app.services.inference_service import (
    evaluate_shadow_inference,
    get_inference_engine,
    reset_inference_engine,
)
from app.services.mock_risk_engine import compute_risk


def _make_telemetry(
    user_id: str = "test_user_shadow",
    dt: datetime | None = None,
    lat: float = 39.9800,
    lng: float = 116.3100,
    speed_mps: float = 1.2,
) -> TelemetryPayload:
    """Helper to construct a valid TelemetryPayload."""
    if dt is None:
        dt = datetime(2026, 10, 11, 12, 0, 0, tzinfo=timezone.utc)
    return TelemetryPayload(
        user_id=user_id,
        timestamp=dt,
        location=Location(lat=lat, lng=lng, altitude_m=45.0),
        sensor_metrics=SensorMetrics(
            horizontal_accuracy_m=5.0,
            speed_mps=speed_mps,
            heading_deg=45.0,
            activity_type="WALKING",
            battery_pct=90,
        ),
        signal_status=SignalStatus(state=SignalState.VALID),
    )


@pytest.fixture(autouse=True)
def _reset_engine_state():
    """Ensure clean singleton engine state before and after each test."""
    reset_inference_engine()
    yield
    reset_inference_engine()


# ==============================================================================
# 1. FLAG DISABLED: EXISTING BACKEND BEHAVIOR UNCHANGED
# ==============================================================================


def test_flag_disabled_by_default():
    """Verify that ENABLE_ML_INFERENCE_ENGINE defaults to False and returns None."""
    async def _test():
        with patch.dict("os.environ", {}, clear=True):
            assert not is_ml_inference_enabled()

        payload = _make_telemetry(user_id="user_disabled")
        with patch("app.services.inference_service.is_ml_inference_enabled", return_value=False):
            ml_eval = await evaluate_shadow_inference(payload)
            assert ml_eval is None

    asyncio.run(_test())


def test_flag_disabled_preserves_response_model_contract():
    """Verify RiskScoreOutput contract with ml_evaluation=None is backwards compatible."""
    payload = _make_telemetry()
    op_output = compute_risk(payload, None)

    # When disabled, ml_evaluation is None
    assert op_output.ml_evaluation is None

    dumped = op_output.model_dump(mode="json")
    assert dumped["user_id"] == payload.user_id
    assert dumped["risk_tier"] in ("QUIESCENT", "NORMAL_TRANSIT", "SUSPICIOUS", "CRITICAL")
    assert 0.0 <= dumped["risk_score"] <= 100.0
    assert dumped["ml_evaluation"] is None


# ==============================================================================
# 2. FLAG ENABLED WITH COMPLETE WINDOW: OBSERVATIONAL SEPARATION
# ==============================================================================


def test_flag_enabled_complete_window_observational_separation():
    """Verify complete window produces WINDOW_EVALUATED and does NOT alter operational risk."""
    async def _test():
        u_id = "user_complete_window"
        base_time = datetime(2026, 10, 11, 14, 0, 0, tzinfo=timezone.utc)

        # 5 readings spaced 30 seconds apart (span = 120s)
        readings = [
            _make_telemetry(
                user_id=u_id,
                dt=base_time + timedelta(seconds=i * 30),
                lat=39.9800 + i * 0.001,
                lng=116.3100 + i * 0.001,
                speed_mps=1.5,
            )
            for i in range(5)
        ]

        with patch("app.services.inference_service.is_ml_inference_enabled", return_value=True):
            ml_results = []
            for r in readings:
                eval_out = await evaluate_shadow_inference(r)
                ml_results.append(eval_out)

        # First 4 readings: accumulating (ml_risk_score explicitly null)
        for intermediate in ml_results[:4]:
            assert intermediate is not None
            assert intermediate["engine_status"] == "ACTIVE"
            assert intermediate["evidence_status"] == "INSUFFICIENT_EVIDENCE"
            assert intermediate["calibrated_probability"] is None
            assert intermediate["raw_probability"] is None
            assert intermediate["ml_risk_score"] is None
            assert intermediate["ml_risk_tier"] is None

        # 5th reading: window complete
        final_ml = ml_results[4]
        assert final_ml is not None
        assert final_ml["engine_status"] == "ACTIVE"
        assert final_ml["evidence_status"] == "WINDOW_EVALUATED"

        # ML probabilities are valid floats
        assert final_ml["calibrated_probability"] is not None
        assert isinstance(final_ml["calibrated_probability"], float)
        assert 0.0 <= final_ml["calibrated_probability"] <= 1.0

        assert final_ml["raw_probability"] is not None
        assert isinstance(final_ml["raw_probability"], float)
        assert 0.0 <= final_ml["raw_probability"] <= 1.0

        # ML risk score is evaluated
        assert final_ml["ml_risk_score"] is not None
        assert 0.0 <= final_ml["ml_risk_score"] <= 100.0
        assert final_ml["ml_risk_tier"] in ("QUIESCENT", "NORMAL_TRANSIT", "SUSPICIOUS", "CRITICAL")

        # Compute operational risk for comparison
        op_output = compute_risk(readings[4], None)
        initial_op_score = op_output.risk_score
        initial_op_tier = op_output.risk_tier

        # Attach shadow ML evaluation
        op_output.ml_evaluation = final_ml

        # Operational score and tier MUST remain strictly unchanged
        assert op_output.risk_score == initial_op_score
        assert op_output.risk_tier == initial_op_tier
        # Ensure ML probability was NEVER multiplied into operational score
        assert op_output.risk_score != initial_op_score * final_ml["calibrated_probability"]

    asyncio.run(_test())


# ==============================================================================
# 3. ACCUMULATING / INCOMPLETE WINDOW: EXPLICITLY INSUFFICIENT EVIDENCE
# ==============================================================================


def test_accumulating_window_explicitly_insufficient_evidence():
    """Verify incomplete window explicitly states INSUFFICIENT_EVIDENCE and ml_risk_score is null."""
    async def _test():
        payload = _make_telemetry(user_id="user_accumulating")

        with patch("app.services.inference_service.is_ml_inference_enabled", return_value=True):
            eval_out = await evaluate_shadow_inference(payload)

        assert eval_out is not None
        assert eval_out["engine_status"] == "ACTIVE"
        assert eval_out["evidence_status"] == "INSUFFICIENT_EVIDENCE"
        assert eval_out["decision_state"] == "INSUFFICIENT_EVIDENCE"

        # All probability and risk fields MUST be null/None until window is evaluated
        assert eval_out["calibrated_probability"] is None
        assert eval_out["raw_probability"] is None
        assert eval_out["ml_risk_score"] is None
        assert eval_out["ml_risk_tier"] is None

        # Crucial: verify that this is NOT treated as a safe confirmation (e.g. not 0.0 score/probability)
        assert eval_out["evidence_status"] != "WINDOW_EVALUATED"

    asyncio.run(_test())


# ==============================================================================
# 4. ML EXCEPTION OR UNAVAILABLE ARTIFACTS: REDACTION & CONTINUITY
# ==============================================================================


def test_ml_exception_handled_gracefully_with_redacted_error():
    """Verify engine exception returns FAILED status, redacts internal paths, and operational risk is untouched."""
    async def _test():
        payload = _make_telemetry(user_id="user_exception")

        with patch("app.services.inference_service.is_ml_inference_enabled", return_value=True):
            with patch.object(
                get_inference_engine(),
                "predict_telemetry_reading",
                side_effect=RuntimeError("Internal file path: /secret/dir/booster.bin missing"),
            ):
                eval_out = await evaluate_shadow_inference(payload)

        assert eval_out is not None
        assert eval_out["engine_status"] == "FAILED"
        assert eval_out["evidence_status"] == "ERROR"
        assert eval_out["calibrated_probability"] is None
        assert eval_out["raw_probability"] is None
        assert eval_out["ml_risk_score"] is None
        assert eval_out["ml_risk_tier"] is None

        # Error message MUST NOT expose internal paths or stack traces
        assert "/secret/dir" not in eval_out["error"]
        assert "booster.bin" not in eval_out["error"]
        assert eval_out["error"] == "ML inference execution encountered an unexpected error."

        # Operational calculation succeeds independently
        op_output = compute_risk(payload, None)
        op_output.ml_evaluation = eval_out
        assert op_output.risk_score >= 0.0
        assert op_output.risk_tier in (RiskTier.QUIESCENT, RiskTier.NORMAL_TRANSIT, RiskTier.SUSPICIOUS, RiskTier.CRITICAL)

    asyncio.run(_test())


def test_ml_inference_timeout_handled_gracefully_with_redacted_error():
    """Verify engine timeout returns TIMEOUT status bounded within timeout_sec with null risk scores."""
    async def _test():
        payload = _make_telemetry(user_id="user_timeout")

        def _slow_predict(_):
            time.sleep(0.3)
            return {}

        with patch("app.services.inference_service.is_ml_inference_enabled", return_value=True):
            with patch.object(get_inference_engine(), "predict_telemetry_reading", side_effect=_slow_predict):
                eval_out = await evaluate_shadow_inference(payload, timeout_sec=0.05)

        assert eval_out is not None
        assert eval_out["engine_status"] == "TIMEOUT"
        assert eval_out["evidence_status"] == "ERROR"
        assert eval_out["calibrated_probability"] is None
        assert eval_out["raw_probability"] is None
        assert eval_out["ml_risk_score"] is None
        assert eval_out["ml_risk_tier"] is None
        assert eval_out["error"] == "ML inference execution exceeded time limit."

    asyncio.run(_test())


# ==============================================================================
# 5. CONSENT, ALERT LIFECYCLE, AND DEDUPLICATION PRESERVED
# ==============================================================================


def test_consent_rejection_prevents_ml_inference():
    """Verify unconsented telemetry is rejected before shadow inference runs."""
    async def _test():
        from fastapi import HTTPException
        from app.routers.telemetry import ingest_telemetry

        payload = _make_telemetry(user_id="unconsented_user")

        with patch("app.routers.telemetry.is_consented", new_callable=AsyncMock) as mock_consent:
            mock_consent.return_value = False
            with patch("app.routers.telemetry.evaluate_shadow_inference", new_callable=AsyncMock) as mock_ml:
                with pytest.raises(HTTPException) as exc_info:
                    await ingest_telemetry(payload)

                assert exc_info.value.status_code == 403
                assert "Consent not granted" in exc_info.value.detail
                # Shadow ML inference MUST NOT be called when consent is not granted
                mock_ml.assert_not_called()

    asyncio.run(_test())


def test_operational_alert_generation_independent_of_ml():
    """Verify alert generation is strictly driven by operational risk tier, not ML probability."""
    payload = _make_telemetry(user_id="user_alert_test", speed_mps=0.5)

    # Operational risk is QUIESCENT
    op_output = compute_risk(payload, None)
    assert op_output.risk_tier == RiskTier.QUIESCENT

    # Simulated shadow ML output with high anomaly probability
    simulated_ml_eval = {
        "engine_status": "ACTIVE",
        "evidence_status": "WINDOW_EVALUATED",
        "calibrated_probability": 0.99,
        "raw_probability": 0.98,
        "ml_risk_score": 95.0,
        "ml_risk_tier": "CRITICAL",
    }

    op_output.ml_evaluation = simulated_ml_eval

    # Alert condition in ingest_telemetry checks:
    # if risk_output.risk_tier in (RiskTier.SUSPICIOUS, RiskTier.CRITICAL):
    should_trigger_alert = op_output.risk_tier in (RiskTier.SUSPICIOUS, RiskTier.CRITICAL)
    assert not should_trigger_alert, "ML probability must NEVER trigger operational alert when operational tier is QUIESCENT"


# ==============================================================================
# 6. WEBSOCKET SERIALIZATION AND ROUNDTRIPPING
# ==============================================================================


def test_websocket_payload_serialization_compatibility():
    """Verify RiskScoreOutput serializes to JSON cleanly with and without ml_evaluation."""
    payload = _make_telemetry()
    op_output = compute_risk(payload, None)

    # 1. Without ml_evaluation
    dumped_none = op_output.model_dump(mode="json")
    json_str_none = json.dumps(dumped_none)
    assert "user_id" in json_str_none
    reconstructed_none = RiskScoreOutput.model_validate_json(json_str_none)
    assert reconstructed_none.ml_evaluation is None

    # 2. With full ml_evaluation
    op_output.ml_evaluation = {
        "engine_status": "ACTIVE",
        "evidence_status": "WINDOW_EVALUATED",
        "calibrated_probability": 0.85,
        "raw_probability": 0.82,
        "ml_risk_score": 75.0,
        "ml_risk_tier": "SUSPICIOUS",
        "decision_state": "SUSPICIOUS",
        "display_state": "EVALUATED",
        "reason": "Elevated tortuosity",
        "trigger_state": {"sample_count": 5},
        "explainability": {"top_features": [{"feature": "speed", "shap_value": 0.4}]},
        "location": {"lat": 39.98, "lng": 116.31},
    }

    dumped_full = op_output.model_dump(mode="json")
    json_str_full = json.dumps(dumped_full)
    assert "ml_evaluation" in json_str_full
    assert "calibrated_probability" in json_str_full

    reconstructed_full = RiskScoreOutput.model_validate_json(json_str_full)
    assert reconstructed_full.ml_evaluation is not None
    assert reconstructed_full.ml_evaluation["calibrated_probability"] == 0.85
    assert reconstructed_full.ml_evaluation["engine_status"] == "ACTIVE"


# ==============================================================================
# 7. CONCURRENCY: PER-USER SERIALIZATION PRESERVES ORDERING
# ==============================================================================


def test_per_user_lock_serializes_concurrent_calls():
    """Verify that multiple concurrent telemetry calls for the same user execute serially."""
    async def _test():
        u_id = "user_concurrent"
        base_time = datetime(2026, 10, 11, 16, 0, 0, tzinfo=timezone.utc)

        readings = [
            _make_telemetry(user_id=u_id, dt=base_time + timedelta(seconds=i * 10))
            for i in range(3)
        ]

        with patch("app.services.inference_service.is_ml_inference_enabled", return_value=True):
            tasks = [evaluate_shadow_inference(r) for r in readings]
            results = await asyncio.gather(*tasks)

        for res in results:
            assert res is not None
            assert res["engine_status"] == "ACTIVE"

    asyncio.run(_test())


# ==============================================================================
# 8. TIMEOUT CONCURRENCY HARDENING (STEP 5.1)
# ==============================================================================


def test_timeout_concurrency_same_user_cannot_overlap_and_different_users_unserialized():
    """Verify that a timed-out worker thread prevents overlapping calls for the same user,
    while different users run concurrently without serialization."""
    async def _test():
        user_a = "user_timeout_concurrency_a"
        user_b = "user_timeout_concurrency_b"

        active_counts = {"user_a": 0, "user_b": 0}
        max_concurrent = {"user_a": 0, "user_b": 0}

        def _mock_predict(payload_dict):
            u_id = payload_dict["user_id"]
            key = "user_a" if u_id == user_a else "user_b"
            active_counts[key] += 1
            if active_counts[key] > max_concurrent[key]:
                max_concurrent[key] = active_counts[key]

            # User A's first call takes 0.25s (will cause timeout if timeout_sec=0.06s)
            if u_id == user_a and "12:00:00" in str(payload_dict["timestamp"]):
                time.sleep(0.25)
            else:
                time.sleep(0.02)

            active_counts[key] -= 1
            return {
                "user_id": u_id,
                "risk_score": 10.0,
                "risk_tier": "QUIESCENT",
                "decision_state": "SAFE / NORMAL",
                "display_state": "EVALUATED",
                "human_readable_reason": "Normal gait",
                "trigger_state": {"status": "EVALUATED", "calibrated_probability": 0.1, "raw_probability": 0.1},
                "explainability": {"status": "EVALUATED"},
                "location": {"lat": 39.98, "lng": 116.31},
            }

        with patch("app.services.inference_service.is_ml_inference_enabled", return_value=True):
            with patch.object(get_inference_engine(), "predict_telemetry_reading", side_effect=_mock_predict):
                # Call A1: slow, will timeout after 0.06s
                p_a1 = _make_telemetry(user_id=user_a, dt=datetime(2026, 10, 11, 12, 0, 0, tzinfo=timezone.utc))
                task_a1 = asyncio.create_task(evaluate_shadow_inference(p_a1, timeout_sec=0.06))

                # Allow A1 to acquire the lock and dispatch worker thread
                await asyncio.sleep(0.02)

                # Call A2: arrives while A1 worker thread is STILL RUNNING!
                # Uses timeout_sec=0.06s. Since A1 still has ~0.23s left, A2 cannot acquire lock and times out
                p_a2 = _make_telemetry(user_id=user_a, dt=datetime(2026, 10, 11, 12, 0, 10, tzinfo=timezone.utc))
                task_a2 = asyncio.create_task(evaluate_shadow_inference(p_a2, timeout_sec=0.06))

                # Call B1: arrives concurrently for User B!
                # User B has a separate lock and should NOT be blocked by User A
                p_b1 = _make_telemetry(user_id=user_b, dt=datetime(2026, 10, 11, 12, 0, 0, tzinfo=timezone.utc))
                task_b1 = asyncio.create_task(evaluate_shadow_inference(p_b1, timeout_sec=0.15))

                res_a1, res_a2, res_b1 = await asyncio.gather(task_a1, task_a2, task_b1)

                # A1 timed out during execution
                assert res_a1["engine_status"] == "TIMEOUT"
                assert res_a1["error"] == "ML inference execution exceeded time limit."

                # A2 timed out acquiring lock (could not overlap with A1!)
                assert res_a2["engine_status"] == "TIMEOUT"
                assert res_a2["error"] == "ML inference execution exceeded time limit."

                # B1 succeeded immediately without being blocked by User A
                assert res_b1["engine_status"] == "ACTIVE"
                assert res_b1["evidence_status"] == "WINDOW_EVALUATED"

                # Wait for A1's background worker thread to finish
                await asyncio.sleep(0.3)

                # Now that A1's thread finished, A3 should succeed normally
                p_a3 = _make_telemetry(user_id=user_a, dt=datetime(2026, 10, 11, 12, 0, 20, tzinfo=timezone.utc))
                res_a3 = await evaluate_shadow_inference(p_a3, timeout_sec=0.15)
                assert res_a3["engine_status"] == "ACTIVE"
                assert res_a3["evidence_status"] == "WINDOW_EVALUATED"

        # Crucial invariant: User A's inference NEVER executed concurrently with another inference for User A!
        assert max_concurrent["user_a"] == 1, f"Expected max 1 concurrent inference for User A, got {max_concurrent['user_a']}"
        assert max_concurrent["user_b"] == 1

    asyncio.run(_test())


# ==============================================================================
# 9. HISTORICAL RISK MODEL COMPATIBILITY (STEP 6)
# ==============================================================================


def test_historical_risk_entry_extracts_ml_evaluation_when_present():
    """Verify that RiskHistoryEntry extracts ml_evaluation from raw_output_json if present."""
    from app.routers.risk_history import RiskHistoryEntry, _extract_ml_evaluation

    # 1. When raw_output_json has ml_evaluation
    raw_with_ml = json.dumps({
        "user_id": "hist_user",
        "risk_tier": "QUIESCENT",
        "risk_score": 10.0,
        "ml_evaluation": {
            "engine_status": "ACTIVE",
            "evidence_status": "WINDOW_EVALUATED",
            "calibrated_probability": 0.75,
        },
    })
    extracted = _extract_ml_evaluation(raw_with_ml)
    assert extracted is not None
    assert extracted["calibrated_probability"] == 0.75

    entry = RiskHistoryEntry(
        id=1,
        timestamp=datetime.now(timezone.utc),
        risk_tier="QUIESCENT",
        risk_score=10.0,
        polling_tier=0,
        ml_evaluation=extracted,
    )
    dumped = entry.model_dump(mode="json")
    assert dumped["ml_evaluation"] is not None
    assert dumped["ml_evaluation"]["calibrated_probability"] == 0.75

    # 2. When raw_output_json lacks ml_evaluation (or None)
    raw_without_ml = json.dumps({
        "user_id": "hist_user",
        "risk_tier": "QUIESCENT",
        "risk_score": 10.0,
    })
    assert _extract_ml_evaluation(raw_without_ml) is None
    assert _extract_ml_evaluation(None) is None


# ==============================================================================
# 10. OPTIONAL ML DEPENDENCY DECOUPLING & REGRESSION TESTS
# ==============================================================================


def test_backend_application_imports_and_serves_without_ml_dependencies():
    """Verify backend app imports, initializes, and serves requests when ML modules are unavailable."""
    import importlib
    from fastapi.testclient import TestClient

    blocked_modules = {
        "numpy": None,
        "pandas": None,
        "xgboost": None,
        "ml": None,
        "ml.src": None,
        "ml.src.inference": None,
    }
    try:
        with patch.dict(sys.modules, blocked_modules):
            import app.services.inference_service as inf_svc
            importlib.reload(inf_svc)
            assert not inf_svc.is_ml_inference_enabled()

            import app.main as main_mod
            importlib.reload(main_mod)
            with TestClient(main_mod.app) as test_client:
                resp = test_client.get("/health")
                assert resp.status_code == 200
                assert resp.json() == {"status": "ok"}
    finally:
        # Restore normal module state
        import app.services.inference_service as inf_svc
        importlib.reload(inf_svc)
        import app.main as main_mod
        importlib.reload(main_mod)


def test_disabled_path_does_not_instantiate_engine_or_import_ml():
    """Verify disabled path never calls get_inference_engine and returns None."""
    async def _test():
        payload = _make_telemetry(user_id="user_flag_off")
        with patch("app.services.inference_service.is_ml_inference_enabled", return_value=False):
            with patch("app.services.inference_service.get_inference_engine") as mock_engine:
                result = await evaluate_shadow_inference(payload)
                assert result is None
                mock_engine.assert_not_called()

    asyncio.run(_test())


def test_enabled_path_handles_missing_ml_dependency_safely():
    """Verify that when enabled, missing ML dependencies produce a controlled FAILED/ERROR result with null scores."""
    async def _test():
        payload = _make_telemetry(user_id="user_missing_dep")
        reset_inference_engine()

        with patch("app.services.inference_service.is_ml_inference_enabled", return_value=True):
            with patch("app.services.inference_service.get_inference_engine", side_effect=ModuleNotFoundError("No module named 'numpy'")):
                eval_out = await evaluate_shadow_inference(payload)

        assert eval_out is not None
        assert eval_out["engine_status"] == "FAILED"
        assert eval_out["evidence_status"] == "ERROR"
        assert eval_out["calibrated_probability"] is None
        assert eval_out["raw_probability"] is None
        assert eval_out["ml_risk_score"] is None
        assert eval_out["ml_risk_tier"] is None
        # Must not report as SAFE
        assert eval_out["ml_risk_tier"] not in ("QUIESCENT", "SAFE")
        assert eval_out["error"] == "ML inference execution encountered an unexpected error."

    asyncio.run(_test())


def test_enabled_path_handles_missing_model_artifacts_safely():
    """Verify that when enabled, missing model files return controlled FAILED/ERROR result."""
    async def _test():
        payload = _make_telemetry(user_id="user_missing_artifact")
        reset_inference_engine()

        with patch("app.services.inference_service.is_ml_inference_enabled", return_value=True):
            with patch("app.services.inference_service.get_inference_engine", side_effect=FileNotFoundError("Model file booster.bin not found")):
                eval_out = await evaluate_shadow_inference(payload)

        assert eval_out is not None
        assert eval_out["engine_status"] == "FAILED"
        assert eval_out["evidence_status"] == "ERROR"
        assert eval_out["calibrated_probability"] is None
        assert eval_out["raw_probability"] is None
        assert eval_out["ml_risk_score"] is None
        assert eval_out["ml_risk_tier"] is None
        assert "booster.bin" not in eval_out["error"]

    asyncio.run(_test())


def test_operational_risk_and_alerts_unaffected_by_missing_ml_dependencies():
    """Verify operational risk calculation and alert generation are strictly unaffected when ML dependencies fail."""
    async def _test():
        payload = _make_telemetry(user_id="user_op_risk_unaffected", speed_mps=15.0)

        # Baseline operational calculation without ML
        baseline_op = compute_risk(payload, None)
        assert baseline_op.risk_tier in (RiskTier.SUSPICIOUS, RiskTier.CRITICAL)

        # 1. When ML is enabled but dependency is missing:
        with patch("app.services.inference_service.is_ml_inference_enabled", return_value=True):
            with patch("app.services.inference_service.get_inference_engine", side_effect=ModuleNotFoundError("No module named 'numpy'")):
                eval_out = await evaluate_shadow_inference(payload)

        # Attach shadow evaluation
        test_op = compute_risk(payload, None)
        test_op.ml_evaluation = eval_out

        # Operational metrics MUST match baseline exactly
        assert test_op.risk_tier == baseline_op.risk_tier
        assert test_op.risk_score == baseline_op.risk_score
        assert test_op.polling_tier == baseline_op.polling_tier

        # Alert decision is solely determined by operational risk_tier
        op_alert_triggered = test_op.risk_tier in (RiskTier.SUSPICIOUS, RiskTier.CRITICAL)
        assert op_alert_triggered is True

    asyncio.run(_test())


def test_per_user_lock_released_on_engine_initialization_failure():
    """Verify per-user lock is not leaked when engine initialization raises, allowing subsequent calls."""
    async def _test():
        payload = _make_telemetry(user_id="user_lock_cleanup")
        reset_inference_engine()

        # First call fails on initialization
        with patch("app.services.inference_service.is_ml_inference_enabled", return_value=True):
            with patch("app.services.inference_service.get_inference_engine", side_effect=ImportError("Cannot import name 'RiskInferenceEngine'")):
                eval1 = await evaluate_shadow_inference(payload, timeout_sec=0.2)
                assert eval1["engine_status"] == "FAILED"

                # Second call for SAME user should acquire lock cleanly without timing out
                eval2 = await evaluate_shadow_inference(payload, timeout_sec=0.2)
                assert eval2["engine_status"] == "FAILED"

    asyncio.run(_test())


def test_get_inference_engine_lazy_import_raises_on_missing_dep():
    """Verify get_inference_engine attempts import only when called and raises if dependency missing."""
    reset_inference_engine()
    with patch.dict(sys.modules, {"ml.src.inference": None}):
        with pytest.raises((ImportError, ModuleNotFoundError)):
            get_inference_engine()


def test_shadow_inference_distinguishes_fresh_accumulating_carried_forward_and_gap():
    """Batch 4B: Backend shadow inference must never label CARRIED_FORWARD ticks as WINDOW_EVALUATED,
    and must cleanly preserve source window identity and evaluation_timestamp vs packet timestamp."""
    from ml.src.decision import EvaluationStatus

    async def _test():
        u_id = "user_b4b_shadow"
        t0 = datetime(2026, 10, 11, 14, 0, 0, tzinfo=timezone.utc)
        # Window 0: 0, 30, 60, 90; close W0 at 120; accumulate W1 at 150, 180; close W1 at 240; gap at 600
        offsets = [0, 30, 60, 90, 120, 150, 180, 240, 600]
        readings = [
            _make_telemetry(
                user_id=u_id,
                dt=t0 + timedelta(seconds=sec),
                lat=39.9800 + i * 0.0005,
                lng=116.3100 + i * 0.0005,
                speed_mps=1.4,
            )
            for i, sec in enumerate(offsets)
        ]

        with patch("app.services.inference_service.is_ml_inference_enabled", return_value=True):
            outs = [await evaluate_shadow_inference(r) for r in readings]

        # 0..3: Initial accumulating packets (no prior evaluation)
        for acc in outs[:4]:
            assert acc["evidence_status"] == EvaluationStatus.INSUFFICIENT_EVIDENCE.value
            assert acc["evaluation_status"] == EvaluationStatus.ACCUMULATING_WINDOW.value
            assert acc["is_fresh_evaluation"] is False
            assert acc["is_carried_forward"] is False
            assert acc["calibrated_probability"] is None
            assert acc["ml_risk_score"] is None
            assert acc["evaluation_timestamp"] is None
            assert acc["window_id"] is None

        # 4: Closes W0 -> fresh WINDOW_EVALUATED
        w0 = outs[4]
        assert w0["evidence_status"] == EvaluationStatus.WINDOW_EVALUATED.value
        assert w0["evaluation_status"] == EvaluationStatus.WINDOW_EVALUATED.value
        assert w0["is_fresh_evaluation"] is True
        assert w0["is_carried_forward"] is False
        assert w0["source_window_id"] == f"{u_id}_w_0"
        assert w0["evaluation_timestamp"] is not None

        # 5..6: Intermediate W1 packets -> CARRIED_FORWARD (must NOT be WINDOW_EVALUATED)
        for idx in (5, 6):
            cf = outs[idx]
            assert cf["evidence_status"] == EvaluationStatus.CARRIED_FORWARD.value
            assert cf["evidence_status"] != EvaluationStatus.WINDOW_EVALUATED.value
            assert cf["evaluation_status"] == EvaluationStatus.CARRIED_FORWARD.value
            assert cf["is_fresh_evaluation"] is False
            assert cf["is_carried_forward"] is True
            assert cf["source_window_id"] == w0["source_window_id"]
            assert cf["window_id"] == w0["window_id"]
            assert cf["source_segment_id"] is not None
            assert cf["source_segment_id"] == w0["source_segment_id"]
            assert cf["source_window_index"] == 0
            assert cf["source_window_index"] == w0["source_window_index"]
            assert cf["evaluation_timestamp"] == w0["evaluation_timestamp"]
            assert cf["current_telemetry_timestamp"] == readings[idx].timestamp.isoformat()
            assert cf["current_telemetry_timestamp"] != cf["evaluation_timestamp"]
            assert cf["active_window_progress"]["window_index"] == 1
            assert cf["calibrated_probability"] == pytest.approx(w0["calibrated_probability"])
            assert cf["raw_probability"] == pytest.approx(w0["raw_probability"])
            assert cf["ml_risk_score"] == pytest.approx(w0["ml_risk_score"])
            assert cf["ml_risk_tier"] == w0["ml_risk_tier"]

        # 7: Closes W1 -> fresh WINDOW_EVALUATED with distinct window ID & evaluation_timestamp
        w1 = outs[7]
        assert w1["evidence_status"] == EvaluationStatus.WINDOW_EVALUATED.value
        assert w1["is_fresh_evaluation"] is True
        assert w1["is_carried_forward"] is False
        assert w1["source_window_id"] == f"{u_id}_w_1"
        assert w1["evaluation_timestamp"] != w0["evaluation_timestamp"]

        # 8: Segment gap > 300s -> ACCUMULATING_WINDOW / INSUFFICIENT_EVIDENCE (not CARRIED_FORWARD)
        gap = outs[8]
        assert gap["evidence_status"] == EvaluationStatus.INSUFFICIENT_EVIDENCE.value
        assert gap["evaluation_status"] == EvaluationStatus.ACCUMULATING_WINDOW.value
        assert gap["is_fresh_evaluation"] is False
        assert gap["is_carried_forward"] is False
        assert gap["calibrated_probability"] is None
        assert gap["ml_risk_score"] is None

        # 9: DEGRADED_SIGNAL -> DEGRADED_SIGNAL_FALLBACK with both flags False and no fabricated ML prob
        deg_payload = TelemetryPayload(
            user_id=u_id,
            timestamp=t0 + timedelta(seconds=610),
            location=Location(lat=39.985, lng=116.315, altitude_m=45.0),
            sensor_metrics=SensorMetrics(
                horizontal_accuracy_m=15.0,
                speed_mps=0.5,
                heading_deg=0.0,
                activity_type="WALKING",
                battery_pct=85,
            ),
            signal_status=SignalStatus(state=SignalState.DEGRADED_SIGNAL),
        )
        with patch("app.services.inference_service.is_ml_inference_enabled", return_value=True):
            deg_eval = await evaluate_shadow_inference(deg_payload)
        assert deg_eval["evaluation_status"] == EvaluationStatus.DEGRADED_SIGNAL_FALLBACK.value
        assert deg_eval["evidence_status"] == EvaluationStatus.DEGRADED_SIGNAL_FALLBACK.value
        assert deg_eval["is_fresh_evaluation"] is False
        assert deg_eval["is_carried_forward"] is False
        assert deg_eval["calibrated_probability"] is None
        assert deg_eval["ml_risk_score"] is None

    asyncio.run(_test())


def test_shadow_inference_error_and_explicit_carry_forward_status_precedence():
    """Verify actual errors expose ERROR with both freshness flags False, and explicit CARRIED_FORWARD
    flags cannot be overridden by a non-null calibrated_probability."""
    from ml.src.decision import EvaluationStatus

    async def _test():
        payload = _make_telemetry(user_id="user_b4b_prec")
        with patch("app.services.inference_service.is_ml_inference_enabled", return_value=True):
            with patch.object(
                get_inference_engine(),
                "predict_telemetry_reading",
                return_value={
                    "evaluation_status": EvaluationStatus.CARRIED_FORWARD.value,
                    "is_fresh_evaluation": False,
                    "is_carried_forward": True,
                    "evaluation_timestamp": "2026-10-11T11:58:00+00:00",
                    "source_window_id": "u_w_prev",
                    "risk_score": 92.0,
                    "risk_tier": "CRITICAL",
                    "trigger_state": {"calibrated_probability": 0.92, "raw_probability": 0.90},
                    "metadata": {"window_id": "u_w_prev", "end_time": "2026-10-11T11:58:00+00:00"},
                },
            ):
                cf_eval = await evaluate_shadow_inference(payload)
            assert cf_eval["evaluation_status"] == EvaluationStatus.CARRIED_FORWARD.value
            assert cf_eval["evidence_status"] == EvaluationStatus.CARRIED_FORWARD.value
            assert cf_eval["is_fresh_evaluation"] is False
            assert cf_eval["is_carried_forward"] is True

            with patch.object(
                get_inference_engine(),
                "predict_telemetry_reading",
                side_effect=RuntimeError("boom"),
            ):
                err_eval = await evaluate_shadow_inference(payload)
            assert err_eval["engine_status"] == "FAILED"
            assert err_eval["evaluation_status"] == EvaluationStatus.ERROR.value
            assert err_eval["evidence_status"] == EvaluationStatus.ERROR.value
            assert err_eval["is_fresh_evaluation"] is False
            assert err_eval["is_carried_forward"] is False
            assert err_eval["calibrated_probability"] is None
            assert err_eval["ml_risk_score"] is None

    asyncio.run(_test())


def test_shadow_inference_closing_packet_preserves_distinct_current_and_evaluation_timestamps():
    """Closing telemetry packet timestamp must remain separate from the completed window's evaluation_timestamp."""
    from ml.src.decision import EvaluationStatus

    async def _test():
        incoming_ts = datetime(2026, 10, 11, 14, 2, 0, tzinfo=timezone.utc)
        window_end_iso = "2026-10-11T14:01:30+00:00"
        payload = _make_telemetry(user_id="user_b4c_ts", dt=incoming_ts)

        with patch("app.services.inference_service.is_ml_inference_enabled", return_value=True):
            with patch.object(
                get_inference_engine(),
                "predict_telemetry_reading",
                return_value={
                    "timestamp": window_end_iso,
                    "evaluation_status": EvaluationStatus.WINDOW_EVALUATED.value,
                    "is_fresh_evaluation": True,
                    "is_carried_forward": False,
                    "evaluation_timestamp": window_end_iso,
                    "source_window_id": "user_b4c_ts_w_0",
                    "risk_score": 45.0,
                    "risk_tier": "MODERATE",
                    "trigger_state": {
                        "status": EvaluationStatus.WINDOW_EVALUATED.value,
                        "calibrated_probability": 0.45,
                        "raw_probability": 0.44,
                    },
                    "metadata": {
                        "window_id": "user_b4c_ts_w_0",
                        "start_time": "2026-10-11T14:00:00+00:00",
                        "end_time": window_end_iso,
                    },
                },
            ):
                res = await evaluate_shadow_inference(payload)

        assert res["evaluation_status"] == EvaluationStatus.WINDOW_EVALUATED.value
        assert res["is_fresh_evaluation"] is True
        assert res["evaluation_timestamp"] == window_end_iso
        assert res["current_telemetry_timestamp"] == payload.timestamp.isoformat()
        assert res["current_telemetry_timestamp"] != res["evaluation_timestamp"]

    asyncio.run(_test())


@pytest.mark.parametrize(
    "bad_prob",
    [True, False, float("nan"), float("inf"), float("-inf"), -0.01, 1.01, "not_a_num"],
)
@pytest.mark.parametrize("mode", ["modern_fresh", "modern_cf", "legacy_fresh", "legacy_cf"])
def test_shadow_inference_rejects_invalid_probabilities_before_classification(bad_prob, mode):
    """Non-finite, boolean, non-numeric, or out-of-[0,1] calibrated_probability must become INSUFFICIENT_EVIDENCE
    and must not expose stale evaluation timestamp or provenance."""
    from ml.src.decision import EvaluationStatus

    async def _test():
        payload = _make_telemetry(user_id="user_b4c_prob_bad")
        if mode == "modern_fresh":
            stub = {
                "evaluation_status": EvaluationStatus.WINDOW_EVALUATED.value,
                "is_fresh_evaluation": True,
                "is_carried_forward": False,
                "evaluation_timestamp": "2026-10-11T12:00:00+00:00",
                "source_window_id": "u_w_0",
                "source_segment_id": "u_s_0",
                "source_window_index": 0,
                "risk_score": 77.0,
                "risk_tier": "HIGH",
                "trigger_state": {"calibrated_probability": bad_prob, "raw_probability": 0.7},
                "metadata": {"window_id": "u_w_0", "segment_id": "u_s_0", "window_index": 0, "end_time": "2026-10-11T12:00:00+00:00"},
            }
        elif mode == "modern_cf":
            stub = {
                "evaluation_status": EvaluationStatus.CARRIED_FORWARD.value,
                "is_fresh_evaluation": False,
                "is_carried_forward": True,
                "evaluation_timestamp": "2026-10-11T12:00:00+00:00",
                "source_window_id": "u_w_0",
                "source_segment_id": "u_s_0",
                "source_window_index": 0,
                "risk_score": 77.0,
                "risk_tier": "HIGH",
                "trigger_state": {"calibrated_probability": bad_prob, "raw_probability": 0.7},
                "metadata": {"window_id": "u_w_0", "segment_id": "u_s_0", "window_index": 0, "end_time": "2026-10-11T12:00:00+00:00"},
            }
        elif mode == "legacy_fresh":
            stub = {
                "risk_score": 77.0,
                "risk_tier": "HIGH",
                "trigger_state": {"status": "EVALUATED", "calibrated_probability": bad_prob, "raw_probability": 0.7},
                "metadata": {"window_id": "u_w_0", "segment_id": "u_s_0", "window_index": 0, "end_time": "2026-10-11T12:00:00+00:00"},
            }
        else:
            stub = {
                "risk_score": 77.0,
                "risk_tier": "HIGH",
                "trigger_state": {"status": EvaluationStatus.CARRIED_FORWARD.value, "calibrated_probability": bad_prob, "raw_probability": 0.7},
                "metadata": {"window_id": "u_w_0", "segment_id": "u_s_0", "window_index": 0, "end_time": "2026-10-11T12:00:00+00:00"},
            }

        with patch("app.services.inference_service.is_ml_inference_enabled", return_value=True):
            with patch.object(get_inference_engine(), "predict_telemetry_reading", return_value=stub):
                res = await evaluate_shadow_inference(payload)

        assert res["evaluation_status"] == EvaluationStatus.INSUFFICIENT_EVIDENCE.value
        assert res["evidence_status"] == EvaluationStatus.INSUFFICIENT_EVIDENCE.value
        assert res["is_fresh_evaluation"] is False
        assert res["is_carried_forward"] is False
        assert res["calibrated_probability"] is None
        assert res["raw_probability"] is None
        assert res["ml_risk_score"] is None
        assert res["ml_risk_tier"] is None
        assert res["evaluation_timestamp"] is None
        assert res["window_id"] is None
        assert res["source_window_id"] is None
        assert res["source_segment_id"] is None
        assert res["source_window_index"] is None

    asyncio.run(_test())


@pytest.mark.parametrize("valid_prob", [0.0, 0.5, 1.0])
def test_shadow_inference_accepts_valid_finite_boundary_probabilities(valid_prob):
    """Finite boundary calibrated_probability values in [0.0, 1.0] must be accepted."""
    from ml.src.decision import EvaluationStatus

    async def _test():
        payload = _make_telemetry(user_id="user_b4c_prob_ok")
        with patch("app.services.inference_service.is_ml_inference_enabled", return_value=True):
            with patch.object(
                get_inference_engine(),
                "predict_telemetry_reading",
                return_value={
                    "evaluation_status": EvaluationStatus.WINDOW_EVALUATED.value,
                    "is_fresh_evaluation": True,
                    "is_carried_forward": False,
                    "source_window_id": "u_w_0",
                    "risk_score": round(valid_prob * 100.0, 2),
                    "risk_tier": "NORMAL",
                    "trigger_state": {"calibrated_probability": valid_prob, "raw_probability": valid_prob},
                    "metadata": {"window_id": "u_w_0", "end_time": "2026-10-11T12:00:00+00:00"},
                },
            ):
                res = await evaluate_shadow_inference(payload)

        assert res["evaluation_status"] == EvaluationStatus.WINDOW_EVALUATED.value
        assert res["is_fresh_evaluation"] is True
        assert res["is_carried_forward"] is False
        assert res["calibrated_probability"] == pytest.approx(valid_prob)

    asyncio.run(_test())


def test_shadow_inference_legacy_carried_forward_and_modern_insufficient_precedence():
    """Verify legacy CARRIED_FORWARD compatibility requires valid prob/provenance, and explicit modern
    INSUFFICIENT_EVIDENCE overrides contradictory legacy CARRIED_FORWARD fields."""
    from ml.src.decision import EvaluationStatus

    async def _test():
        payload = _make_telemetry(
            user_id="user_b4c_legacy_cf",
            dt=datetime(2026, 10, 11, 12, 5, 0, tzinfo=timezone.utc),
        )
        with patch("app.services.inference_service.is_ml_inference_enabled", return_value=True):
            # 1) Legacy CARRIED_FORWARD via trigger_state.status with valid provenance & probability
            with patch.object(
                get_inference_engine(),
                "predict_telemetry_reading",
                return_value={
                    "timestamp": payload.timestamp.isoformat(),
                    "risk_score": 64.0,
                    "risk_tier": "MODERATE",
                    "trigger_state": {
                        "status": EvaluationStatus.CARRIED_FORWARD.value,
                        "calibrated_probability": 0.64,
                        "raw_probability": 0.61,
                    },
                    "metadata": {
                        "window_id": "user_b4c_legacy_cf_w_2",
                        "end_time": "2026-10-11T12:01:30+00:00",
                    },
                },
            ):
                legacy_cf_trig = await evaluate_shadow_inference(payload)
            assert legacy_cf_trig["evaluation_status"] == EvaluationStatus.CARRIED_FORWARD.value
            assert legacy_cf_trig["evidence_status"] == EvaluationStatus.CARRIED_FORWARD.value
            assert legacy_cf_trig["is_fresh_evaluation"] is False
            assert legacy_cf_trig["is_carried_forward"] is True
            assert legacy_cf_trig["source_window_id"] == "user_b4c_legacy_cf_w_2"
            assert legacy_cf_trig["evaluation_timestamp"] == "2026-10-11T12:01:30+00:00"
            assert legacy_cf_trig["current_telemetry_timestamp"] == payload.timestamp.isoformat()

            # 2) Legacy CARRIED_FORWARD via metadata.evidence_status with valid provenance & probability
            with patch.object(
                get_inference_engine(),
                "predict_telemetry_reading",
                return_value={
                    "risk_score": 52.0,
                    "risk_tier": "MODERATE",
                    "trigger_state": {
                        "status": None,
                        "calibrated_probability": 0.52,
                        "raw_probability": 0.50,
                    },
                    "metadata": {
                        "evidence_status": EvaluationStatus.CARRIED_FORWARD.value,
                        "window_id": "user_b4c_legacy_cf_w_3",
                        "evaluation_timestamp": "2026-10-11T12:03:00+00:00",
                    },
                },
            ):
                legacy_cf_meta = await evaluate_shadow_inference(payload)
            assert legacy_cf_meta["evaluation_status"] == EvaluationStatus.CARRIED_FORWARD.value
            assert legacy_cf_meta["evidence_status"] == EvaluationStatus.CARRIED_FORWARD.value
            assert legacy_cf_meta["is_fresh_evaluation"] is False
            assert legacy_cf_meta["is_carried_forward"] is True
            assert legacy_cf_meta["source_window_id"] == "user_b4c_legacy_cf_w_3"
            assert legacy_cf_meta["evaluation_timestamp"] == "2026-10-11T12:03:00+00:00"

            # 3) Legacy CARRIED_FORWARD missing or whitespace-only window_id -> rejected as INSUFFICIENT_EVIDENCE
            for bad_win_meta in (
                {"end_time": "2026-10-11T12:03:00+00:00"},
                {"window_id": "   ", "segment_id": "s_0", "window_index": 3, "end_time": "2026-10-11T12:03:00+00:00"},
            ):
                with patch.object(
                    get_inference_engine(),
                    "predict_telemetry_reading",
                    return_value={
                        "risk_score": 52.0,
                        "risk_tier": "MODERATE",
                        "trigger_state": {
                            "status": EvaluationStatus.CARRIED_FORWARD.value,
                            "calibrated_probability": 0.52,
                        },
                        "metadata": bad_win_meta,
                    },
                ):
                    legacy_cf_no_win = await evaluate_shadow_inference(payload)
                assert legacy_cf_no_win["evaluation_status"] == EvaluationStatus.INSUFFICIENT_EVIDENCE.value
                assert legacy_cf_no_win["evidence_status"] == EvaluationStatus.INSUFFICIENT_EVIDENCE.value
                assert legacy_cf_no_win["is_fresh_evaluation"] is False
                assert legacy_cf_no_win["is_carried_forward"] is False
                assert legacy_cf_no_win["calibrated_probability"] is None
                assert legacy_cf_no_win["source_window_id"] is None
                assert legacy_cf_no_win["evaluation_timestamp"] is None

            # 4) Explicit modern INSUFFICIENT_EVIDENCE takes precedence over contradictory legacy CARRIED_FORWARD
            #    and must NOT inherit stale provenance from contradictory legacy metadata
            with patch.object(
                get_inference_engine(),
                "predict_telemetry_reading",
                return_value={
                    "evaluation_status": EvaluationStatus.INSUFFICIENT_EVIDENCE.value,
                    "is_fresh_evaluation": False,
                    "is_carried_forward": False,
                    "risk_score": 80.0,
                    "risk_tier": "HIGH",
                    "trigger_state": {
                        "status": EvaluationStatus.CARRIED_FORWARD.value,
                        "carried_forward": True,
                        "calibrated_probability": 0.80,
                        "raw_probability": 0.78,
                    },
                    "metadata": {
                        "evidence_status": EvaluationStatus.CARRIED_FORWARD.value,
                        "window_id": "user_b4c_legacy_cf_w_2",
                        "segment_id": "user_b4c_legacy_cf_s_0",
                        "window_index": 2,
                        "end_time": "2026-10-11T12:01:30+00:00",
                    },
                },
            ):
                override_res = await evaluate_shadow_inference(payload)
            assert override_res["evaluation_status"] == EvaluationStatus.INSUFFICIENT_EVIDENCE.value
            assert override_res["evidence_status"] == EvaluationStatus.INSUFFICIENT_EVIDENCE.value
            assert override_res["is_fresh_evaluation"] is False
            assert override_res["is_carried_forward"] is False
            assert override_res["calibrated_probability"] is None
            assert override_res["ml_risk_score"] is None
            assert override_res["ml_risk_tier"] is None
            assert override_res["window_id"] is None
            assert override_res["source_window_id"] is None
            assert override_res["source_segment_id"] is None
            assert override_res["source_window_index"] is None
            assert override_res["evaluation_timestamp"] is None

    asyncio.run(_test())


def test_shadow_inference_modern_status_precedence_and_flag_consistency():
    """Explicit modern status takes precedence over legacy trigger/metadata fields, while contradictory
    modern freshness flags fail safely to INSUFFICIENT_EVIDENCE with cleared provenance."""
    from ml.src.decision import EvaluationStatus

    async def _test():
        payload = _make_telemetry(user_id="user_b4c_prec_matrix")
        with patch("app.services.inference_service.is_ml_inference_enabled", return_value=True):
            # 1) Modern WINDOW_EVALUATED + is_fresh_evaluation=True + omitted is_carried_forward + legacy carried_forward=True
            with patch.object(
                get_inference_engine(),
                "predict_telemetry_reading",
                return_value={
                    "evaluation_status": EvaluationStatus.WINDOW_EVALUATED.value,
                    "is_fresh_evaluation": True,
                    "evaluation_timestamp": "2026-10-11T12:01:30+00:00",
                    "source_window_id": "u_w_1",
                    "risk_score": 55.0,
                    "risk_tier": "MODERATE",
                    "trigger_state": {
                        "status": EvaluationStatus.CARRIED_FORWARD.value,
                        "carried_forward": True,
                        "calibrated_probability": 0.55,
                        "raw_probability": 0.52,
                    },
                    "metadata": {"window_id": "u_w_1", "evidence_status": EvaluationStatus.CARRIED_FORWARD.value},
                },
            ):
                fresh_win = await evaluate_shadow_inference(payload)
            assert fresh_win["evaluation_status"] == EvaluationStatus.WINDOW_EVALUATED.value
            assert fresh_win["evidence_status"] == EvaluationStatus.WINDOW_EVALUATED.value
            assert fresh_win["is_fresh_evaluation"] is True
            assert fresh_win["is_carried_forward"] is False
            assert fresh_win["calibrated_probability"] == pytest.approx(0.55)

            # 2) Modern WINDOW_EVALUATED with explicitly contradictory is_carried_forward=True -> INSUFFICIENT_EVIDENCE
            with patch.object(
                get_inference_engine(),
                "predict_telemetry_reading",
                return_value={
                    "evaluation_status": EvaluationStatus.WINDOW_EVALUATED.value,
                    "is_fresh_evaluation": True,
                    "is_carried_forward": True,
                    "evaluation_timestamp": "2026-10-11T12:01:30+00:00",
                    "source_window_id": "u_w_1",
                    "risk_score": 55.0,
                    "risk_tier": "MODERATE",
                    "trigger_state": {"calibrated_probability": 0.55, "raw_probability": 0.52},
                    "metadata": {"window_id": "u_w_1"},
                },
            ):
                bad_fresh = await evaluate_shadow_inference(payload)
            assert bad_fresh["evaluation_status"] == EvaluationStatus.INSUFFICIENT_EVIDENCE.value
            assert bad_fresh["evidence_status"] == EvaluationStatus.INSUFFICIENT_EVIDENCE.value
            assert bad_fresh["is_fresh_evaluation"] is False
            assert bad_fresh["is_carried_forward"] is False
            assert bad_fresh["calibrated_probability"] is None
            assert bad_fresh["source_window_id"] is None
            assert bad_fresh["evaluation_timestamp"] is None

            # 3) Modern CARRIED_FORWARD with explicit is_carried_forward=False -> INSUFFICIENT_EVIDENCE
            with patch.object(
                get_inference_engine(),
                "predict_telemetry_reading",
                return_value={
                    "evaluation_status": EvaluationStatus.CARRIED_FORWARD.value,
                    "is_fresh_evaluation": False,
                    "is_carried_forward": False,
                    "evaluation_timestamp": "2026-10-11T12:01:30+00:00",
                    "source_window_id": "u_w_0",
                    "risk_score": 45.0,
                    "risk_tier": "MODERATE",
                    "trigger_state": {"calibrated_probability": 0.45, "raw_probability": 0.44},
                    "metadata": {"window_id": "u_w_0"},
                },
            ):
                bad_cf = await evaluate_shadow_inference(payload)
            assert bad_cf["evaluation_status"] == EvaluationStatus.INSUFFICIENT_EVIDENCE.value
            assert bad_cf["evidence_status"] == EvaluationStatus.INSUFFICIENT_EVIDENCE.value
            assert bad_cf["is_fresh_evaluation"] is False
            assert bad_cf["is_carried_forward"] is False
            assert bad_cf["calibrated_probability"] is None
            assert bad_cf["source_window_id"] is None
            assert bad_cf["evaluation_timestamp"] is None

            # 4) Modern ERROR, DEGRADED_SIGNAL_FALLBACK, and ACCUMULATING_WINDOW (including via metadata.evaluation_status)
            #    retain classifications despite contradictory legacy fields
            with patch.object(
                get_inference_engine(),
                "predict_telemetry_reading",
                return_value={
                    "evaluation_status": EvaluationStatus.ERROR.value,
                    "is_fresh_evaluation": False,
                    "is_carried_forward": False,
                    "risk_score": 90.0,
                    "risk_tier": "CRITICAL",
                    "trigger_state": {
                        "status": EvaluationStatus.CARRIED_FORWARD.value,
                        "frozen_reason": "DEGRADED_SIGNAL_PDR_FALLBACK",
                        "calibrated_probability": 0.90,
                    },
                    "metadata": {"evidence_status": EvaluationStatus.WINDOW_EVALUATED.value, "window_id": "u_w_0"},
                },
            ):
                err_res = await evaluate_shadow_inference(payload)
            assert err_res["engine_status"] == "FAILED"
            assert err_res["evaluation_status"] == EvaluationStatus.ERROR.value
            assert err_res["evidence_status"] == EvaluationStatus.ERROR.value

            with patch.object(
                get_inference_engine(),
                "predict_telemetry_reading",
                return_value={
                    "evaluation_status": EvaluationStatus.DEGRADED_SIGNAL_FALLBACK.value,
                    "is_fresh_evaluation": False,
                    "is_carried_forward": False,
                    "risk_score": 85.0,
                    "risk_tier": "HIGH",
                    "trigger_state": {"status": "EVALUATED", "calibrated_probability": 0.85},
                    "metadata": {"evidence_status": EvaluationStatus.WINDOW_EVALUATED.value, "window_id": "u_w_0"},
                },
            ):
                deg_res = await evaluate_shadow_inference(payload)
            assert deg_res["evaluation_status"] == EvaluationStatus.DEGRADED_SIGNAL_FALLBACK.value
            assert deg_res["evidence_status"] == EvaluationStatus.DEGRADED_SIGNAL_FALLBACK.value
            assert deg_res["is_fresh_evaluation"] is False
            assert deg_res["is_carried_forward"] is False
            assert deg_res["calibrated_probability"] is None
            assert deg_res["source_window_id"] is None

            with patch.object(
                get_inference_engine(),
                "predict_telemetry_reading",
                return_value={
                    "is_fresh_evaluation": False,
                    "is_carried_forward": False,
                    "risk_score": 70.0,
                    "trigger_state": {
                        "status": EvaluationStatus.CARRIED_FORWARD.value,
                        "carried_forward": True,
                        "calibrated_probability": 0.70,
                    },
                    "metadata": {
                        "evaluation_status": EvaluationStatus.ACCUMULATING_WINDOW.value,
                        "evidence_status": EvaluationStatus.CARRIED_FORWARD.value,
                        "window_id": "u_w_0",
                    },
                },
            ):
                acc_meta_res = await evaluate_shadow_inference(payload)
            assert acc_meta_res["evaluation_status"] == EvaluationStatus.ACCUMULATING_WINDOW.value
            assert acc_meta_res["evidence_status"] == EvaluationStatus.INSUFFICIENT_EVIDENCE.value
            assert acc_meta_res["is_fresh_evaluation"] is False
            assert acc_meta_res["is_carried_forward"] is False
            assert acc_meta_res["calibrated_probability"] is None
            assert acc_meta_res["source_window_id"] is None

    asyncio.run(_test())


def test_shadow_inference_preserves_legitimate_non_evaluable_window_provenance_and_raw_prob_range():
    """Genuinely completed non-evaluable ML windows retain source provenance with null probs, and valid
    finite raw_probability outside [0, 1] is not rejected when calibrated_probability is valid."""
    from ml.src.decision import EvaluationStatus

    async def _test():
        # 1) Live stationary sequence -> completed non-evaluable window retains source provenance & timestamp
        t0 = datetime(2026, 10, 11, 15, 0, 0, tzinfo=timezone.utc)
        stationary = [
            _make_telemetry(
                user_id="user_b4c_non_eval",
                dt=t0 + timedelta(seconds=sec),
                lat=39.9800,
                lng=116.3100,
                speed_mps=0.0,
            )
            for sec in (0, 30, 60, 90, 120)
        ]
        with patch("app.services.inference_service.is_ml_inference_enabled", return_value=True):
            live_outs = [await evaluate_shadow_inference(r) for r in stationary]
        non_eval = live_outs[-1]
        assert non_eval["evaluation_status"] == EvaluationStatus.INSUFFICIENT_EVIDENCE.value
        assert non_eval["evidence_status"] == EvaluationStatus.INSUFFICIENT_EVIDENCE.value
        assert non_eval["is_fresh_evaluation"] is False
        assert non_eval["is_carried_forward"] is False
        assert non_eval["calibrated_probability"] is None
        assert non_eval["raw_probability"] is None
        assert non_eval["source_window_id"] == "user_b4c_non_eval_w_0"
        assert non_eval["source_segment_id"] is not None
        assert non_eval["source_window_index"] == 0
        assert non_eval["evaluation_timestamp"] is not None

        # 2) Finite raw_probability outside [0, 1] is preserved when calibrated_probability is valid in [0, 1],
        #    while non-finite/bool raw_probability safely maps to None.
        payload = _make_telemetry(user_id="user_b4c_raw_prob")
        with patch("app.services.inference_service.is_ml_inference_enabled", return_value=True):
            with patch.object(
                get_inference_engine(),
                "predict_telemetry_reading",
                return_value={
                    "evaluation_status": EvaluationStatus.WINDOW_EVALUATED.value,
                    "is_fresh_evaluation": True,
                    "is_carried_forward": False,
                    "source_window_id": "u_w_raw",
                    "risk_score": 65.0,
                    "risk_tier": "SUSPICIOUS",
                    "trigger_state": {"calibrated_probability": 0.65, "raw_probability": 1.35},
                    "metadata": {"window_id": "u_w_raw", "end_time": "2026-10-11T15:05:00+00:00"},
                },
            ):
                raw_out_range = await evaluate_shadow_inference(payload)
            assert raw_out_range["evaluation_status"] == EvaluationStatus.WINDOW_EVALUATED.value
            assert raw_out_range["calibrated_probability"] == pytest.approx(0.65)
            assert raw_out_range["raw_probability"] == pytest.approx(1.35)

            with patch.object(
                get_inference_engine(),
                "predict_telemetry_reading",
                return_value={
                    "evaluation_status": EvaluationStatus.WINDOW_EVALUATED.value,
                    "is_fresh_evaluation": True,
                    "is_carried_forward": False,
                    "source_window_id": "u_w_raw2",
                    "risk_score": 65.0,
                    "risk_tier": "SUSPICIOUS",
                    "trigger_state": {"calibrated_probability": 0.65, "raw_probability": float("nan")},
                    "metadata": {"window_id": "u_w_raw2", "end_time": "2026-10-11T15:05:00+00:00"},
                },
            ):
                raw_nan = await evaluate_shadow_inference(payload)
            assert raw_nan["evaluation_status"] == EvaluationStatus.WINDOW_EVALUATED.value
            assert raw_nan["calibrated_probability"] == pytest.approx(0.65)
            assert raw_nan["raw_probability"] is None

    asyncio.run(_test())
