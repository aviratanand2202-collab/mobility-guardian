# Predictive Geofencing & Trajectory Safety Platform

Monorepo for the AI-driven predictive geofencing project. See `/docs` for the
full project spec, limitations, and roadmap.

## Structure

```
/shared/      Cross-team contracts. schema.json is the single source of truth
              for all data shapes exchanged between ml/ and backend/.
              Do not change without updating both sides.
/ml/          Person A: data synthesis, feature extraction, model training,
              TOST validation, TreeSHAP.
/backend/     Person B: FastAPI server, WebSocket streaming, PDR hysteresis
              state machine, battery pulse logic, caregiver dismissal /
              MAD quarantine logic.
/frontend/    React caregiver dashboard: live map, risk panels, SHAP
              explanations.
/docs/        Project spec, limitations, roadmap, consent/governance notes.
```

## Ownership boundaries

- `ml/` and `backend/` each have their own dependency manifest. Do not
  cross-import between them directly — all communication happens through
  the shapes defined in `shared/schema.json`, either via the REST/WebSocket
  API (backend ingests ML output, frontend consumes backend output) or via
  a serialized model artifact handoff (`ml/models/*.onnx` or `*.pkl`) that
  the backend loads for inference.
- Raw datasets, trained model checkpoints, and other large artifacts are
  gitignored. Hand these off outside of git (shared drive / release
  artifact) and document the handoff in `docs/`.

## Getting started

### Fast Path (Single Command)

To launch both the backend (FastAPI) and frontend (React/Vite) development servers together with color-coded interleaved logs, automatic health check polling, and graceful cleanup:

```bash
# On Linux, macOS, or Git Bash:
./dev_up.sh

# On Windows PowerShell:
./dev_up.ps1

# On Windows Command Prompt:
dev_up.bat
```

> **Local Development vs. Production Configuration**:
> - **Local Dev Launchers (`dev_up.sh`, `dev_up.ps1`, `dev_up.bat`):** Bind strictly to loopback (`127.0.0.1:8000` backend, `127.0.0.1:5173` Vite), add the repository root to `PYTHONPATH`, default `APP_ENV=development` and `ALLOW_UNAUTHENTICATED_DEV=true` for immediate local preview (override with `ALLOW_UNAUTHENTICATED_DEV=false` and `backend/scripts/seed_demo_auth.py` to test Login/RBAC), and select `backend/app/data/demo_app.db` if present (falling back to existing `backend/app/data/app.db` when `demo_app.db` does not exist).
> - **Production (`APP_ENV=production`):** Defaults fail-closed in `backend/app/config.py` — `ALLOW_UNAUTHENTICATED_DEV` and `ENABLE_DEV_SIMULATION` are unconditionally ignored (`False`), and strong `JWT_SECRET`, HTTPS/WSS, and explicit `CORS_ALLOWED_ORIGINS` / `WS_ALLOWED_ORIGINS` are enforced. See `docs/deployment.md` and `.env.production.example`.

### Demonstrating Live Telemetry & Movement

Once the development stack is running, feed live telemetry in a separate terminal:

**Option A: Replay Real Beijing GeoLife Trajectory (Tracked Fixture)**
```bash
# Replay 15 real GeoLife points with automatic consent registration
python scripts/replay_trajectory.py --record-consent --speed-multiplier 2.0
```

**Option B: Synthetic Movement Phenotypes (Algase Typology)**
```bash
# Simulate 50 points of normal walking around Beijing coordinates
python backend/scripts/trajectory_simulator.py --user-id 000 --pattern normal --anchor-lat 39.9847 --anchor-lng 116.3184
```

If you prefer to run services individually or debug a single component:

```bash
# ML side
cd ml && python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt

# Backend side
cd backend && python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
uvicorn app.main:app --reload

# Frontend side
cd frontend && npm install && npm run dev
```

## Documentation & Technical Handoff

- [Care Ontology & Clinical-to-Home Architecture](docs/care_ontology_architecture.md)
- [Production Deployment & Operations Guide](docs/deployment.md)
- [Final Verification Record](docs/verification_record.md)
- [Roadmap](docs/roadmap.md) and [System Limitations](docs/limitations.md)
