"""
Operator CLI for retention inspection, bounded purge sweeps, and explicit patient data erasure.

Examples (from repository root):
  backend/.venv/Scripts/python.exe backend/scripts/data_lifecycle.py retention-status
  backend/.venv/Scripts/python.exe backend/scripts/data_lifecycle.py run-retention
  backend/.venv/Scripts/python.exe backend/scripts/data_lifecycle.py erase-patient --patient-id pat_001 --yes
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_BACKEND_DIR = _REPO_ROOT / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.db import dispose_engine, init_db
from app.services.data_lifecycle import (
    describe_retention_status,
    erase_patient_data,
    run_retention_sweep,
)


async def _run(args: argparse.Namespace) -> None:
    if args.command == "retention-status":
        print(json.dumps(describe_retention_status(), indent=2))
        return

    await init_db()
    try:
        if args.command == "run-retention":
            res = await run_retention_sweep()
            print(json.dumps(res, indent=2))
        elif args.command == "erase-patient":
            if not args.yes:
                raise SystemExit("Refusing destructive erasure without explicit --yes confirmation flag.")
            res = await erase_patient_data(
                args.patient_id,
                delete_user_account=args.delete_account,
                requested_by="operator_cli",
            )
            print(json.dumps(res, indent=2))
    finally:
        await dispose_engine()


def main() -> None:
    parser = argparse.ArgumentParser(description="Mobility Guardian retention and erasure lifecycle CLI.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("retention-status", help="Inspect configured retention settings and unconfigured gaps.")
    sub.add_parser("run-retention", help="Run policy-gated retention sweep (no-op unless RETENTION_PURGE_ENABLED=true).")

    p_erase = sub.add_parser("erase-patient", help="Erase all patient-scoped records and in-memory state.")
    p_erase.add_argument("--patient-id", required=True)
    p_erase.add_argument("--delete-account", action="store_true", help="Also remove the patient's UserRow if role == 'patient'.")
    p_erase.add_argument("--yes", action="store_true", help="Required confirmation flag for irreversible erasure.")

    args = parser.parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
