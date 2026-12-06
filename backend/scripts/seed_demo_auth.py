"""
Development-ONLY helper to provision demo caregiver, technical, patient, and device records.
Refuses to run in production (`APP_ENV=production`). Requires explicit APP_ENV=development
and caller-supplied passwords via arguments or environment variables (no hardcoded prod secrets).
"""
from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_BACKEND_DIR = _REPO_ROOT / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.config import is_production
from app.db import dispose_engine, init_db
from app.services.auth_service import (
    create_patient_device,
    link_caregiver_patient,
    provision_user_account,
)


async def _seed(caregiver_pw: str, technical_pw: str, patient_pw: str, patient_id: str) -> None:
    if is_production():
        raise SystemExit("Refusing to run demo auth provisioning in production environment.")

    await init_db()
    try:
        try:
            await provision_user_account(
                user_id="caregiver_primary",
                email="caregiver@local.dev",
                password=caregiver_pw,
                role="caregiver",
                display_name="Primary Caregiver (Dev)",
            )
        except ValueError:
            pass

        try:
            await provision_user_account(
                user_id="tech_operator_1",
                email="technical@local.dev",
                password=technical_pw,
                role="technical",
                display_name="Technical Operator (Dev)",
            )
        except ValueError:
            pass

        try:
            await provision_user_account(
                user_id=patient_id,
                email=f"{patient_id}@local.dev",
                password=patient_pw,
                role="patient",
                display_name=f"Demo Patient ({patient_id})",
            )
        except ValueError:
            pass

        await link_caregiver_patient(
            caregiver_id="caregiver_primary",
            patient_id=patient_id,
            access_level="primary_guardian",
            granted_by="seed_demo_auth",
        )
        dev, raw_tok = await create_patient_device(
            patient_id=patient_id,
            device_name="Dev Telemetry Device",
            created_by="seed_demo_auth",
        )
        print("Demo provisioning complete (development only):")
        print("  caregiver@local.dev (role=caregiver, primary_guardian)")
        print("  technical@local.dev (role=technical)")
        print(f"  {patient_id}@local.dev (role=patient)")
        print(f"  device_id={dev.device_id} device_token={raw_tok}")
    finally:
        await dispose_engine()


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed local dev demo auth records.")
    parser.add_argument("--patient-id", default="test_user_000")
    parser.add_argument("--caregiver-password", default=os.getenv("DEV_CAREGIVER_PASSWORD"))
    parser.add_argument("--technical-password", default=os.getenv("DEV_TECHNICAL_PASSWORD"))
    parser.add_argument("--patient-password", default=os.getenv("DEV_PATIENT_PASSWORD"))
    args = parser.parse_args()

    if not args.caregiver_password or not args.technical_password or not args.patient_password:
        raise SystemExit(
            "Explicit dev passwords required via flags or DEV_*_PASSWORD environment variables."
        )
    asyncio.run(_seed(args.caregiver_password, args.technical_password, args.patient_password, args.patient_id))


if __name__ == "__main__":
    main()
