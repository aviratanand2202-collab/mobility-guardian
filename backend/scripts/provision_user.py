"""
Server-side operator CLI for provisioning user accounts and caregiver-patient links.

Usage (from repository root):
  backend/.venv/Scripts/python.exe backend/scripts/provision_user.py \
      --user-id cg_primary_1 --email caregiver@example.org --password "..." \
      --role caregiver --link-patient test_user_000 --access-level primary_guardian
"""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_BACKEND_DIR = _REPO_ROOT / "backend"
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.db import dispose_engine, init_db
from app.services.auth_service import link_caregiver_patient, provision_user_account


async def _run(args: argparse.Namespace) -> None:
    await init_db()
    try:
        user = await provision_user_account(
            user_id=args.user_id,
            email=args.email,
            password=args.password,
            role=args.role,
            display_name=args.display_name,
        )
        print(f"Provisioned user_id={user.user_id} role={user.role} email={user.email}")
        if args.link_patient:
            if user.role != "caregiver":
                raise SystemExit("--link-patient requires --role caregiver")
            link = await link_caregiver_patient(
                caregiver_id=user.user_id,
                patient_id=args.link_patient,
                access_level=args.access_level,
                granted_by="operator_cli",
            )
            print(
                f"Linked caregiver={link.caregiver_id} -> patient={link.patient_id} "
                f"access_level={link.access_level}"
            )
    finally:
        await dispose_engine()


def main() -> None:
    parser = argparse.ArgumentParser(description="Provision Mobility Guardian accounts.")
    parser.add_argument("--user-id", required=True)
    parser.add_argument("--email", required=True)
    parser.add_argument("--password", required=True)
    parser.add_argument("--role", required=True, choices=["patient", "caregiver", "technical"])
    parser.add_argument("--display-name", default=None)
    parser.add_argument("--link-patient", default=None)
    parser.add_argument(
        "--access-level",
        default="primary_guardian",
        choices=["primary_guardian", "secondary_caregiver"],
    )
    args = parser.parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
