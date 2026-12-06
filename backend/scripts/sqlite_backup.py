"""
Operator CLI for WAL-safe, AES-256-GCM encrypted SQLite backups and isolated restore drills.

Keys are read exclusively from environment variables (`BACKUP_ENCRYPTION_KEY`,
`BACKUP_ENCRYPTION_KEY_ID`, `BACKUP_ENCRYPTION_PREVIOUS_KEYS`) so secrets never
appear on process command lines.

Examples (from repository root):
  backend/.venv/Scripts/python.exe backend/scripts/sqlite_backup.py backup --dest C:/backups/app-snap.mgbak
  backend/.venv/Scripts/python.exe backend/scripts/sqlite_backup.py verify-restore --backup C:/backups/app-snap.mgbak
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

from app.services.sqlite_backup import create_sqlite_backup, validate_restore_drill


def main() -> None:
    parser = argparse.ArgumentParser(description="Mobility Guardian encrypted SQLite backup & isolated restore verification.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_bkp = sub.add_parser("backup", help="Create an online WAL-consistent encrypted SQLite backup.")
    p_bkp.add_argument("--source", default=None, help="Source SQLite DB path (defaults to configured DATABASE_PATH).")
    p_bkp.add_argument("--dest", default=None, help="Destination encrypted backup file path (.mgbak).")
    p_bkp.add_argument("--overwrite", action="store_true", help="Overwrite destination file if it exists.")
    p_bkp.add_argument(
        "--plaintext-dev-only",
        action="store_true",
        help="Explicit opt-in for plaintext backup in non-production only (rejected in production).",
    )

    p_rst = sub.add_parser(
        "verify-restore",
        help="Decrypt and restore backup into an isolated temporary directory and verify integrity, FKs, and startup.",
    )
    p_rst.add_argument("--backup", required=True, help="Backup file path (.mgbak) to validate.")
    p_rst.add_argument(
        "--plaintext-dev-only",
        action="store_true",
        help="Allow verifying a dev-only plaintext backup in non-production only.",
    )

    args = parser.parse_args()
    if args.command == "backup":
        res = create_sqlite_backup(
            args.source,
            args.dest,
            overwrite=args.overwrite,
            verify_integrity=True,
            allow_plaintext=args.plaintext_dev_only,
        )
        print(json.dumps(res, indent=2))
    elif args.command == "verify-restore":
        res = asyncio.run(
            validate_restore_drill(
                args.backup,
                verify_startup_schema=True,
                allow_plaintext=args.plaintext_dev_only,
            )
        )
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
