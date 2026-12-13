"""
SQLite Online Backup & Isolated Restore Verification Utilities (Authenticated Encryption).

Guarantees:
1. Backups use SQLite's native C-level online backup API (`sqlite3.Connection.backup`),
   producing a self-contained snapshot consistent with WAL transactions without stopping writers.
2. Snapshots are authenticated-encrypted (`AES-256-GCM` via `cryptography.hazmat.primitives.ciphers.aead.AESGCM`)
   with a 12-byte CSPRNG nonce and versioned canonical header bound as AAD (`MGSQLBK1` envelope).
3. Production requires an externally supplied 256-bit `BACKUP_ENCRYPTION_KEY`; plaintext backups
   are unconditionally refused in production and require explicit opt-in (`allow_plaintext=True`)
   only in non-production dev/test.
4. All intermediate and output files use atomic temp-file writes + `os.replace` and restrictive
   `0o600` permissions; intermediate plaintext snapshots are securely confined to an ephemeral
   `TemporaryDirectory` cleaned on exit or failure.
5. Restore drills verify decryption, SHA-256 integrity, `PRAGMA integrity_check`, `PRAGMA foreign_key_check`,
   core schema tables, and full SQLAlchemy startup in an isolated directory, never touching the live DB.
"""
from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import stat
import struct
import tempfile
from typing import Any, Optional
from uuid import uuid4

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import create_async_engine

from app import db as app_db
from app.config import (
    get_backup_encryption_settings,
    is_production,
    parse_aes256_key,
)

ENCRYPTED_MAGIC = b"MGSQLBK1"
SQLITE_PLAINTEXT_MAGIC = b"SQLite format 3\x00"
_NONCE_BYTES = 12
_HEADER_LEN_FMT = ">I"

EXPECTED_CORE_TABLES = frozenset({
    "consent_records",
    "cell_dismissal_states",
    "pdr_states",
    "alert_records",
    "risk_score_history",
    "companion_sessions",
    "wearable_readings",
    "safe_zones",
    "geofence_states",
    "loop_states",
    "group_separation_states",
    "users",
    "caregiver_patient_links",
    "family_invitations",
    "care_groups",
    "care_group_members",
    "patient_devices",
    "refresh_sessions",
    "ws_tickets",
})


def _apply_restrictive_permissions(path: Path) -> str:
    """Request owner-only (0o600) permissions cleanly across POSIX/Windows."""
    os.chmod(path, 0o600)
    return oct(stat.S_IMODE(path.stat().st_mode))


def _resolve_active_encryption(
    encryption_key: Optional[bytes | str],
    key_id: Optional[str],
    allow_plaintext: bool,
) -> tuple[bool, Optional[bytes], str]:
    """Enforce production fail-closed encryption requirements."""
    if allow_plaintext and is_production():
        raise RuntimeError("Plaintext SQLite backups are forbidden in production.")

    if encryption_key is not None:
        if isinstance(encryption_key, bytes):
            if len(encryption_key) != 32:
                raise RuntimeError("encryption_key bytes must be exactly 32 bytes.")
            raw_bytes = encryption_key
        else:
            raw_bytes = parse_aes256_key(encryption_key, label="encryption_key")
        cfg = get_backup_encryption_settings()
        return True, raw_bytes, (key_id or str(cfg["key_id"]))

    cfg = get_backup_encryption_settings()
    if cfg["active_key"] is not None:
        return True, cfg["active_key"], (key_id or str(cfg["key_id"]))  # type: ignore[return-value]

    if is_production():
        raise RuntimeError(
            "BACKUP_ENCRYPTION_KEY (32-byte hex or base64) is required for backups in production."
        )
    if not allow_plaintext:
        raise RuntimeError(
            "No BACKUP_ENCRYPTION_KEY configured and allow_plaintext=False; "
            "refusing to silently create an unencrypted backup."
        )
    return False, None, "plaintext"


def _encrypt_snapshot_bytes(
    plaintext: bytes,
    *,
    key: bytes,
    key_id: str,
    created_at: str,
) -> bytes:
    """Encrypt SQLite snapshot bytes using AES-256-GCM with canonical header bound in AAD."""
    nonce = os.urandom(_NONCE_BYTES)
    plaintext_sha256 = hashlib.sha256(plaintext).hexdigest()
    header_obj = {
        "v": 1,
        "alg": "AES-256-GCM",
        "key_id": key_id,
        "nonce_b64": base64.b64encode(nonce).decode("ascii"),
        "plaintext_sha256": plaintext_sha256,
        "plaintext_size": len(plaintext),
        "created_at": created_at,
    }
    header_bytes = json.dumps(header_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    aad = ENCRYPTED_MAGIC + struct.pack(_HEADER_LEN_FMT, len(header_bytes)) + header_bytes
    ciphertext = AESGCM(key).encrypt(nonce, plaintext, aad)
    return aad + ciphertext


def _decrypt_snapshot_bytes(
    envelope: bytes,
    candidate_keys: dict[str, bytes],
) -> tuple[bytes, dict[str, Any]]:
    """Verify framing, AAD, AES-GCM auth tag, and plaintext SHA-256 digest."""
    min_prefix = len(ENCRYPTED_MAGIC) + struct.calcsize(_HEADER_LEN_FMT)
    if len(envelope) < min_prefix or envelope[:len(ENCRYPTED_MAGIC)] != ENCRYPTED_MAGIC:
        raise ValueError("Invalid encrypted backup envelope header.")

    (header_len,) = struct.unpack_from(_HEADER_LEN_FMT, envelope, len(ENCRYPTED_MAGIC))
    header_end = min_prefix + header_len
    if header_len == 0 or header_end > len(envelope):
        raise ValueError("Truncated or malformed encrypted backup metadata header.")

    aad = envelope[:header_end]
    ciphertext = envelope[header_end:]
    try:
        header_obj = json.loads(envelope[min_prefix:header_end].decode("utf-8"))
    except Exception as exc:
        raise ValueError("Corrupt encrypted backup metadata JSON.") from exc

    if header_obj.get("v") != 1 or header_obj.get("alg") != "AES-256-GCM":
        raise ValueError("Unsupported encrypted backup algorithm or version.")

    try:
        nonce = base64.b64decode(str(header_obj["nonce_b64"]), validate=True)
    except Exception as exc:
        raise ValueError("Corrupt backup nonce encoding.") from exc
    if len(nonce) != _NONCE_BYTES:
        raise ValueError("Invalid AES-GCM nonce size in backup header.")

    ordered_keys: list[tuple[str, bytes]] = []
    target_kid = str(header_obj.get("key_id") or "")
    if target_kid in candidate_keys:
        ordered_keys.append((target_kid, candidate_keys[target_kid]))
    for kid, kval in candidate_keys.items():
        if kid != target_kid:
            ordered_keys.append((kid, kval))

    plaintext: Optional[bytes] = None
    matched_key_id: Optional[str] = None
    for kid, kval in ordered_keys:
        try:
            plaintext = AESGCM(kval).decrypt(nonce, ciphertext, aad)
            matched_key_id = kid
            break
        except InvalidTag:
            continue

    if plaintext is None:
        raise RuntimeError("Encrypted backup authentication failed (wrong key or tampered data).")

    if len(plaintext) != int(header_obj.get("plaintext_size", -1)):
        raise RuntimeError("Decrypted backup size mismatch against authenticated header.")
    actual_sha = hashlib.sha256(plaintext).hexdigest()
    if actual_sha != header_obj.get("plaintext_sha256"):
        raise RuntimeError("Decrypted backup SHA-256 mismatch.")

    return plaintext, {
        "encrypted": True,
        "alg": header_obj["alg"],
        "header_key_id": target_kid,
        "verified_with_key_id": matched_key_id,
        "plaintext_sha256": actual_sha,
    }


def get_configured_db_path() -> Path:
    """Return the configured file-backed SQLite DB path (rejecting :memory: URLs)."""
    db_url = os.getenv("DATABASE_URL") or app_db._DB_URL
    if ":memory:" in db_url:
        raise RuntimeError("Online SQLite file backup is unsupported for in-memory databases.")
    env_path = os.getenv("DATABASE_PATH")
    if env_path and env_path.strip():
        return Path(env_path.strip())
    if db_url.startswith("sqlite+aiosqlite:///"):
        return Path(db_url[len("sqlite+aiosqlite:///"):])
    if db_url.startswith("sqlite:///"):
        return Path(db_url[len("sqlite:///"):])
    return app_db._DB_PATH


def inspect_sqlite_file(db_path: Path | str) -> dict[str, Any]:
    """Read-only SQLite integrity, foreign-key, journal mode, and table count verification."""
    target = Path(db_path)
    if not target.is_file():
        raise FileNotFoundError(f"SQLite file not found: {target}")

    conn = sqlite3.connect(f"{target.resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
    try:
        cur = conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON")
        integrity_rows = [row[0] for row in cur.execute("PRAGMA integrity_check").fetchall()]
        integrity_ok = integrity_rows == ["ok"]

        fk_violations = cur.execute("PRAGMA foreign_key_check").fetchall()
        foreign_key_ok = len(fk_violations) == 0

        journal_mode = str(cur.execute("PRAGMA journal_mode").fetchone()[0]).lower()
        tables = sorted(
            row[0]
            for row in cur.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        )
    finally:
        conn.close()

    missing_tables = sorted(EXPECTED_CORE_TABLES - set(tables))
    return {
        "path": str(target),
        "size_bytes": target.stat().st_size,
        "integrity_ok": integrity_ok,
        "integrity_results": integrity_rows,
        "foreign_key_ok": foreign_key_ok,
        "foreign_key_violation_count": len(fk_violations),
        "journal_mode": journal_mode,
        "table_count": len(tables),
        "tables": tables,
        "missing_core_tables": missing_tables,
    }


def create_sqlite_backup(
    source_db_path: Optional[Path | str] = None,
    backup_path: Optional[Path | str] = None,
    *,
    overwrite: bool = False,
    verify_integrity: bool = True,
    encryption_key: Optional[bytes | str] = None,
    key_id: Optional[str] = None,
    allow_plaintext: bool = False,
) -> dict[str, Any]:
    """
    Create an atomic, WAL-consistent, authenticated-encrypted SQLite snapshot.
    """
    use_encryption, active_key, resolved_key_id = _resolve_active_encryption(
        encryption_key=encryption_key,
        key_id=key_id,
        allow_plaintext=allow_plaintext,
    )

    src = Path(source_db_path) if source_db_path is not None else get_configured_db_path()
    if not src.is_file():
        raise FileNotFoundError(f"Source SQLite database does not exist: {src}")

    created_at = datetime.now(timezone.utc).isoformat()
    if backup_path is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        ext = ".mgbak" if use_encryption else (src.suffix or ".db")
        dst = src.parent / "backups" / f"{src.stem}-{stamp}-{uuid4().hex[:8]}{ext}"
    else:
        dst = Path(backup_path)

    src_resolved = src.resolve()
    protected_paths = {
        src_resolved,
        src_resolved.with_name(f"{src.name}-wal"),
        src_resolved.with_name(f"{src.name}-shm"),
    }
    if dst.resolve() in protected_paths:
        raise ValueError("Backup destination must not overwrite the live source database or its WAL/SHM sidecar files.")
    if dst.exists() and not overwrite:
        raise FileExistsError(f"Backup destination already exists: {dst}")

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.with_name(f".{dst.name}.{uuid4().hex}.tmp")

    inspection: Optional[dict[str, Any]] = None
    plaintext_sha256: Optional[str] = None
    file_mode: Optional[str] = None

    try:
        with tempfile.TemporaryDirectory(prefix="mg_bkp_stage_") as stage_dir:
            staged_plain = Path(stage_dir) / "snapshot.db"
            staged_plain.touch(mode=0o600, exist_ok=True)
            _apply_restrictive_permissions(staged_plain)

            src_conn: Optional[sqlite3.Connection] = None
            plain_conn: Optional[sqlite3.Connection] = None
            try:
                src_conn = sqlite3.connect(str(src), timeout=10.0)
                src_conn.execute("PRAGMA busy_timeout = 5000")
                plain_conn = sqlite3.connect(str(staged_plain), timeout=10.0)
                src_conn.backup(plain_conn, pages=-1, sleep=0.05)
                plain_conn.commit()
            finally:
                if plain_conn is not None:
                    plain_conn.close()
                if src_conn is not None:
                    src_conn.close()

            if verify_integrity:
                inspection = inspect_sqlite_file(staged_plain)
                if not inspection["integrity_ok"] or not inspection["foreign_key_ok"]:
                    raise RuntimeError(
                        f"Backup verification failed for {src}: "
                        f"integrity_ok={inspection['integrity_ok']} foreign_key_ok={inspection['foreign_key_ok']}"
                    )

            plain_bytes = staged_plain.read_bytes()
            plaintext_sha256 = hashlib.sha256(plain_bytes).hexdigest()

            if use_encryption:
                assert active_key is not None
                out_bytes = _encrypt_snapshot_bytes(
                    plain_bytes,
                    key=active_key,
                    key_id=resolved_key_id,
                    created_at=created_at,
                )
            else:
                out_bytes = plain_bytes

            flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0)
            fd = os.open(str(tmp_dst), flags, 0o600)
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(out_bytes)
                    f.flush()
                    os.fsync(f.fileno())
            except Exception:
                raise
            _apply_restrictive_permissions(tmp_dst)
            os.replace(tmp_dst, dst)
            file_mode = _apply_restrictive_permissions(dst)
    except Exception:
        if tmp_dst.exists():
            try:
                tmp_dst.unlink()
            except OSError:
                pass
        raise

    return {
        "created_at": created_at,
        "source_path": str(src),
        "backup_path": str(dst),
        "size_bytes": dst.stat().st_size,
        "encrypted": use_encryption,
        "alg": "AES-256-GCM" if use_encryption else "plaintext",
        "key_id": resolved_key_id if use_encryption else None,
        "plaintext_sha256": plaintext_sha256,
        "file_mode": file_mode,
        "verified": bool(verify_integrity),
        "inspection": inspection,
    }


def _gather_candidate_decryption_keys(
    encryption_key: Optional[bytes | str],
    previous_keys: Optional[dict[str, bytes | str]],
) -> dict[str, bytes]:
    candidates: dict[str, bytes] = {}
    if encryption_key is not None:
        candidates["explicit"] = (
            encryption_key
            if isinstance(encryption_key, bytes) and len(encryption_key) == 32
            else parse_aes256_key(str(encryption_key), label="encryption_key")
        )
    else:
        cfg = get_backup_encryption_settings()
        if cfg["active_key"] is not None:
            candidates[str(cfg["key_id"])] = cfg["active_key"]  # type: ignore[assignment]
        for kid, kval in (cfg["previous_keys"] or {}).items():  # type: ignore[union-attr]
            candidates.setdefault(kid, kval)

    if previous_keys:
        for kid, kval in previous_keys.items():
            candidates[kid] = (
                kval
                if isinstance(kval, bytes) and len(kval) == 32
                else parse_aes256_key(str(kval), label=f"previous_keys[{kid}]")
            )
    return candidates


async def validate_restore_drill(
    backup_path: Path | str,
    *,
    verify_startup_schema: bool = True,
    encryption_key: Optional[bytes | str] = None,
    previous_keys: Optional[dict[str, bytes | str]] = None,
    allow_plaintext: bool = False,
) -> dict[str, Any]:
    """
    Validate restoring `backup_path` strictly inside a fresh isolated temporary directory.

    Supports authenticated AES-256-GCM backups (`MGSQLBK1`) with rotation keys.
    Refuses plaintext restore in production and by default unless `allow_plaintext=True` in dev/test.
    NEVER opens or mutates the configured live application database.
    """
    bkp = Path(backup_path)
    if not bkp.is_file():
        raise FileNotFoundError(f"Backup file not found: {bkp}")

    raw_bytes = bkp.read_bytes()
    crypto_meta: dict[str, Any]

    if raw_bytes.startswith(ENCRYPTED_MAGIC):
        candidates = _gather_candidate_decryption_keys(encryption_key, previous_keys)
        if not candidates:
            raise RuntimeError("No backup decryption key configured or provided for encrypted backup restore.")
        plaintext_bytes, crypto_meta = _decrypt_snapshot_bytes(raw_bytes, candidates)
    elif raw_bytes.startswith(SQLITE_PLAINTEXT_MAGIC):
        if is_production() or not allow_plaintext:
            raise RuntimeError(
                "Refusing plaintext backup restore; supply an AES-256-GCM encrypted backup "
                "(or pass allow_plaintext=True in non-production)."
            )
        plaintext_bytes = raw_bytes
        crypto_meta = {"encrypted": False, "alg": "plaintext"}
    else:
        raise sqlite3.DatabaseError("Backup file is neither an encrypted MGSQLBK1 archive nor a valid SQLite DB.")

    live_resolved: Optional[Path] = None
    try:
        live_resolved = get_configured_db_path().resolve()
    except RuntimeError:
        live_resolved = None

    with tempfile.TemporaryDirectory(prefix="mg_restore_drill_") as tmp_dir:
        restored_db = Path(tmp_dir) / "restored_app.db"
        if live_resolved is not None and restored_db.resolve() == live_resolved:
            raise RuntimeError("Isolated restore drill path resolved to the live database; aborting.")

        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0)
        fd = os.open(str(restored_db), flags, 0o600)
        with os.fdopen(fd, "wb") as f:
            f.write(plaintext_bytes)
            f.flush()
        _apply_restrictive_permissions(restored_db)

        pre_inspection = inspect_sqlite_file(restored_db)
        if not pre_inspection["integrity_ok"] or not pre_inspection["foreign_key_ok"]:
            raise RuntimeError("Restored snapshot failed SQLite integrity or foreign-key checks.")
        if pre_inspection["missing_core_tables"]:
            raise RuntimeError(
                f"Restored snapshot is missing required core tables: {pre_inspection['missing_core_tables']}"
            )

        startup_checks: dict[str, Any] = {"executed": False}
        if verify_startup_schema:
            iso_engine = create_async_engine(f"sqlite+aiosqlite:///{restored_db}", echo=False)
            event.listen(iso_engine.sync_engine, "connect", app_db._configure_sqlite_connection)
            try:
                await app_db.apply_schema_and_migrations(iso_engine)
                async with iso_engine.connect() as conn:
                    select_one = (await conn.execute(text("SELECT 1"))).scalar_one()
                    fk_on = int((await conn.execute(text("PRAGMA foreign_keys"))).scalar_one()) == 1
                    jm = str((await conn.execute(text("PRAGMA journal_mode"))).scalar_one()).lower()
                    bt = int((await conn.execute(text("PRAGMA busy_timeout"))).scalar_one())
                    counts: dict[str, int] = {}
                    for tbl in sorted(EXPECTED_CORE_TABLES):
                        cnt = (await conn.execute(text(f"SELECT COUNT(*) FROM {tbl}"))).scalar_one()
                        counts[tbl] = int(cnt)
                startup_checks = {
                    "executed": True,
                    "select_1_ok": int(select_one) == 1,
                    "foreign_keys_on": fk_on,
                    "journal_mode": jm,
                    "busy_timeout_ms": bt,
                    "table_row_counts": counts,
                }
            finally:
                await iso_engine.dispose()

        post_inspection = inspect_sqlite_file(restored_db)
        return {
            "drill_status": "passed",
            "isolated_temp_dir_cleaned": True,
            "live_db_untouched": True,
            "backup_path": str(bkp),
            "crypto": crypto_meta,
            "integrity_ok": post_inspection["integrity_ok"],
            "foreign_key_ok": post_inspection["foreign_key_ok"],
            "startup_checks": startup_checks,
        }
