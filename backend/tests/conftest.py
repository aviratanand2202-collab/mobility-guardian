"""Pytest session configuration ensuring test database isolation from live development database."""
import os
from pathlib import Path

# Set test database path before app.db module is imported anywhere in the test session
_BACKEND_DATA_DIR = Path(__file__).resolve().parent.parent / "app" / "data"
_TEST_DB_PATH = _BACKEND_DATA_DIR / "test_app.db"

os.environ["DATABASE_PATH"] = str(_TEST_DB_PATH)
os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///{_TEST_DB_PATH}"
# Explicitly configure test mode for existing unit/integration suites while production defaults fail closed.
os.environ.setdefault("APP_ENV", "test")
os.environ.setdefault("ALLOW_UNAUTHENTICATED_DEV", "true")
os.environ.setdefault("ENABLE_DEV_SIMULATION", "true")

import sys
import pytest

_BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from app.services.rate_limiter import reset_rate_limiters


@pytest.fixture(autouse=True)
def _reset_rate_limiters_per_test():
    """Ensure in-process rate limiter buckets do not leak across independent pytest cases."""
    reset_rate_limiters()
    yield
    reset_rate_limiters()
