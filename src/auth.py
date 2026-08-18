"""Simple username/password authentication for the Streamlit dashboard.

Users are stored locally in a JSON file (``users.json`` in the project root)
with salted-hash passwords. This is intentionally lightweight and meant for
an internship-style demo: it proves the sign-up/login flow works end to end,
but it is not a production authentication system (no password reset, no
session expiry, no rate limiting). The README/report "Limitations" and
"What would you add for a real company?" sections already note that a real
deployment would need proper authentication, e.g. a managed auth provider or
a database-backed user table with hashing via a library such as ``bcrypt``.
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
from pathlib import Path

USERS_FILE = Path(__file__).resolve().parent.parent / "users.json"

_USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_]{3,20}$")


def _hash_password(password: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}{password}".encode("utf-8")).hexdigest()


def _load_users() -> dict:
    if not USERS_FILE.exists():
        return {}
    try:
        return json.loads(USERS_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _save_users(users: dict) -> None:
    USERS_FILE.write_text(json.dumps(users, indent=2), encoding="utf-8")


def sign_up(username: str, password: str, confirm_password: str) -> tuple[bool, str]:
    """Create a new local account. Returns (success, message)."""
    username = (username or "").strip()

    if not _USERNAME_PATTERN.match(username):
        return False, "Username must be 3-20 characters: letters, numbers or underscore only."
    if len(password) < 6:
        return False, "Password must be at least 6 characters long."
    if password != confirm_password:
        return False, "Passwords do not match."

    users = _load_users()
    key = username.lower()
    if key in users:
        return False, "That username is already taken."

    salt = secrets.token_hex(8)
    users[key] = {
        "display_name": username,
        "salt": salt,
        "password_hash": _hash_password(password, salt),
    }
    _save_users(users)
    return True, "Account created successfully. You can now log in."


def log_in(username: str, password: str) -> tuple[bool, str]:
    """Verify credentials. Returns (success, display_name_or_error_message)."""
    users = _load_users()
    record = users.get((username or "").strip().lower())

    if record is None:
        return False, "Incorrect username or password."

    expected_hash = _hash_password(password, record["salt"])
    if not secrets.compare_digest(expected_hash, record["password_hash"]):
        return False, "Incorrect username or password."

    return True, record["display_name"]