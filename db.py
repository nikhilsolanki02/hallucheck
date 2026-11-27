"""
Database + authentication layer for HalluCheck.

- Works with SQLite (default, zero setup) and PostgreSQL (set DATABASE_URL) via SQLAlchemy.
- Passwords are stored as salted PBKDF2-SHA256 hashes (never plain text).
- Brute-force protection: 5 wrong passwords -> account locked for 5 minutes.
- First registered user automatically becomes the admin.
"""
import hashlib
import hmac
import json
import os
import re
import secrets
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
from sqlalchemy import (Column, DateTime, Float, ForeignKey, Integer, MetaData, String, Table, Text,
                        create_engine, delete, func, insert, select, update)

PBKDF2_ROUNDS = 200_000
MAX_FAILED = 5
LOCK_MINUTES = 5

metadata = MetaData()

users = Table(
    "users", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("username", String(40), unique=True, nullable=False),
    Column("email", String(120), unique=True, nullable=False),
    Column("password_hash", String(300), nullable=False),
    Column("role", String(10), nullable=False, default="user"),
    Column("created_at", DateTime, nullable=False),
    Column("last_login", DateTime),
    Column("failed_attempts", Integer, nullable=False, default=0),
    Column("locked_until", DateTime),
)

checks = Table(
    "checks", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("user_id", Integer, ForeignKey("users.id"), nullable=False, index=True),
    Column("created_at", DateTime, nullable=False, index=True),
    Column("claim", Text, nullable=False),
    Column("used_claim", Text),
    Column("verdict", String(20), nullable=False),
    Column("score", Float, default=0.0),
    Column("source", String(300)),
    Column("evidence", Text),
    Column("probs", Text),
    Column("note", Text),
    Column("model", String(120)),
    Column("seconds", Float),
)

_engine = None


def _now():
    return datetime.now(timezone.utc).replace(tzinfo=None)  # naive UTC


def get_engine(url=None):
    """Create the engine once. Priority: argument > env DATABASE_URL > local SQLite file."""
    global _engine
    if _engine is not None:
        return _engine
    url = url or os.environ.get("DATABASE_URL") or f"sqlite:///{Path(__file__).with_name('hallucheck.db')}"
    if url.startswith("postgres://"):  # old style used by some providers
        url = url.replace("postgres://", "postgresql+psycopg2://", 1)
    elif url.startswith("postgresql://"):
        url = url.replace("postgresql://", "postgresql+psycopg2://", 1)
    kwargs = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    _engine = create_engine(url, **kwargs)
    metadata.create_all(_engine)
    return _engine


def backend_name():
    return get_engine().dialect.name


# --------------------------------------------------------------------
# Passwords
# --------------------------------------------------------------------
def hash_password(password):
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ROUNDS)
    return f"pbkdf2_sha256${PBKDF2_ROUNDS}${salt.hex()}${digest.hex()}"


def verify_password(password, stored):
    try:
        _, rounds, salt_hex, digest_hex = stored.split("$")
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(rounds))
        return hmac.compare_digest(digest.hex(), digest_hex)
    except Exception:
        return False


# --------------------------------------------------------------------
# Users
# --------------------------------------------------------------------
def validate_signup(username, email, password, confirm):
    if not re.fullmatch(r"[A-Za-z0-9_]{3,30}", username or ""):
        return "Username must be 3-30 characters: letters, numbers or underscore."
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email or "") or len(email) > 120:
        return "Please enter a valid email address."
    if len(password or "") < 8:
        return "Password must be at least 8 characters."
    if password != confirm:
        return "Passwords do not match."
    return None


def create_user(username, email, password):
    """Returns (ok, message). The very first user becomes admin."""
    engine = get_engine()
    username, email = username.strip(), email.strip().lower()
    with engine.begin() as conn:
        taken = conn.execute(select(users.c.id).where(
            (func.lower(users.c.username) == username.lower()) | (users.c.email == email))).first()
        if taken:
            return False, "That username or email is already registered."
        is_first = conn.execute(select(func.count()).select_from(users)).scalar() == 0
        conn.execute(insert(users).values(
            username=username, email=email, password_hash=hash_password(password),
            role="admin" if is_first else "user", created_at=_now(), failed_attempts=0))
    return True, "Admin account created!" if is_first else "Account created! Please log in."


def authenticate(identifier, password):
    """identifier = username or email. Returns (user_dict | None, message)."""
    engine = get_engine()
    ident = (identifier or "").strip().lower()
    with engine.begin() as conn:
        row = conn.execute(select(users).where(
            (func.lower(users.c.username) == ident) | (users.c.email == ident))).mappings().first()
        if row is None:
            hash_password(password or "x")  # keep timing similar for unknown users
            return None, "Wrong username/email or password."
        now = _now()
        if row["locked_until"] and row["locked_until"] > now:
            mins = int((row["locked_until"] - now).total_seconds() // 60) + 1
            return None, f"Too many wrong attempts. Try again in about {mins} minute(s)."
        if not verify_password(password or "", row["password_hash"]):
            fails = (row["failed_attempts"] or 0) + 1
            values = {"failed_attempts": fails}
            if fails >= MAX_FAILED:
                values.update(failed_attempts=0, locked_until=now + timedelta(minutes=LOCK_MINUTES))
            conn.execute(update(users).where(users.c.id == row["id"]).values(**values))
            return None, "Wrong username/email or password."
        conn.execute(update(users).where(users.c.id == row["id"]).values(
            failed_attempts=0, locked_until=None, last_login=now))
        return {"id": row["id"], "username": row["username"], "email": row["email"], "role": row["role"]}, "OK"


# --------------------------------------------------------------------
# Checks (history)
# --------------------------------------------------------------------
def add_checks(user_id, results, elapsed, model):
    now, per = _now(), round(elapsed / max(len(results), 1), 2)
    rows = [{
        "user_id": user_id, "created_at": now, "claim": r["claim"], "used_claim": r.get("used_claim"),
        "verdict": r["verdict"], "score": round(r.get("confidence", 0.0) * 100, 1),
        "source": r.get("source", ""), "evidence": r.get("evidence", ""),
        "probs": json.dumps(r.get("probs")) if r.get("probs") else None,
        "note": r.get("note", ""), "model": model, "seconds": per,
    } for r in results]
    if rows:
        with get_engine().begin() as conn:
            conn.execute(insert(checks), rows)


def user_checks(user_id, limit=1000):
    query = select(checks).where(checks.c.user_id == user_id).order_by(checks.c.created_at.desc(),
                                                                       checks.c.id.desc()).limit(limit)
    return pd.read_sql(query, get_engine())


def clear_user_checks(user_id):
    with get_engine().begin() as conn:
        conn.execute(delete(checks).where(checks.c.user_id == user_id))


# --------------------------------------------------------------------
# Admin analytics
# --------------------------------------------------------------------
def admin_users_table():
    """One row per user with activity numbers."""
    stmt = (select(users.c.id, users.c.username, users.c.email, users.c.role, users.c.created_at,
                   users.c.last_login,
                   func.count(checks.c.id).label("checks"),
                   func.max(checks.c.created_at).label("last_check"))
            .select_from(users.outerjoin(checks, checks.c.user_id == users.c.id))
            .group_by(users.c.id).order_by(users.c.created_at.desc()))
    return pd.read_sql(stmt, get_engine())


def admin_recent_activity(limit=100):
    stmt = (select(checks.c.created_at, users.c.username, checks.c.claim, checks.c.verdict, checks.c.score,
                   checks.c.model)
            .select_from(checks.join(users, users.c.id == checks.c.user_id))
            .order_by(checks.c.created_at.desc()).limit(limit))
    return pd.read_sql(stmt, get_engine())


def admin_all_checks():
    stmt = (select(checks.c.created_at, users.c.username, checks.c.claim, checks.c.verdict, checks.c.score,
                   checks.c.source, checks.c.model)
            .select_from(checks.join(users, users.c.id == checks.c.user_id))
            .order_by(checks.c.created_at.desc()))
    return pd.read_sql(stmt, get_engine())


def delete_user(user_id):
    """Admin action: remove a user and all of their checks."""
    with get_engine().begin() as conn:
        conn.execute(delete(checks).where(checks.c.user_id == user_id))
        conn.execute(delete(users).where(users.c.id == user_id))
