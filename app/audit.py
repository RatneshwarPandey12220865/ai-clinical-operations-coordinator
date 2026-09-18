"""Append-only, tamper-evident audit logger.

Each entry stores the SHA-256 of the previous entry, forming a hash chain.
`verify_chain` detects any edited, deleted or reordered row.
"""
import hashlib
import json
import threading

from fastapi import Request
from sqlalchemy.orm import Session

from app.models import AuditLog, User

GENESIS_HASH = "0" * 64
_lock = threading.Lock()


def _compute_hash(entry: AuditLog) -> str:
    body = {
        # Normalise to naive UTC: some backends (SQLite) drop tzinfo on read.
        "timestamp": entry.timestamp.replace(tzinfo=None).isoformat() if entry.timestamp else None,
        "user_id": entry.user_id,
        "username": entry.username,
        "action": entry.action,
        "resource_type": entry.resource_type,
        "resource_id": entry.resource_id,
        "outcome": entry.outcome,
        "details": entry.details,
        "prev_hash": entry.prev_hash,
    }
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode()).hexdigest()


def log_event(
    db: Session,
    user: User | None,
    action: str,
    resource_type: str | None = None,
    resource_id: object | None = None,
    details: dict | None = None,
    outcome: str = "success",
    request: Request | None = None,
    username: str | None = None,
) -> AuditLog:
    from app.models import utcnow

    with _lock:
        last = db.query(AuditLog).order_by(AuditLog.id.desc()).first()
        entry = AuditLog(
            timestamp=utcnow().replace(microsecond=0),
            user_id=user.id if user else None,
            username=user.username if user else username,
            action=action,
            resource_type=resource_type,
            resource_id=str(resource_id) if resource_id is not None else None,
            outcome=outcome,
            details=details or {},
            ip_address=request.client.host if request and request.client else None,
            prev_hash=last.entry_hash if last else GENESIS_HASH,
        )
        entry.entry_hash = _compute_hash(entry)
        db.add(entry)
        db.commit()
    return entry


def verify_chain(db: Session) -> dict:
    prev = GENESIS_HASH
    count = 0
    for entry in db.query(AuditLog).order_by(AuditLog.id).yield_per(500):
        if entry.prev_hash != prev or _compute_hash(entry) != entry.entry_hash:
            return {"valid": False, "entries_checked": count, "first_invalid_id": entry.id}
        prev = entry.entry_hash
        count += 1
    return {"valid": True, "entries_checked": count, "first_invalid_id": None}
