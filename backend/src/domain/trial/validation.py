"""Identifier, timestamp and unblinding-outcome validation helpers."""

import re
from datetime import datetime, timezone

ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,48}$")
MAX_BURR_RECORD = 500


def check_id(kind: str, value) -> str:
    if not isinstance(value, str) or not ID_PATTERN.fullmatch(value):
        raise ValueError(f"{kind} must match {ID_PATTERN.pattern!r}.")
    return value


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def parse_time(value) -> datetime:
    """Parse an ISO-8601 string; naive timestamps are rejected to avoid ambiguity."""
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        parsed = datetime.fromisoformat(value)
    else:
        raise ValueError("Timestamps must be ISO-8601 strings or timezone-aware datetimes.")
    if parsed.tzinfo is None:
        raise ValueError("Naive timestamps are not allowed; include an explicit timezone.")
    return parsed.astimezone(timezone.utc)


def check_outcome(data: dict) -> dict:
    if not isinstance(data, dict):
        raise ValueError("Outcome must be an object.")
    allowed = {"reed_id", "hours", "burr_found", "burr_record"}
    extra = set(data) - allowed
    if extra:
        raise ValueError(f"Unexpected outcome fields: {sorted(extra)}.")
    hours = data.get("hours")
    if not isinstance(hours, (int, float)) or isinstance(hours, bool):
        raise ValueError("Outcome hours must be a number.")
    hours = float(hours)
    if hours <= 0 or hours != hours or hours in (float("inf"), float("-inf")):
        raise ValueError("Outcome hours must be a finite positive number.")
    event = data.get("burr_found")
    if not isinstance(event, int) or isinstance(event, bool) or event not in (0, 1):
        raise ValueError("burr_found must be the integer 0 or 1.")
    record = data.get("burr_record")
    if record is not None:
        if not isinstance(record, str) or not record or len(record) > MAX_BURR_RECORD:
            raise ValueError(f"burr_record must be a non-empty string of at most {MAX_BURR_RECORD} chars.")
    return {"hours": hours, "burr_found": event, "burr_record": record}
