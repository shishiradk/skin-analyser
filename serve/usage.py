"""
Daily scan counts for the admin page: how many, from where, and how they ended.

Counts only. Nothing here can lead back to a person: no scan or subject id, address, photo, score
or answer is written, only "this day, this source, this outcome: n". Counting never stops a scan.
"""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional, Tuple

from serve import accounts

log = logging.getLogger("skin.usage")

NEPAL = timezone(timedelta(hours=5, minutes=45))     # a day on the admin page starts at midnight there
SOURCES = ("app", "web", "other")
OUTCOMES = ("ok", "poor_photo", "no_face", "error", "busy")
KEEP_DAYS = 400

_lock = threading.Lock()
_open: Dict[str, Tuple[str, float]] = {}             # scan id -> (source, start), until it ends


def source_of(user_agent: Optional[str]) -> str:
    """The phone app sends Dart's own agent, browsers send Mozilla. A rough label, easy to fake."""
    agent = user_agent or ""
    return "app" if agent.startswith("Dart/") else "web" if agent.startswith("Mozilla/") else "other"


def started(scan_id: str, user_agent: Optional[str]) -> None:
    with _lock:
        _open[scan_id] = (source_of(user_agent), time.time())


def finished(scan_id: str, result: Dict[str, Any]) -> None:
    quality = result.get("image_quality") or {}
    _end(scan_id, "no_face" if not result.get("face_detected") else
         "poor_photo" if quality.get("usable") is False else "ok")


def failed(scan_id: str) -> None:
    _end(scan_id, "error")


def refused(scan_id: str) -> None:
    """The queue was full."""
    _end(scan_id, "busy")


def _end(scan_id: str, outcome: str) -> None:
    with _lock:
        entry = _open.pop(scan_id, None)
    if entry is None:                                # already counted, or not started here
        return
    source, start = entry
    try:
        _add(source, outcome, time.time() - start)
    except Exception:
        log.exception("A scan could not be counted")


def _today(now: Optional[float] = None) -> datetime:
    return datetime.fromtimestamp(time.time() if now is None else now, NEPAL)


def _table(db) -> None:
    db.execute("""CREATE TABLE IF NOT EXISTS daily_usage (
        day TEXT NOT NULL, source TEXT NOT NULL, outcome TEXT NOT NULL,
        scans INTEGER NOT NULL, seconds REAL NOT NULL, PRIMARY KEY (day, source, outcome))""")


def _add(source: str, outcome: str, seconds: float) -> None:
    today = _today()
    with accounts.connection() as db:
        _table(db)
        db.execute("""INSERT INTO daily_usage VALUES (?,?,?,1,?) ON CONFLICT(day, source, outcome)
                      DO UPDATE SET scans = scans + 1, seconds = seconds + excluded.seconds""",
                   (today.date().isoformat(), source, outcome, seconds))
        db.execute("DELETE FROM daily_usage WHERE day < ?",
                   ((today - timedelta(days=KEEP_DAYS)).date().isoformat(),))


def summary(days: int = 30, now: Optional[float] = None) -> Dict[str, Any]:
    """One entry per day, oldest first and with empty days as 0, plus totals for 7 and `days` days."""
    today = _today(now)
    names = [(today - timedelta(days=n)).date().isoformat() for n in reversed(range(days))]
    table = {day: {k: 0 for k in ("total", *SOURCES, *OUTCOMES)} | {"seconds": 0.0} for day in names}
    with accounts.connection() as db:
        _table(db)
        rows = db.execute("SELECT * FROM daily_usage WHERE day BETWEEN ? AND ?",
                          (names[0], names[-1])).fetchall()
    for row in rows:
        day = table[row["day"]]
        for key in ("total", row["source"], row["outcome"]):
            day[key] += row["scans"]
        if row["outcome"] != "busy":                 # a refused scan took no time
            day["seconds"] += row["seconds"]
    return {"days": [{"day": d, **{k: v for k, v in table[d].items() if k != "seconds"}} for d in names],
            "last_7": _totals([table[d] for d in names[-7:]]),
            f"last_{days}": _totals(list(table.values())),
            "timezone": "Nepal time"}


def _totals(days: list) -> Dict[str, Any]:
    out = {k: sum(d[k] for d in days) for k in ("total", *SOURCES, *OUTCOMES)}
    done = out["total"] - out["busy"]
    out["avg_seconds"] = round(sum(d["seconds"] for d in days) / done, 1) if done else None
    return out
