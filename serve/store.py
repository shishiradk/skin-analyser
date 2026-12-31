"""
Async scan jobs + per-subject history.

WHY
The v1 API is one blocking request: upload, wait 7-10s (or ~60s through a cold start), get JSON.
Every documented commercial skin API instead splits this — Haut.AI's flow is
`POST .../upload/` -> `POST .../compute/` (returns no body) -> poll `GET .../results/`, with a
`subject` object that accumulates results over time. Polling is what makes a slow model tolerable
on a phone, and the subject is what turns a one-shot demo into progress tracking.

This module provides both, sized honestly for a free single-replica CPU Space:

  JOBS      in-process dict. There is exactly one uvicorn worker, so a dict is sufficient and a
            queue would be theatre. Jobs are capped and evicted oldest-first.
  HISTORY   SQLite on the container filesystem.

TWO THINGS THIS DELIBERATELY DOES NOT DO
  1. It never stores the image. Only the derived scores are persisted. A face photo is biometric
     data - under Illinois BIPA a "scan of face geometry" is covered regardless of whether you
     identify anyone - so the cheapest correct answer is to not retain the pixels at all. History
     works fine without them, and the consent story stays simple: analysed in memory, discarded.
  2. It does not pretend to be durable. The free Space has an EPHEMERAL filesystem: it is wiped on
     rebuild and on wake-from-sleep. `storage_is_ephemeral` is reported in the API so a client is
     never misled into treating this as a real user database. Point DB_PATH at a mounted volume
     (or swap in Postgres) and the same code becomes durable with no interface change.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from typing import Any, Dict, List, Optional

from serve import config

DB_PATH = config.DB_PATH
MAX_JOBS = 256                 # in-memory cap; oldest evicted first
JOB_TTL_SECONDS = 60 * 30      # a finished job stays fetchable for 30 min

_lock = threading.Lock()
_jobs: Dict[str, Dict[str, Any]] = {}


# --------------------------------------------------------------------------- jobs
def create_job(subject_id: Optional[str] = None, tags: Optional[List[str]] = None,
               account_id: Optional[str] = None, skin_answers: Optional[Dict[str, str]] = None) -> str:
    jid = uuid.uuid4().hex
    with _lock:
        _evict_locked()
        _jobs[jid] = {
            "scan_id": jid,
            "subject_id": subject_id,
            "account_id": account_id,
            # skin-diary tags from serve/progress.DIARY_TAGS (fixed vocabulary, no free text)
            "tags": list(tags or []),
            # the person's own answers (serve/skin_quiz.py): used for the routine, never persisted
            "skin_answers": skin_answers,
            "status": "pending",
            "created_at": time.time(),
            "finished_at": None,
            "result": None,
            "error": None,
        }
    return jid


def erase_account_jobs(account_id: str) -> None:
    with _lock:
        for jid in [key for key, value in _jobs.items() if value.get('account_id') == account_id]:
            _jobs.pop(jid, None)


def claim_account_job(jid: str, account_id: str) -> bool:
    with _lock:
        job = _jobs.get(jid)
        if not job or job.get('account_id') not in (None, account_id):
            return False
        job['account_id'] = account_id
        return True


def drop_expired_jobs() -> None:
    """Runs every minute (serve/api.py), so a finished scan leaves memory on time even when no new
    scan comes in."""
    with _lock:
        _drop_expired_locked()


def _drop_expired_locked() -> None:
    now = time.time()
    for jid in [k for k, v in _jobs.items()
                if v["finished_at"] and now - v["finished_at"] > JOB_TTL_SECONDS]:
        _jobs.pop(jid, None)


def _evict_locked() -> None:
    """Drop expired jobs, then the oldest if still over cap. Caller holds the lock."""
    _drop_expired_locked()
    while len(_jobs) >= MAX_JOBS:
        oldest = min(_jobs, key=lambda k: _jobs[k]["created_at"])
        _jobs.pop(oldest, None)


def finish_job(jid: str, result: Dict[str, Any], raw: Optional[Dict[str, Any]] = None) -> None:
    """`result` is the v2 normalised envelope (what history persists); `raw` is the analyzer's
    own output, kept so the v1 endpoint can return it unchanged from the same queue."""
    with _lock:
        j = _jobs.get(jid)
        if not j:
            return
        # Publish readiness only after persistence finishes. Use the same lock as
        # deletion so an in-flight completion cannot recreate erased history.
        if j.get("subject_id"):
            try:
                _persist(j["subject_id"], jid, result, j.get("tags"))
            except Exception as e:  # history is best-effort, never fatal
                j["history_error"] = f"{type(e).__name__}: {e}"
        j.update(status="ready", result=result, raw=raw, finished_at=time.time())



def fail_job(jid: str, error: str) -> None:
    with _lock:
        j = _jobs.get(jid)
        if j:
            j.update(status="failed", error=error, finished_at=time.time())


def get_job(jid: str) -> Optional[Dict[str, Any]]:
    with _lock:
        j = _jobs.get(jid)
        if j and j.get("finished_at") and time.time() - j["finished_at"] > JOB_TTL_SECONDS:
            _jobs.pop(jid, None)
            return None
        return dict(j) if j else None


def pop_job(jid: str) -> Optional[Dict[str, Any]]:
    """Remove and return. The v1 synchronous path uses this: once the response is sent there
    is nothing to poll, so keeping the job would only crowd out v2 jobs under MAX_JOBS."""
    with _lock:
        return _jobs.pop(jid, None)


# --------------------------------------------------------------------------- history
def _conn() -> sqlite3.Connection:
    c = sqlite3.connect(DB_PATH, timeout=5)
    c.execute("""CREATE TABLE IF NOT EXISTS scans (
                   scan_id    TEXT PRIMARY KEY,
                   subject_id TEXT NOT NULL,
                   created_at REAL NOT NULL,
                   summary    TEXT NOT NULL)""")
    c.execute("CREATE INDEX IF NOT EXISTS idx_subject ON scans(subject_id, created_at DESC)")
    return c


def _summary(result: Dict[str, Any]) -> Dict[str, Any]:
    """Persist only what a trend line needs. No image, no probability vectors, no masks."""
    out: Dict[str, Any] = {
        "face_detected": result.get("face_detected"),
        "quality_score": (result.get("image_quality") or {}).get("score"),
        "quality_usable": (result.get("image_quality") or {}).get("usable"),
        "metrics": {},
    }
    for m in result.get("metrics") or []:
        mid = m.get("id")
        if m.get("type") == "severity":
            out["metrics"][mid] = {"score": m.get("score"), "grade": m.get("grade")}
        elif m.get("type") == "classification":
            out["metrics"][mid] = {"label": m.get("label"), "confidence": m.get("confidence")}
        elif m.get("type") == "scalar":
            out["metrics"][mid] = {"value": m.get("value"), "unit": m.get("unit")}
        elif m.get("type") == "beta":
            out["metrics"][mid] = {"value": m.get("value"), "unit": m.get("unit"), "beta": True}
        elif m.get("type") == "region":
            out["metrics"][mid] = {"t_zone_percent_of_face": m.get("t_zone_percent_of_face")}
        if m.get("reader") and mid in out["metrics"]:      # which scoring made it; trends compare like with like
            out["metrics"][mid]["reader"] = m["reader"]
    return out


def _persist(subject_id: str, scan_id: str, result: Dict[str, Any],
             tags: Optional[List[str]] = None) -> None:
    summary = _summary(result)
    if tags:
        summary["tags"] = list(tags)
    with _conn() as c:
        c.execute("INSERT OR REPLACE INTO scans VALUES (?,?,?,?)",
                  (scan_id, subject_id, time.time(), json.dumps(summary)))


def subject_history(subject_id: str, limit: int = 50) -> List[Dict[str, Any]]:
    try:
        with _conn() as c:
            rows = c.execute(
                "SELECT scan_id, created_at, summary FROM scans "
                "WHERE subject_id=? ORDER BY created_at DESC LIMIT ?",
                (subject_id, max(1, min(limit, 200)))).fetchall()
    except Exception:
        return []
    out = []
    for scan_id, created_at, summary in rows:
        try:
            s = json.loads(summary)
        except Exception:
            s = {}
        out.append({"scan_id": scan_id, "created_at": created_at, **s})
    return out


def export_subject(subject_id: str) -> List[Dict[str, Any]]:
    """Everything held for one subject, no limit. This IS the complete record - there are no
    images, no raw probabilities, nothing else anywhere. Serves data-access requests."""
    try:
        with _conn() as c:
            rows = c.execute("SELECT scan_id, created_at, summary FROM scans "
                             "WHERE subject_id=? ORDER BY created_at ASC", (subject_id,)).fetchall()
    except Exception:
        return []
    out = []
    for scan_id, created_at, summary in rows:
        try:
            s = json.loads(summary)
        except Exception:
            s = {}
        out.append({"scan_id": scan_id, "created_at": created_at, **s})
    return out


def delete_subject(subject_id: str) -> int:
    """Erase every stored row for a subject. Returns rows deleted. Both app stores require an
    in-app way to delete user data; this is the server half of it. Also evicts any of the
    subject's jobs still sitting in memory so a poll after deletion cannot resurrect a score."""
    n = 0
    with _lock:
        with _conn() as c:
            n = c.execute("DELETE FROM scans WHERE subject_id=?", (subject_id,)).rowcount
        for jid in [k for k, v in _jobs.items() if v.get("subject_id") == subject_id]:
            _jobs.pop(jid, None)
    return int(n or 0)



def prune_history(retention_days: int = config.HISTORY_RETENTION_DAYS) -> int:
    """Delete rows older than the retention period. Returns rows deleted. 0 days = keep all."""
    if retention_days <= 0:
        return 0
    cutoff = time.time() - retention_days * 86400
    try:
        with _conn() as c:
            return int(c.execute("DELETE FROM scans WHERE created_at < ?", (cutoff,)).rowcount or 0)
    except Exception:
        return 0


def _is_ephemeral_path(path: str) -> bool:
    p = path.replace("\\", "/").lower()
    return p.startswith("/tmp/") or "/temp/" in p or p == ":memory:"  # nosec B108: classifies a path, never opens it


def storage_info() -> Dict[str, Any]:
    ephemeral = _is_ephemeral_path(DB_PATH)
    try:
        with _conn() as c:
            rows = int(c.execute("SELECT COUNT(*) FROM scans").fetchone()[0])
    except Exception:
        rows = -1
    return {
        "backend": "sqlite",
        "path": DB_PATH,
        "rows": rows,
        "storage_is_ephemeral": ephemeral,
        "retention_days": config.HISTORY_RETENTION_DAYS,
        "note": ("History lives under a temp directory and is wiped on restart. Point "
                 "SCAN_DB_PATH at a mounted volume for a durable store." if ephemeral else
                 f"Durable. Scores older than {config.HISTORY_RETENTION_DAYS} days are pruned."
                 ) + " Images are NEVER stored - only derived scores.",
    }
