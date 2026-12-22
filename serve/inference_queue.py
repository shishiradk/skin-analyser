"""
Single-worker inference queue with queue position and ETA.

WHY
On a CPU box torch already uses every core for ONE inference. Running two requests
"concurrently" just splits the cores between them: both take twice as long and throughput is
unchanged. Measured against the free Space with 8 simultaneous uploads: nobody finished
faster than 8 s, the median waited 36 s, the last 48 s - and every one of them saw a spinner
the whole time.

Strict FIFO fixes the part that matters. Throughput is the same, but the FIRST person now
gets their result in ~5 s instead of ~40, and everyone else can be told exactly where they
stand. A phone showing "3 ahead of you, about 15 s" is a busy app. A phone showing a spinner
for 48 s is a broken one, and the user re-taps, which makes it worse for everyone.

WHAT IT DOES
  submit(scan_id, image) -> position    enqueue; returns how many jobs run before this one
  status(scan_id)        -> dict        {ahead, eta_seconds, running} while the job waits
  wait(scan_id, timeout) -> bool        block until done (the v1 synchronous path)
  stats()                -> dict        pending count and the rolling average latency

Completion is reported through the callbacks passed at construction (serve.store.finish_job /
fail_job), so the queue never knows about HTTP and store never knows about threads.

ETA is (jobs ahead + 1) x the rolling mean of the last 20 inferences, i.e. it includes the
caller's own inference. It is an estimate: the first requests after startup use a
conservative default until real timings exist.

MAX_INFLIGHT defaults to 1 and is the right value for any CPU host. On a GPU host set
INFERENCE_WORKERS=2 to overlap the CPU-side decode/crop of one request with the GPU work of
another; the queue stays FIFO either way.
"""
from __future__ import annotations

import collections
import os
import logging
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional

import numpy as np

MAX_INFLIGHT = max(1, int(os.environ.get("INFERENCE_WORKERS", "1")))
DEFAULT_LATENCY_S = 60.0 if os.environ.get("APP_ENV") == "production" else 8.0          # until we have measured anything; the free Space's steady state
LATENCY_WINDOW = 20


class InferenceQueue:
    def __init__(self, analyze: Callable[[np.ndarray], Dict[str, Any]],
                 on_done: Callable[[str, Dict[str, Any]], None],
                 on_fail: Callable[[str, str], None],
                 workers: int = MAX_INFLIGHT, max_bytes: int = 128 * 1024 * 1024):
        self._bytes = 0
        self._max_bytes = max_bytes
        self._closed = False
        self._analyze = analyze
        self._on_done = on_done
        self._on_fail = on_fail
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._pending: Deque[str] = collections.deque()          # submission order
        self._images: Dict[str, np.ndarray] = {}
        self._done: Dict[str, threading.Event] = {}
        self._running: List[str] = []
        self._latencies: Deque[float] = collections.deque(maxlen=LATENCY_WINDOW)
        self._workers = [threading.Thread(target=self._loop, name=f"infer-{i}", daemon=True)
                         for i in range(max(1, workers))]
        for t in self._workers:
            t.start()

    # ------------------------------------------------------------------ public
    class Full(Exception):
        """Raised by submit() when the backlog is at max_pending."""

    def submit(self, scan_id: str, image: np.ndarray, max_pending: Optional[int] = None) -> int:
        """Enqueue. Returns the number of jobs that will run before this one.

        Raises Full if `max_pending` jobs are already waiting: past a certain backlog an
        honest 429 with Retry-After is kinder than a five-minute ETA, and it stops one client
        from turning the server into a queue for everyone else."""
        with self._cv:
            if self._closed or self._bytes + image.nbytes > self._max_bytes:
                raise InferenceQueue.Full("Queue unavailable or memory budget reached")
            if max_pending is not None and len(self._pending) >= max_pending:
                raise InferenceQueue.Full(len(self._pending))
            self._bytes += image.nbytes
            self._images[scan_id] = image
            self._done[scan_id] = threading.Event()
            self._pending.append(scan_id)
            ahead = len(self._pending) - 1 + len(self._running)
            self._cv.notify()
        return ahead

    def status(self, scan_id: str) -> Optional[Dict[str, Any]]:
        """Where a waiting job stands. None once it has left the queue (done or failed)."""
        with self._lock:
            if scan_id in self._running:
                return {"ahead": 0, "running": True,
                        "eta_seconds": round(self._avg(), 1)}
            try:
                idx = self._pending.index(scan_id)
            except ValueError:
                return None
            ahead = idx + len(self._running)
            return {"ahead": ahead, "running": False,
                    "eta_seconds": round((ahead + 1) * self._avg(), 1)}

    def wait(self, scan_id: str, timeout: float) -> bool:
        """Block until the job finishes. True if it did, False on timeout."""
        with self._lock:
            ev = self._done.get(scan_id)
        if ev is None:
            return True                                  # already gone = already finished
        return ev.wait(timeout)

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "pending": len(self._pending),
                "image_bytes": self._bytes,
                "max_image_bytes": self._max_bytes,
                "running": len(self._running),
                "workers": len(self._workers),
                "avg_seconds": round(self._avg(), 1),
                "measured": len(self._latencies),
            }

    def close(self, timeout: float = 10.0) -> None:
        """Stop admission, drain pending work, and bound shutdown waiting."""
        with self._cv:
            self._closed = True
            self._cv.notify_all()
        deadline = time.monotonic() + timeout
        for worker in self._workers:
            worker.join(max(0.0, deadline - time.monotonic()))

    # ----------------------------------------------------------------- private
    def _avg(self) -> float:
        """Caller holds the lock."""
        if not self._latencies:
            return DEFAULT_LATENCY_S
        return sum(self._latencies) / len(self._latencies)

    def _loop(self) -> None:
        while True:
            with self._cv:
                while not self._pending:
                    if self._closed:
                        return
                    self._cv.wait()
                scan_id = self._pending.popleft()
                image = self._images.pop(scan_id)
                self._running.append(scan_id)
            t0 = time.time()
            try:
                result = self._analyze(image)
            except Exception as e:                       # never let a worker die
                self._finish(scan_id, t0, error=f"{type(e).__name__}: {e}")
            else:
                self._finish(scan_id, t0, result=result)
            finally:
                with self._lock:
                    self._bytes -= image.nbytes
                del image

    def _finish(self, scan_id: str, t0: float, result: Optional[Dict[str, Any]] = None,
                error: Optional[str] = None) -> None:
        # Callbacks run OUTSIDE the lock: finish_job takes store's own lock and may hit
        # SQLite, and nothing here needs to be atomic with the queue state.
        try:
            if error is None:
                self._on_done(scan_id, result)           # type: ignore[arg-type]
            else:
                self._on_fail(scan_id, error)
        except Exception:
            logging.getLogger("skin.queue").exception("Inference completion callback failed")
            try:
                self._on_fail(scan_id, "Analysis could not be completed.")
            except Exception:
                logging.getLogger("skin.queue").exception("Inference failure callback failed")
        finally:
            with self._lock:
                if error is None:
                    self._latencies.append(time.time() - t0)
                try:
                    self._running.remove(scan_id)
                except ValueError:
                    pass
                ev = self._done.pop(scan_id, None)
            if ev is not None:
                ev.set()
