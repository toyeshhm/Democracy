"""Bounded per-source cache for asynchronous live semantic detections.

The hot ``/track`` route reads this cache and never waits for model inference.
Only one refresh per source can run at a time; frames received while a refresh
is active are deliberately dropped so camera traffic cannot build a backlog.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class SemanticSnapshot:
    captured_at: float
    completed_at: float
    detections: tuple


class LiveLabelCache:
    """Latest-only semantic cache with freshness, TTL, and source isolation."""

    def __init__(
        self,
        refresh_seconds: float = 0.75,
        ttl_seconds: float = 2.5,
        max_sources: int = 32,
    ):
        self.refresh_seconds = max(0.1, float(refresh_seconds))
        self.ttl_seconds = max(self.refresh_seconds, float(ttl_seconds))
        self.max_sources = max(1, int(max_sources))
        self._snapshots: dict[str, SemanticSnapshot] = {}
        self._refreshing: set[str] = set()
        self._last_attempt: dict[str, float] = {}
        self._errors: dict[str, str] = {}
        # Recency index for metadata-only sources (failed or dropped before a
        # snapshot exists). Keeping this separate from snapshots prevents an
        # unbounded stream of unique source IDs from growing the error/attempt
        # dictionaries forever.
        self._metadata_order: dict[str, None] = {}
        self._lock = threading.Lock()

    def begin_refresh(self, source_id: str, captured_at: float | None = None) -> bool:
        """Reserve a refresh slot without blocking; false means reuse cache."""
        now = captured_at if captured_at is not None else time.monotonic()
        with self._lock:
            snapshot = self._snapshots.get(source_id)
            last_attempt = self._last_attempt.get(source_id, 0.0)
            if source_id in self._refreshing:
                return False
            if snapshot and now - snapshot.captured_at < self.refresh_seconds:
                return False
            if now - last_attempt < self.refresh_seconds:
                return False
            self._refreshing.add(source_id)
            self._last_attempt[source_id] = now
            self._touch_metadata_locked(source_id)
            return True

    def store(
        self,
        source_id: str,
        detections: list,
        captured_at: float | None = None,
        completed_at: float | None = None,
    ) -> None:
        captured = captured_at if captured_at is not None else time.monotonic()
        completed = completed_at if completed_at is not None else time.monotonic()
        with self._lock:
            current = self._snapshots.get(source_id)
            # A slower inference for an older frame must never replace a newer
            # synchronous /detect result or a more recent background refresh.
            if current is None or captured >= current.captured_at:
                self._snapshots[source_id] = SemanticSnapshot(
                    captured_at=captured,
                    completed_at=completed,
                    detections=tuple(detections),
                )
            self._refreshing.discard(source_id)
            self._errors.pop(source_id, None)
            self._touch_metadata_locked(source_id)
            self._evict_locked()

    def fail(self, source_id: str, error: Exception | str) -> None:
        with self._lock:
            self._refreshing.discard(source_id)
            self._errors[source_id] = str(error)
            self._touch_metadata_locked(source_id)

    def get(self, source_id: str, now: float | None = None) -> tuple[list, dict]:
        current_time = now if now is not None else time.monotonic()
        with self._lock:
            snapshot = self._snapshots.get(source_id)
            refreshing = source_id in self._refreshing
            error = self._errors.get(source_id)
            if snapshot is None:
                return [], {
                    "status": "pending" if refreshing else "empty",
                    "refreshing": refreshing,
                    "age_ms": None,
                    "error": error,
                }
            age = max(0.0, current_time - snapshot.captured_at)
            if age > self.ttl_seconds:
                return [], {
                    "status": "stale",
                    "refreshing": refreshing,
                    "age_ms": round(age * 1000),
                    "error": error,
                }
            return list(snapshot.detections), {
                "status": "ready",
                "refreshing": refreshing,
                "age_ms": round(age * 1000),
                "error": error,
            }

    def finish(self, source_id: str) -> None:
        """Release a reservation when a task is cancelled during shutdown."""
        with self._lock:
            self._refreshing.discard(source_id)

    def clear(self) -> None:
        with self._lock:
            self._snapshots.clear()
            self._refreshing.clear()
            self._last_attempt.clear()
            self._errors.clear()
            self._metadata_order.clear()

    def _touch_metadata_locked(self, source_id: str) -> None:
        """Keep failure/attempt metadata for only the newest max_sources IDs."""
        self._metadata_order.pop(source_id, None)
        self._metadata_order[source_id] = None
        while len(self._metadata_order) > self.max_sources:
            oldest = next(iter(self._metadata_order))
            self._metadata_order.pop(oldest, None)
            self._last_attempt.pop(oldest, None)
            self._errors.pop(oldest, None)

    def _evict_locked(self) -> None:
        overflow = len(self._snapshots) - self.max_sources
        if overflow <= 0:
            return
        oldest = sorted(
            self._snapshots,
            key=lambda source_id: self._snapshots[source_id].completed_at,
        )[:overflow]
        for source_id in oldest:
            self._snapshots.pop(source_id, None)
            self._last_attempt.pop(source_id, None)
            self._errors.pop(source_id, None)
            self._metadata_order.pop(source_id, None)
