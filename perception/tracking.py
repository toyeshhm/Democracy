"""Temporal object and arbitrary-motion tracking for live analysis.

YOLO supplies semantic boxes for known object classes. Frame differencing adds
motion regions for things YOLO does not name (for example, a moving hand). A
small per-source tracker associates both kinds of boxes across frames and
returns stable IDs, velocity, direction, and short trails.
"""
from __future__ import annotations

import math
import hashlib
import threading
import time
import uuid
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime, timezone

import cv2

Box = tuple[float, float, float, float]


@dataclass
class Candidate:
    label: str
    confidence: float
    box: Box
    source: str = "yolo"
    moving_hint: bool = False
    kind: str | None = None


@dataclass
class _Track:
    id: int
    label: str
    source: str
    kind: str
    box: Box
    confidence: float
    last_seen: float
    missed: int = 0
    age_frames: int = 1
    speed: float = 0.0
    direction: str = "stationary"
    moving: bool = False
    trail: deque[tuple[float, float]] = field(default_factory=lambda: deque(maxlen=8))


@dataclass
class _ObservationState:
    last_emitted: float
    signature: str
    first_seen_at: str
    last_seen_at: str
    location: str
    confidence: float
    labels: dict[str, int]
    track_ids: list[str]


def _center(box: Box) -> tuple[float, float]:
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _iou(a: Box, b: Box) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if intersection <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return intersection / max(area_a + area_b - intersection, 1e-9)


def _area(box: Box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def _axis_overlap(a1: float, a2: float, b1: float, b2: float) -> float:
    return max(0.0, min(a2, b2) - max(a1, b1))


def _axis_gap(a1: float, a2: float, b1: float, b2: float) -> float:
    return max(0.0, max(a1, b1) - min(a2, b2))


def _same_motion_region(a: Box, b: Box) -> bool:
    """Treat the before/after silhouettes of one moving object as one region.

    Frame differencing often returns two blobs for a hand: where it was and
    where it is now.  Requiring overlap alone renders two boxes.  The axis-gap
    checks merge nearby blobs that share a row or column while keeping distant
    people/objects independent.
    """
    if _iou(a, b) > 0:
        return True
    ax, ay = _center(a)
    bx, by = _center(b)
    if math.hypot(ax - bx, ay - by) < 0.065:
        return True

    width_a, width_b = a[2] - a[0], b[2] - b[0]
    height_a, height_b = a[3] - a[1], b[3] - b[1]
    vertical_overlap = _axis_overlap(a[1], a[3], b[1], b[3])
    horizontal_overlap = _axis_overlap(a[0], a[2], b[0], b[2])
    same_row = (
        vertical_overlap >= min(height_a, height_b) * 0.25
        and _axis_gap(a[0], a[2], b[0], b[2]) <= 0.10
    )
    same_column = (
        horizontal_overlap >= min(width_a, width_b) * 0.25
        and _axis_gap(a[1], a[3], b[1], b[3]) <= 0.10
    )
    return same_row or same_column


def _smooth_box(previous: Box, current: Box, current_weight: float = 0.72) -> Box:
    """Reduce frame-to-frame box jitter without making movement feel laggy."""
    old_weight = 1.0 - current_weight
    return tuple(
        old * old_weight + new * current_weight
        for old, new in zip(previous, current)
    )  # type: ignore[return-value]


def _contains_center(outer: Box, inner: Box) -> bool:
    x, y = _center(inner)
    return outer[0] <= x <= outer[2] and outer[1] <= y <= outer[3]


def _same_physical_region(a: Box, b: Box) -> bool:
    """Loose association used only to attach motion to a semantic object."""
    return (
        _iou(a, b) > 0.02
        or _contains_center(a, b)
        or _contains_center(b, a)
    )


def _motion_supports_semantic(box: Box, motion: Box, label: str) -> bool:
    """Associate local motion without promoting a moving hand to a person.

    A hand-sized change commonly sits inside a person box. That is useful hand
    evidence, but it is not evidence that the person's whole body is moving.
    People therefore require a motion region covering a meaningful portion of
    their box; smaller object classes keep the more permissive association.
    """
    if not _same_physical_region(box, motion):
        return False
    if label != "person":
        return True
    semantic_area = max(_area(box), 1e-9)
    motion_ratio = _area(motion) / semantic_area
    return motion_ratio >= 0.12 or _iou(box, motion) >= 0.08


def _candidate_kind(candidate: Candidate) -> str:
    if candidate.kind in {"semantic", "hand", "motion"}:
        return candidate.kind
    source = candidate.source.strip().lower()
    if source == "motion":
        return "motion"
    if candidate.label.strip().lower() == "hand" or "pose" in source or "mediapipe" in source:
        return "hand"
    return "semantic"


def _direction(dx: float, dy: float) -> str:
    if math.hypot(dx, dy) < 0.004:
        return "stationary"
    horizontal = "right" if dx > 0 else "left"
    vertical = "down" if dy > 0 else "up"
    if abs(dx) > abs(dy) * 1.8:
        return horizontal
    if abs(dy) > abs(dx) * 1.8:
        return vertical
    return f"{vertical}-{horizontal}"


def motion_candidates(previous, current) -> list[Candidate]:
    """Return normalized regions whose pixels changed between two frames.

    This deliberately complements rather than replaces YOLO: it can localize a
    hand, carried object, or other moving region even when there is no matching
    COCO class. Large whole-frame changes are rejected as camera movement or a
    lighting transition instead of becoming one misleading box.
    """
    if previous is None or current is None or previous.shape[:2] != current.shape[:2]:
        return []
    h, w = current.shape[:2]
    if h < 16 or w < 16:
        return []

    def gray(image):
        converted = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        return cv2.GaussianBlur(converted, (7, 7), 0)

    delta = cv2.absdiff(gray(previous), gray(current))
    _, mask = cv2.threshold(delta, 22, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.dilate(mask, kernel, iterations=2)
    changed_ratio = float(cv2.countNonZero(mask)) / float(h * w)
    if changed_ratio < 0.00035 or changed_ratio > 0.48:
        return []

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = max(48.0, h * w * 0.00045)
    raw: list[Box] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(contour)
        if bw < 6 or bh < 6 or (bw * bh) > h * w * 0.48:
            continue
        pad = max(3, int(min(h, w) * 0.006))
        raw.append((
            max(0, x - pad) / w,
            max(0, y - pad) / h,
            min(w, x + bw + pad) / w,
            min(h, y + bh + pad) / h,
        ))

    merged = _merge_nearby(raw)
    candidates: list[Candidate] = []
    # A live overlay should highlight the few strongest regions, not every
    # flickering contour. Four independent movements is enough for a readable
    # camera view while still handling multiple people/objects.
    for box in sorted(merged, key=_area, reverse=True)[:4]:
        x1, y1, x2, y2 = box
        px = (int(x1 * w), int(y1 * h), max(1, int((x2 - x1) * w)), max(1, int((y2 - y1) * h)))
        region = delta[px[1]:px[1] + px[3], px[0]:px[0] + px[2]]
        strength = float(region.mean() / 255.0) if region.size else 0.0
        confidence = min(0.99, 0.5 + strength * 1.4)
        candidates.append(Candidate("motion", round(confidence, 3), box, "motion", True))
    return candidates


def _merge_nearby(boxes: list[Box]) -> list[Box]:
    boxes = list(boxes)
    changed = True
    while changed:
        changed = False
        merged: list[Box] = []
        while boxes:
            box = boxes.pop()
            for index, other in enumerate(boxes):
                if _same_motion_region(box, other):
                    box = (
                        min(box[0], other[0]), min(box[1], other[1]),
                        max(box[2], other[2]), max(box[3], other[3]),
                    )
                    boxes.pop(index)
                    changed = True
                    break
            merged.append(box)
        boxes = merged
    return boxes


def yolo_candidates(detections: list, motion: list[Candidate]) -> list[Candidate]:
    """Return focused semantic candidates for the live overlay.

    People remain useful even when stationary. Other classes are included only
    while a current motion region explains them, keeping a shelf of static
    bottles/phones from filling the camera view.
    """
    out: list[Candidate] = []
    for detection in detections:
        confidences = getattr(detection, "box_confidences", None) or []
        for index, raw in enumerate(detection.boxes):
            if len(raw) != 4:
                continue
            box = tuple(float(max(0.0, min(1.0, value))) for value in raw)
            confidence = (
                float(confidences[index])
                if index < len(confidences)
                else float(detection.confidence)
            )
            label = str(detection.phrase).strip().lower()
            moving = any(
                _motion_supports_semantic(box, item.box, label)
                for item in motion
            )
            if label != "person" and not moving:
                continue
            source = str(getattr(detection, "source", "yolo") or "yolo")
            out.append(Candidate(label, confidence, box, source, moving))
    return out


def _semantic_provider_priority(source: str) -> int:
    normalized = source.strip().lower()
    if normalized == "mediapipe-client":
        return 4
    if "pose" in normalized:
        return 3
    if normalized == "rfdetr":
        return 2
    return 1


def _dedupe_semantic_candidates(candidates: list[Candidate]) -> list[Candidate]:
    """Fuse overlapping provider results before allocating tracker IDs."""
    has_mediapipe_hands = any(
        candidate.label == "hand" and candidate.source == "mediapipe-client"
        for candidate in candidates
    )
    if has_mediapipe_hands:
        # MediaPipe has a full 21-landmark hand box for the current frame. The
        # pose fallback is wrist-derived and comes from the slower semantic
        # cache, so retaining both is a common source of duplicate/stale boxes.
        candidates = [
            candidate
            for candidate in candidates
            if candidate.label != "hand" or candidate.source == "mediapipe-client"
        ]
    selected: list[Candidate] = []
    ranked = sorted(
        candidates,
        key=lambda item: (_semantic_provider_priority(item.source), item.confidence),
        reverse=True,
    )
    for candidate in ranked:
        duplicate = any(
            candidate.label == existing.label
            and (
                _iou(candidate.box, existing.box) >= 0.15
                or _contains_center(candidate.box, existing.box)
                or _contains_center(existing.box, candidate.box)
            )
            for existing in selected
        )
        if not duplicate:
            selected.append(candidate)
    # Keep detector order deterministic for the overlay after provider fusion.
    return sorted(selected, key=lambda item: candidates.index(item))


def focus_candidates(detections: list, motion: list[Candidate]) -> list[Candidate]:
    """Fuse semantic and motion evidence without duplicate display boxes.

    A moving hand/bottle/phone is represented by its named semantic candidate.
    Generic motion remains only when no specific non-person class explains it.
    A person is intentionally not considered an explanation for a smaller
    nested region: ``person + hand`` is useful part/whole information.
    """
    semantic = _dedupe_semantic_candidates(yolo_candidates(detections, motion))
    specific_moving = [
        candidate
        for candidate in semantic
        if candidate.label != "person" and candidate.moving_hint
    ]
    unexplained_motion = [
        candidate
        for candidate in motion
        if not any(_same_physical_region(candidate.box, item.box) for item in specific_moving)
    ]
    return semantic + unexplained_motion


class TemporalTracker:
    """Greedy IoU/centroid tracker for one independent camera source."""

    def __init__(
        self,
        max_missed: int = 120,
        namespace: str = "stream",
        minimum_confirmed_frames: int = 2,
        lost_ttl_seconds: float = 1.0,
    ):
        self.max_missed = max_missed
        self.namespace = namespace
        self.minimum_confirmed_frames = max(1, minimum_confirmed_frames)
        self.lost_ttl_seconds = max(0.0, lost_ttl_seconds)
        self._next_id = 1
        self._tracks: dict[int, _Track] = {}

    def update(self, candidates: list[Candidate], timestamp: float) -> list[dict]:
        available = set(self._tracks)
        current_ids: list[int] = []
        for candidate in candidates:
            best_id, best_score = None, -1.0
            candidate_center = _center(candidate.box)
            candidate_kind = _candidate_kind(candidate)
            for track_id in available:
                track = self._tracks[track_id]
                if track.label != candidate.label or track.kind != candidate_kind:
                    continue
                overlap = _iou(track.box, candidate.box)
                old_center = _center(track.box)
                distance = math.hypot(candidate_center[0] - old_center[0], candidate_center[1] - old_center[1])
                if overlap < 0.03 and distance > (0.18 if candidate_kind == "motion" else 0.12):
                    continue
                score = overlap * 2 + max(0.0, 0.25 - distance)
                if score > best_score:
                    best_id, best_score = track_id, score

            if best_id is None:
                track = _Track(
                    id=self._next_id,
                    label=candidate.label,
                    source=candidate.source,
                    kind=candidate_kind,
                    box=candidate.box,
                    confidence=candidate.confidence,
                    last_seen=timestamp,
                    moving=candidate.moving_hint,
                )
                track.trail.append(candidate_center)
                self._tracks[track.id] = track
                self._next_id += 1
            else:
                track = self._tracks[best_id]
                old_center = _center(track.box)
                dt = max(0.05, timestamp - track.last_seen)
                dx, dy = candidate_center[0] - old_center[0], candidate_center[1] - old_center[1]
                track.speed = round(math.hypot(dx, dy) / dt, 4)
                track.direction = _direction(dx, dy)
                track.moving = candidate.moving_hint or track.speed >= 0.012
                track.box = _smooth_box(track.box, candidate.box)
                track.source = candidate.source
                track.confidence = candidate.confidence
                track.last_seen = timestamp
                track.missed = 0
                track.age_frames += 1
                track.trail.append(candidate_center)
                available.remove(best_id)
            current_ids.append(track.id)

        for track_id, track in list(self._tracks.items()):
            if track_id not in current_ids:
                track.missed += 1
                if (
                    track.age_frames < self.minimum_confirmed_frames
                    or track.missed > self.max_missed
                    or timestamp - track.last_seen > self.lost_ttl_seconds
                ):
                    del self._tracks[track_id]

        visible_ids = current_ids + [
            track_id
            for track_id in sorted(self._tracks)
            if track_id not in current_ids
        ]
        return [self._payload(self._tracks[track_id]) for track_id in visible_ids]

    def _payload(self, track: _Track) -> dict:
        return {
            "track_id": f"trk_{self.namespace}_{track.kind[:1]}_{track.id}",
            "label": track.label,
            "confidence": round(track.confidence, 3),
            "box": [round(value, 4) for value in track.box],
            "source": track.source,
            "kind": track.kind,
            "provider": track.source,
            "state": (
                "lost"
                if track.missed
                else "confirmed"
                if track.age_frames >= self.minimum_confirmed_frames
                else "tentative"
            ),
            "moving": track.moving,
            "speed": track.speed,
            "direction": track.direction,
            "age_frames": track.age_frames,
            "missed_frames": track.missed,
            "trail": [[round(x, 4), round(y, 4)] for x, y in track.trail],
        }


class TrackingManager:
    """Thread-safe per-source tracker registry plus observation debouncing."""

    def __init__(self, max_sources: int = 32, ttl_seconds: float = 60.0):
        self.max_sources = max_sources
        self.ttl_seconds = ttl_seconds
        self._trackers: dict[str, TemporalTracker] = {}
        self._observations: dict[tuple[str, str], _ObservationState] = {}
        self._last_seen: dict[str, float] = {}
        self._last_seq: dict[str, int] = {}
        self._latest: dict[str, tuple[list[dict], dict]] = {}
        self._lock = threading.Lock()

    def update(
        self,
        source_id: str,
        detections: list,
        previous,
        current,
        timestamp: float | None = None,
        emit_observation: bool = True,
        location: str | None = None,
        frame_seq: int | None = None,
    ) -> tuple[list[dict], dict, list[dict]]:
        now = timestamp if timestamp is not None else time.monotonic()
        with self._lock:
            evicted_observations = self._evict(now, source_id)
            if frame_seq is not None and frame_seq <= self._last_seq.get(source_id, -1):
                tracks, summary = self._latest.get(source_id, ([], {
                    "active_tracks": 0,
                    "moving_tracks": 0,
                    "motion_regions": 0,
                    "labels": [],
                }))
                return (
                    tracks,
                    {**summary, "stale_frame": True},
                    evicted_observations if emit_observation else [],
                )
            motion = motion_candidates(previous, current)
            candidates = focus_candidates(detections, motion)
            namespace = hashlib.blake2s(source_id.encode(), digest_size=3).hexdigest()
            tracker = self._trackers.setdefault(
                source_id,
                TemporalTracker(namespace=namespace),
            )
            tracks = tracker.update(candidates, now)
            current_tracks = [track for track in tracks if track.get("state") != "lost"]
            moving = [track for track in current_tracks if track["moving"]]
            summary = {
                "active_tracks": len(current_tracks),
                "moving_tracks": len(moving),
                "motion_regions": sum(track.get("kind") == "motion" for track in current_tracks),
                "labels": sorted({
                    track["label"]
                    for track in current_tracks
                    if track.get("kind") != "motion"
                }),
                "stale_frame": False,
            }
            observations = []
            if emit_observation:
                observations.extend(evicted_observations)
                observations.extend(
                    self._make_observations(
                        source_id, location or source_id, tracks, now,
                    )
                )
            self._last_seen[source_id] = now
            if frame_seq is not None:
                self._last_seq[source_id] = frame_seq
            self._latest[source_id] = (tracks, summary)
            return tracks, summary, observations

    def _evict(self, now: float, incoming_source: str) -> list[dict]:
        expired = [
            source_id
            for source_id, last_seen in self._last_seen.items()
            if now - last_seen > self.ttl_seconds
        ]
        added = 0 if incoming_source in self._trackers else 1
        overflow = max(0, len(self._trackers) + added - self.max_sources)
        if overflow:
            oldest = sorted(self._last_seen, key=self._last_seen.get)[:overflow]
            expired.extend(oldest)
        ended: list[dict] = []
        for source_id in sorted(set(expired)):
            # An observation lifecycle must close before its tracker state is
            # discarded; otherwise a dashboard can retain the last active row
            # forever after an unplugged or abandoned camera expires.
            ended.extend(self._make_observations(source_id, source_id, [], now))
            self._trackers.pop(source_id, None)
            self._last_seen.pop(source_id, None)
            self._last_seq.pop(source_id, None)
            self._latest.pop(source_id, None)
            for key in [key for key in self._observations if key[0] == source_id]:
                self._observations.pop(key, None)
        return ended

    def _make_observations(
        self,
        source_id: str,
        location: str,
        tracks: list[dict],
        now: float,
    ) -> list[dict]:
        eligible = [
            track
            for track in tracks
            if track.get("state", "confirmed") != "tentative"
        ]
        groups = {
            "movement_detected": [track for track in eligible if track.get("moving")],
            "objects_detected": [
                track
                for track in eligible
                if track.get("kind") == "semantic"
                or (
                    "kind" not in track
                    and track.get("source") not in {"motion", "pose"}
                )
            ],
        }
        intervals = {"movement_detected": 2.0, "objects_detected": 8.0}
        timestamp = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        emitted: list[dict] = []

        for event_type, selected in groups.items():
            key = (source_id, event_type)
            previous = self._observations.get(key)
            observation_key = "obs_" + hashlib.blake2s(
                f"{source_id}:{event_type}".encode(), digest_size=8
            ).hexdigest()

            if not selected:
                if previous is None:
                    continue
                emitted.append({
                    "event_id": uuid.uuid4().hex,
                    "event_type": event_type,
                    "timestamp": timestamp,
                    "confidence": round(previous.confidence, 3),
                    "location": previous.location,
                    "payload": {
                        "observation_only": True,
                        "observation_key": observation_key,
                        "stream_id": source_id,
                        "phase": "ended",
                        "first_seen_at": previous.first_seen_at,
                        "last_seen_at": previous.last_seen_at,
                        "count": 0,
                        "labels": {},
                        "track_ids": [],
                        "detail": (
                            "Movement stopped"
                            if event_type == "movement_detected"
                            else "Objects no longer visible"
                        ),
                    },
                })
                self._observations.pop(key, None)
                continue

            labels = Counter(track["label"] for track in selected)
            signature = ",".join(
                f"{label}:{count}" for label, count in sorted(labels.items())
            )
            confidence = round(max(track["confidence"] for track in selected), 3)
            track_ids = [track["track_id"] for track in selected]
            first_seen_at = previous.first_seen_at if previous else timestamp
            due = (
                previous is None
                or previous.signature != signature
                or now - previous.last_emitted >= intervals[event_type]
            )
            self._observations[key] = _ObservationState(
                last_emitted=now if due else previous.last_emitted,
                signature=signature,
                first_seen_at=first_seen_at,
                last_seen_at=timestamp,
                location=location,
                confidence=confidence,
                labels=dict(labels),
                track_ids=track_ids,
            )
            if not due:
                continue

            label_text = ", ".join(
                f"{count} {label}{'' if count == 1 else 's'}"
                for label, count in sorted(labels.items())
            )
            if event_type == "movement_detected":
                detail = f"{label_text.capitalize()} moving"
            else:
                detail = f"{label_text.capitalize()} visible"
            emitted.append({
                "event_id": uuid.uuid4().hex,
                "event_type": event_type,
                "timestamp": timestamp,
                "confidence": confidence,
                "location": location,
                "payload": {
                    "observation_only": True,
                    "observation_key": observation_key,
                    "stream_id": source_id,
                    "phase": "updated" if previous else "started",
                    "first_seen_at": first_seen_at,
                    "last_seen_at": timestamp,
                    "count": len(selected),
                    "labels": dict(labels),
                    "track_ids": track_ids,
                    "detail": detail,
                },
            })
        return emitted

    def clear(self, source_id: str | None = None) -> None:
        with self._lock:
            if source_id is None:
                self._trackers.clear()
                self._observations.clear()
                self._last_seen.clear()
                self._last_seq.clear()
                self._latest.clear()
                return
            self._trackers.pop(source_id, None)
            self._last_seen.pop(source_id, None)
            self._last_seq.pop(source_id, None)
            self._latest.pop(source_id, None)
            for key in [key for key in self._observations if key[0] == source_id]:
                self._observations.pop(key, None)


class IncidentGate:
    """Emit one actionable event when an incident starts, not on every frame.

    A source/event pair stays active while detections continue. Three analyzed
    frames without that event re-arm it, which tolerates an occasional upstream
    false negative while still allowing a genuinely new incident to fire later.
    """

    def __init__(self, clear_after_misses: int = 3, ttl_seconds: float = 300.0):
        self.clear_after_misses = max(1, clear_after_misses)
        self.ttl_seconds = ttl_seconds
        self._sources: dict[str, dict[str, dict]] = {}
        self._last_seen: dict[str, float] = {}
        self._lock = threading.Lock()

    def filter(
        self,
        source_id: str,
        events: list[dict],
        timestamp: float | None = None,
    ) -> list[dict]:
        if not source_id:
            return events
        now = timestamp if timestamp is not None else time.monotonic()
        with self._lock:
            for source, seen_at in list(self._last_seen.items()):
                if now - seen_at > self.ttl_seconds:
                    self._last_seen.pop(source, None)
                    self._sources.pop(source, None)
            active = self._sources.setdefault(source_id, {})
            current_types = {
                str(event.get("event_type"))
                for event in events
                if event.get("event_type")
            }
            for event_type, state in list(active.items()):
                if event_type in current_types:
                    state["misses"] = 0
                else:
                    state["misses"] += 1
                    if state["misses"] >= self.clear_after_misses:
                        active.pop(event_type, None)

            emitted: list[dict] = []
            for event in events:
                event_type = str(event.get("event_type") or "")
                if not event_type:
                    continue
                state = active.get(event_type)
                if state is None:
                    state = {"incident_id": uuid.uuid4().hex, "misses": 0}
                    active[event_type] = state
                    payload = event.setdefault("payload", {})
                    payload["incident_id"] = state["incident_id"]
                    payload["event_state"] = "started"
                    emitted.append(event)
                else:
                    state["misses"] = 0
            self._last_seen[source_id] = now
            return emitted

    def clear(self) -> None:
        with self._lock:
            self._sources.clear()
            self._last_seen.clear()
