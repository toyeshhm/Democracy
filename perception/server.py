"""HTTP detect API for the dashboard's Testing page.

Runs the VLM on a single uploaded image and returns per-event verdicts plus the
schema-valid events that would be emitted. The browser can't call NVIDIA
directly (the API key would leak), so it uploads here and this service makes
the model call server-side.

    uvicorn perception.server:app --port 8008
    # or:  python -m perception.server
"""
from __future__ import annotations

import base64
import asyncio
import json
import math
import os
import re
import sys
import tempfile
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from . import emit as emit_mod
from . import fusion as fusion_mod
from . import gateway
from . import hands as hands_mod
from . import live as live_mod
from . import live_labels as live_labels_mod
from . import objects as objects_mod
from . import onvif as onvif_mod
from . import vlm as vlm_mod
from .capture import CameraRegistry
from .config import Config
from .detector_factory import DetectorProvider
from .sampler import Frame, sample_frames
from .source_policy import source_error
from .tracking import (
    IncidentGate,
    TrackingManager,
    TemporalTracker,
    focus_candidates,
    motion_candidates,
)
from shared.auth import RequireToken, sign_path
from shared.event_normalization import is_never_supported, is_supported_finding

_cfg = Config.from_env()


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    """Warm model readiness once and release every worker on shutdown."""
    await _warm_object_detector()
    try:
        yield
    finally:
        _shutdown_cameras()
        _shutdown()


app = FastAPI(title="democracy perception detect API", lifespan=_lifespan)
_cors_origins = [
    origin.strip()
    for origin in os.environ.get("CORS_ORIGINS", "http://localhost:5173").split(",")
    if origin.strip()
]
# What an <img> may load with a signed URL instead of the bearer header.
_SIGNABLE = re.compile(
    r"/cameras/[A-Za-z0-9_-]+/(?:stream\.mjpg|latest\.jpg)|/snapshots/[A-Za-z0-9_-]+\.jpg"
)
app.add_middleware(RequireToken, signable=_SIGNABLE)
# Added last so it is outermost: preflights and 401s still get CORS headers.
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


async def _offload(func, *args):
    """Run blocking model/capture work without stalling HTTP streaming."""
    return await asyncio.to_thread(func, *args)


_MAX_IMAGE_BYTES = 20 * 1024 * 1024
_MAX_VIDEO_BYTES = 200 * 1024 * 1024


async def _read_upload(file: UploadFile, limit: int) -> bytes:
    raw = await file.read(limit + 1)
    if len(raw) > limit:
        raise HTTPException(413, detail=f"the file is over {limit // 1024 // 1024} MB")
    return raw


def _is_video(raw: bytes) -> bool:
    """True for a real video container. FFmpeg also opens playlists, which name
    other files and URLs to read, so an upload must not reach it as one."""
    if raw[4:8] in (b"ftyp", b"moov", b"wide"):
        return raw[:1] == b"\0"  # the box size; text formats cannot hold a NUL
    if raw[:4] == b"RIFF":
        return raw[8:12] == b"AVI "
    if raw[:4] != b"\x1a\x45\xdf\xa3" or len(raw) < 5:
        return False
    # Matroska and WebM: the header must be whole and name its type, or FFmpeg
    # goes on to guess at other formats.
    width = 9 - raw[4].bit_length()
    size = int.from_bytes(raw[4 : 4 + width], "big") & ((1 << 7 * width) - 1)
    header = raw[4 + width : 4 + width + size]
    return size <= 1024 and len(header) == size and (
        b"matroska" in header or b"webm" in header
    )


_detectors: dict[bool, object] = {}
_detector_provider = DetectorProvider(_cfg)
_grounder = _detector_provider.object_detector
_hand_detector = hands_mod.HandPoseDetector(_cfg)
_live = live_mod.LiveManager(_cfg, detector_provider=_detector_provider)
_cameras = CameraRegistry(_cfg, detector_provider=_detector_provider)
_detect_previous_frames: dict[str, np.ndarray] = {}
_tracking_previous_frames: dict[str, np.ndarray] = {}
_tracking = TrackingManager()
_incidents = IncidentGate()
_live_labels = live_labels_mod.LiveLabelCache(
    refresh_seconds=_cfg.live_semantic_refresh_seconds,
    ttl_seconds=_cfg.live_semantic_ttl_seconds,
)
_live_label_tasks: dict[str, asyncio.Task] = {}
_semantic_pending: OrderedDict[str, tuple[np.ndarray, float]] = OrderedDict()


def _remember_frame(cache: dict[str, np.ndarray], key: str, frame: np.ndarray) -> None:
    """Keep recent per-stream frames bounded while refreshing insertion order."""
    cache.pop(key, None)
    cache[key] = frame
    while len(cache) > 64:
        cache.pop(next(iter(cache)))


def _object_detector_ready() -> bool:
    if not getattr(_grounder, "enabled", False):
        return False
    warmup = getattr(_grounder, "warmup", None)
    return bool(warmup()) if callable(warmup) else True


def _object_detector_model_name():
    """Human label for the configured object detector, only if it is live."""
    if not getattr(_grounder, "enabled", False):
        return None
    return getattr(_grounder, "model_name", None) or _detector_provider.provider_name


def _detect_visible_objects(frame_img) -> list:
    """Detect visible objects once, independently from actionable findings."""
    if not getattr(_grounder, "enabled", False) or not hasattr(_grounder, "detect_all"):
        raise objects_mod.ObjectDetectionUnavailable(
            getattr(_grounder, "load_error", None) or "object detector is unavailable"
        )
    return _grounder.detect_all(frame_img)


def _hand_tracking_ready() -> bool:
    if not getattr(_hand_detector, "enabled", False):
        return False
    warmup = getattr(_hand_detector, "warmup", None)
    return bool(warmup()) if callable(warmup) else True


def _detect_semantic_objects(frame_img) -> list:
    """Run object and hand localization for a semantic refresh frame."""
    detections = _detect_visible_objects(frame_img)
    try:
        detections.extend(_hand_detector.detect_all(frame_img))
    except objects_mod.ObjectDetectionUnavailable:
        # Object/person labels are still valuable if the optional pose model is
        # unavailable. /health exposes the degraded hand state explicitly.
        pass
    return detections


def _queue_live_label_refresh(source_id: str, frame_img: np.ndarray) -> bool:
    """Submit one latest semantic frame to a single fair global worker.

    Detector inference is serialized internally. Creating one task per camera
    would only queue stale frames behind that lock, so pending frames are kept
    in one bounded latest-only slot per source and processed round-robin.
    """
    captured_at = time.monotonic()
    if source_id in _semantic_pending:
        _semantic_pending.pop(source_id, None)
        _semantic_pending[source_id] = (frame_img, captured_at)
        return True
    if not _live_labels.begin_refresh(source_id, captured_at):
        return False

    _semantic_pending[source_id] = (frame_img, captured_at)
    while len(_semantic_pending) > _live_labels.max_sources:
        dropped_source, _ = _semantic_pending.popitem(last=False)
        _live_labels.finish(dropped_source)

    async def refresh_worker() -> None:
        try:
            while _semantic_pending:
                pending_source, (pending_frame, pending_at) = _semantic_pending.popitem(
                    last=False
                )
                try:
                    detections = await _offload(
                        _detect_semantic_objects,
                        pending_frame,
                    )
                    _live_labels.store(
                        pending_source,
                        detections,
                        captured_at=pending_at,
                    )
                except asyncio.CancelledError:
                    _live_labels.finish(pending_source)
                    raise
                except Exception as exc:
                    _live_labels.fail(pending_source, exc)
        except asyncio.CancelledError:
            for pending_source in list(_semantic_pending):
                _live_labels.finish(pending_source)
            _semantic_pending.clear()
            raise

    running = next(iter(_live_label_tasks.values()), None)
    if running is not None and not running.done():
        return True

    task = asyncio.create_task(refresh_worker())
    _live_label_tasks["semantic-worker"] = task

    def finished(completed: asyncio.Task) -> None:
        if _live_label_tasks.get("semantic-worker") is completed:
            _live_label_tasks.pop("semantic-worker", None)

    task.add_done_callback(finished)
    return True


def _object_payload(detections: list) -> list[dict]:
    return [
        {
            "phrase": detection.phrase,
            "confidence": round(detection.confidence, 3),
            "boxes": detection.boxes,
            "box_confidences": getattr(detection, "box_confidences", []),
            "provider": getattr(detection, "source", None),
        }
        for detection in detections
    ]


def _parse_client_detections(raw: str) -> list[objects_mod.Detection]:
    """Validate browser-side hand landmarks before using them for overlays.

    The browser MediaPipe lane is intentionally limited to hand boxes. These
    observations never enter the actionable event path, and strict validation
    prevents an arbitrary client from injecting person/object claims.
    """
    if not raw or len(raw) > 8192:
        return []
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError, json.JSONDecodeError):
        return []
    if not isinstance(parsed, list):
        return []

    boxes: list[list[float]] = []
    confidences: list[float] = []
    for item in parsed[:4]:
        if not isinstance(item, dict) or str(item.get("label", "")).lower() != "hand":
            continue
        box = item.get("box")
        confidence = item.get("confidence")
        if (
            not isinstance(box, list)
            or len(box) != 4
            or not isinstance(confidence, (int, float))
            or isinstance(confidence, bool)
            or any(isinstance(value, bool) for value in box)
        ):
            continue
        try:
            normalized = [float(value) for value in box]
            score = float(confidence)
        except (TypeError, ValueError):
            continue
        if not all(math.isfinite(value) and 0.0 <= value <= 1.0 for value in normalized):
            continue
        x1, y1, x2, y2 = normalized
        area = (x2 - x1) * (y2 - y1)
        if x2 <= x1 or y2 <= y1 or area < 0.00005 or area > 0.35:
            continue
        if not math.isfinite(score) or score < 0.3 or score > 1.0:
            continue
        boxes.append([round(value, 4) for value in normalized])
        confidences.append(round(score, 3))
    if not boxes:
        return []
    return [objects_mod.Detection(
        phrase="hand",
        confidence=max(confidences),
        boxes=boxes,
        box_confidences=confidences,
        source="mediapipe-client",
    )]


async def _warm_object_detector():
    """Warm object and pose models before requests so readiness is truthful."""
    await _offload(_object_detector_ready)
    await _offload(_hand_tracking_ready)


def _shutdown_cameras():
    """Stop every capture worker cleanly when the app goes down, then release the
    go2rtc streams they were routed through so a restart doesn't orphan them."""
    # Snapshot state before shutdown clears the registry.
    routed = [c for c in _cameras.list() if c.get("gateway_stream")]
    _cameras.shutdown()
    for cam in routed:
        gateway.unregister(cam["gateway_stream"])  # best-effort; never raises
    _tracking.clear()
    _incidents.clear()
    _tracking_previous_frames.clear()
    _detect_previous_frames.clear()
    for task in list(_live_label_tasks.values()):
        task.cancel()
    _live_label_tasks.clear()
    _semantic_pending.clear()
    _live_labels.clear()


def _detector(mock: bool):
    """Cache one detector per mode; mock mode must be explicitly requested."""
    if not mock and not _cfg.api_key:
        raise HTTPException(
            status_code=503,
            detail="VLM_API_KEY or NVIDIA_API_KEY is required for vision analysis",
        )
    use_mock = mock
    if use_mock not in _detectors:
        _detectors[use_mock] = vlm_mod.build_detector(_cfg, mock=use_mock)
    return _detectors[use_mock], use_mock


@app.get("/health")
def health():
    detector_ready = _object_detector_ready()
    hand_ready = _hand_tracking_ready()
    return {
        "ok": bool(_cfg.api_key) and detector_ready and hand_ready,
        "model": _cfg.model,
        "discover_model": _cfg.discover_model,
        "object_detector": detector_ready,
        "object_detector_provider": _detector_provider.provider_name,
        "object_detector_model": _object_detector_model_name(),
        "object_detector_error": getattr(_grounder, "load_error", None),
        "object_detector_confidence": getattr(_grounder, "conf", None),
        "object_detector_image_size": getattr(_grounder, "imgsz", None),
        "object_detector_device": getattr(_grounder, "device", None),
        # Compatibility aliases for existing dashboard clients.
        "grounding": detector_ready,
        "grounding_model": _object_detector_model_name(),
        "grounding_error": getattr(_grounder, "load_error", None),
        "grounding_confidence": getattr(_grounder, "conf", None),
        "grounding_image_size": getattr(_grounder, "imgsz", None),
        "grounding_device": getattr(_grounder, "device", None),
        "hand_tracking": hand_ready,
        "hand_model": getattr(_hand_detector, "model_name", None),
        "hand_error": getattr(_hand_detector, "load_error", None),
        "hand_device": getattr(_hand_detector, "device", None),
        "has_key": bool(_cfg.api_key),
    }


@app.post("/track")
async def track_frame(
    file: UploadFile = File(...),
    zone: str = Form(...),
    source_id: str = Form(""),
    frame_seq: int = Form(0),
    include_objects: bool = Form(False),
    client_detections: str = Form(""),
):
    """Fast local-only box tracking for live overlays.

    This endpoint always skips the remote VLM. Its hot path uses current-frame
    motion plus a per-source semantic cache, so it can return stationary people
    and labels such as hand/bottle/cell phone without blocking on the object detector each
    frame. A stale cache is refreshed by a latest-only background task. The
    ``include_objects=true`` diagnostic option still forces a synchronous fresh
    semantic inference.
    """
    zone = zone.strip()
    source_id = source_id.strip() if isinstance(source_id, str) else ""
    frame_seq = frame_seq if isinstance(frame_seq, int) else 0
    include_objects = include_objects if isinstance(include_objects, bool) else False
    client_detections = client_detections if isinstance(client_detections, str) else ""
    if not zone:
        return JSONResponse(status_code=422, content={"error": "zone is required"})
    raw = await _read_upload(file, _MAX_IMAGE_BYTES)
    if include_objects and not await _offload(_object_detector_ready):
        return JSONResponse(
            status_code=503,
            content={
                "error": "object detector is unavailable",
                "detail": getattr(_grounder, "load_error", None),
            },
        )
    frame_img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame_img is None:
        return JSONResponse(status_code=400, content={"error": "could not decode image"})
    tracking_key = source_id or zone
    semantic_meta: dict
    captured_at = time.monotonic()
    if include_objects:
        try:
            detections = await _offload(_detect_semantic_objects, frame_img)
            _live_labels.store(
                tracking_key,
                detections,
                captured_at=captured_at,
            )
            semantic_meta = {
                "status": "fresh",
                "refreshing": False,
                "age_ms": 0,
                "error": None,
            }
        except objects_mod.ObjectDetectionUnavailable as exc:
            return JSONResponse(status_code=503, content={"error": str(exc)})
    else:
        detections, semantic_meta = _live_labels.get(
            tracking_key,
            now=captured_at,
        )
        _queue_live_label_refresh(tracking_key, frame_img.copy())
        # Refresh reservation happens after the read; reflect it immediately in
        # the response so callers can distinguish first-frame motion fallback.
        if semantic_meta["status"] in {"empty", "stale"}:
            _, semantic_meta = _live_labels.get(tracking_key, now=captured_at)
    detections = list(detections)
    detections.extend(_parse_client_detections(client_detections))
    previous = _tracking_previous_frames.get(tracking_key)
    tracks, summary, observations = _tracking.update(
        tracking_key,
        detections,
        previous,
        frame_img,
        location=zone,
        frame_seq=frame_seq if frame_seq > 0 else None,
    )
    if not summary.get("stale_frame"):
        _remember_frame(_tracking_previous_frames, tracking_key, frame_img)
    providers = sorted({
        str(getattr(detection, "source", "semantic") or "semantic")
        for detection in detections
    })
    return {
        "kind": "tracking",
        "model": "+".join(["motion-tracker", *providers]),
        "providers": providers,
        "stream_id": tracking_key,
        "frame_seq": frame_seq,
        "received_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "objects": _object_payload(detections),
        "tracks": tracks,
        "tracking": summary,
        "semantic": semantic_meta,
        "observations": observations,
    }


# --- live cameras -----------------------------------------------------------
# Start/stop the full perception pipeline on a live source (webcam / rtsp:// /
# http(s)://). Each camera runs in a background worker thread and streams events
# to the automation service just like a clip would.

@app.post("/live/start")
def live_start(body: dict):
    camera_id = str(body.get("camera_id") or body.get("zone") or "cam")
    source = str(body.get("source") or body.get("url") or "webcam")
    zone = str(body.get("zone") or camera_id)
    fps = float(body.get("fps", 1.0) or 1.0)
    events = str(body.get("events", "") or "")
    min_confidence = float(body.get("min_confidence", 0.5) or 0.5)
    if not source:
        return JSONResponse(status_code=400, content={"error": "source is required"})
    _require_allowed_source(source)
    try:
        status = _live.start(camera_id, source, zone, fps, events, min_confidence)
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {
        "ok": True,
        "object_detector": _grounder.enabled,
        "object_detector_provider": _detector_provider.provider_name,
        "grounding": _grounder.enabled,
        "live": status,
    }


@app.post("/live/stop")
def live_stop(body: dict):
    camera_id = str(body.get("camera_id") or body.get("zone") or "")
    if not camera_id:
        return JSONResponse(status_code=400, content={"error": "camera_id is required"})
    status = _live.stop_camera(camera_id)
    if status is None:
        return JSONResponse(status_code=404, content={"error": "camera not found"})
    return {"ok": True, "live": status}


@app.get("/live/status")
def live_status(camera_id: str | None = None):
    return {
        "object_detector": _grounder.enabled,
        "object_detector_provider": _detector_provider.provider_name,
        "grounding": _grounder.enabled,
        "cameras": _live.status(camera_id),
    }


def _shutdown():
    _live.stop_all()


@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
    events: str = Form(""),
    zone: str = Form(...),
    min_confidence: float = Form(0.5),
    mock: bool = Form(False),
    update_tracking: bool = Form(True),
    source_id: str = Form(""),
):
    zone = zone.strip()
    source_id = source_id.strip() if isinstance(source_id, str) else ""
    update_tracking = update_tracking if isinstance(update_tracking, bool) else True
    if not zone:
        return JSONResponse(status_code=422, content={"error": "zone is required"})
    raw = await _read_upload(file, _MAX_IMAGE_BYTES)
    if not await _offload(_object_detector_ready):
        return JSONResponse(
            status_code=503,
            content={
                "error": "object detector is unavailable",
                "detail": getattr(_grounder, "load_error", None),
            },
        )
    frame_img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if frame_img is None:
        return JSONResponse(status_code=400, content={"error": "could not decode image"})

    # Empty `events` → open-ended discovery. Otherwise targeted on the given
    # (arbitrary, caller-defined) type slugs.
    requested = [e.strip() for e in events.split(",") if e.strip()]
    discovery = not requested
    requested = [e for e in requested if not is_never_supported(e)]
    tracking_key = source_id or zone
    semantic_captured_at = time.monotonic()

    detector, used_mock = _detector(mock)
    try:
        visible_detections = await _offload(_detect_semantic_objects, frame_img)
        _live_labels.store(
            tracking_key,
            visible_detections,
            captured_at=semantic_captured_at,
        )
    except objects_mod.ObjectDetectionUnavailable as exc:
        return JSONResponse(status_code=503, content={"error": str(exc)})
    visible_objects = _object_payload(visible_detections)
    # Attribute events to the model that actually produced them: discovery runs
    # on discover_model, targeted verification on the primary model.
    model_tag = "mock" if used_mock else _cfg.model
    discover_tag = "mock" if used_mock else _cfg.discover_model

    # Persist the uploaded frame so emitted events have a resolvable snapshot_url.
    ts = datetime.now(timezone.utc)
    filename = f"upload_{ts:%Y%m%dT%H%M%S}_{ts.microsecond // 1000:03d}.jpg"
    os.makedirs(_cfg.snapshot_dir, exist_ok=True)
    path = os.path.join(_cfg.snapshot_dir, filename)
    cv2.imwrite(path, frame_img)
    frame = Frame(0, frame_img, ts, path, filename)
    previous_frame = _detect_previous_frames.get(tracking_key)
    motion_score = fusion_mod.frame_motion_score(previous_frame, frame_img)
    _remember_frame(_detect_previous_frames, tracking_key, frame_img)
    if update_tracking:
        tracks, tracking_summary, observations = _tracking.update(
            tracking_key,
            visible_detections,
            previous_frame,
            frame_img,
            location=zone,
        )
    else:
        tracks, tracking_summary, observations = [], {
            "active_tracks": 0,
            "moving_tracks": 0,
            "motion_regions": 0,
            "labels": [],
        }, []
    if tracking_summary["motion_regions"] or motion_candidates(previous_frame, frame_img):
        motion_score = max(motion_score or 0.0, 0.1)

    verdicts, emitted = [], []

    if discovery:
        t = time.perf_counter()
        try:
            def discover_and_ground():
                if previous_frame is not None and hasattr(detector, "discover_transition"):
                    found = detector.discover_transition(previous_frame, frame_img)
                else:
                    found = detector.discover(frame_img)
                fusion_mod.ground_verdicts(
                    _grounder, frame_img, found, frame_dets=visible_detections
                )
                return found

            found = await _offload(discover_and_ground)
        except Exception as e:
            return JSONResponse(status_code=502, content={"error": f"discover failed: {e}"})
        elapsed_ms = round((time.perf_counter() - t) * 1000)
        for v in found:
            if not is_supported_finding(
                v.event_type, v.grounded, motion_score, v.objects, v.detail
            ):
                continue
            verdicts.append(
                {
                    "event_type": v.event_type,
                    "detected": v.detected,
                    "confidence": round(v.confidence, 3),
                    "count": v.count,
                    "detail": v.detail,
                    "grounded": v.grounded,
                    "objects": v.objects,
                    "elapsed_ms": elapsed_ms,
                }
            )
            if v.confidence >= min_confidence:
                emitted.append(
                    emit_mod.build_event(
                        v.event_type, v, zone, frame,
                        snapshot_base_url=_cfg.snapshot_base_url, model=discover_tag,
                    )
                )
        emitted = _incidents.filter(source_id, emitted)
        return {"kind": "image", "model": discover_tag, "mock": used_mock,
                "objects": visible_objects,
                "tracks": tracks, "tracking": tracking_summary,
                "observations": observations,
                "grounding": any(v.get("grounded") is not None for v in verdicts),
                "grounding_model": _object_detector_model_name(),
                "object_detector_provider": _detector_provider.provider_name,
                "motion_score": motion_score,
                "mode": "discover", "verdicts": verdicts, "events": emitted}

    for et in requested:
        t = time.perf_counter()
        try:
            v = await _offload(detector.detect, frame_img, et)
        except Exception as e:  # surface the failure per-event, don't 500 the whole request
            verdicts.append({"event_type": et, "error": str(e)})
            continue
        elapsed_ms = round((time.perf_counter() - t) * 1000)
        verdicts.append(
            {
                "event_type": et,
                "detected": v.detected,
                "confidence": round(v.confidence, 3),
                "count": v.count,
                "detail": v.detail,
                "elapsed_ms": elapsed_ms,
            }
        )
        if v.detected and v.confidence >= min_confidence:
            emitted.append(
                emit_mod.build_event(
                    et, v, zone, frame,
                    snapshot_base_url=_cfg.snapshot_base_url, model=model_tag,
                )
            )

    emitted = _incidents.filter(source_id, emitted)
    return {"kind": "image", "model": model_tag, "mock": used_mock,
            "objects": visible_objects, "tracks": tracks,
            "tracking": tracking_summary, "observations": observations,
            "mode": "targeted",
            "verdicts": verdicts, "events": emitted}


def _thumb(frame_img, width: int = 260) -> str:
    """Downscaled base64 JPEG data URL, so the dashboard can show each sampled
    frame without needing the snapshot server running."""
    h, w = frame_img.shape[:2]
    if w > width:
        frame_img = cv2.resize(frame_img, (width, max(1, int(h * width / w))))
    ok, buf = cv2.imencode(".jpg", frame_img, [cv2.IMWRITE_JPEG_QUALITY, 70])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


@app.post("/detect_video")
async def detect_video(
    file: UploadFile = File(...),
    events: str = Form(""),
    zone: str = Form(...),
    min_confidence: float = Form(0.5),
    fps: float = Form(0.5),
    max_frames: int = Form(6),
    mock: bool = Form(False),
):
    zone = zone.strip()
    if not zone:
        return JSONResponse(status_code=422, content={"error": "zone is required"})
    raw = await _read_upload(file, _MAX_VIDEO_BYTES)
    if not _is_video(raw):
        return JSONResponse(
            status_code=400,
            content={"error": "upload an MP4, MOV, WebM, MKV or AVI video"},
        )
    if not await _offload(_object_detector_ready):
        return JSONResponse(
            status_code=503,
            content={
                "error": "object detector is unavailable",
                "detail": getattr(_grounder, "load_error", None),
            },
        )
    # Empty `events` → open-ended discovery. Otherwise targeted on the given
    # (arbitrary, caller-defined) type slugs.
    requested = [e.strip() for e in events.split(",") if e.strip()]
    discovery = not requested
    requested = [e for e in requested if not is_never_supported(e)]

    # OpenCV needs a real file path, so buffer the upload to a temp file.
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    try:
        tmp.write(raw)
        tmp.close()
        max_frames = max(1, min(int(max_frames), 20))  # hard cap on model calls
        frames = list(
            sample_frames(
                tmp.name, fps=fps, snapshot_dir=_cfg.snapshot_dir,
                limit=max_frames, save=True,
            )
        )
    except Exception as e:
        return JSONResponse(status_code=400, content={"error": f"could not read video: {e}"})
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass

    if not frames:
        return JSONResponse(status_code=400, content={"error": "no frames decoded from video"})

    detector, used_mock = _detector(mock)
    model_tag = "mock" if used_mock else _cfg.model
    discover_tag = "mock" if used_mock else _cfg.discover_model
    # The model that actually produces the emitted events depends on the mode.
    emit_tag = discover_tag if discovery else model_tag

    # Run YOLO once per sampled frame. These detections both draw all visible
    # boxes in the UI and ground the VLM findings without duplicate inference.
    try:
        visible_by_seq = {
            fr.seq: _detect_semantic_objects(fr.image)
            for fr in frames
        }
    except objects_mod.ObjectDetectionUnavailable as exc:
        return JSONResponse(status_code=503, content={"error": str(exc)})
    video_tracker = TemporalTracker()
    tracks_by_seq: dict[int, list[dict]] = {}
    previous_tracking_image = None
    for index, fr in enumerate(frames):
        motion = motion_candidates(previous_tracking_image, fr.image)
        candidates = focus_candidates(visible_by_seq[fr.seq], motion)
        tracks_by_seq[fr.seq] = video_tracker.update(
            candidates,
            index / max(float(fps), 0.01),
        )
        previous_tracking_image = fr.image

    # Run every frame (and, in targeted mode, every event type) concurrently —
    # otherwise a 6-frame clip is many sequential ~1.2s calls. Capped workers
    # keep us under hosted rate limits.
    if discovery:
        def run_pair(fr, _et):
            found = detector.discover(fr.image)
            fusion_mod.ground_verdicts(
                _grounder,
                fr.image,
                found,
                frame_dets=visible_by_seq[fr.seq],
            )
            return fr.seq, None, found
        jobs = [(fr, None) for fr in frames]
    else:
        def run_pair(fr, et):
            return fr.seq, et, detector.detect(fr.image, et)
        jobs = [(fr, et) for fr in frames for et in requested]

    # In discovery mode the model names types itself, so verdicts are collected
    # per frame as a list; in targeted mode we key by (frame, requested type).
    verdict_map: dict[tuple[int, str], object] = {}
    discovered: dict[int, list] = {}
    failures: list[Exception] = []
    with ThreadPoolExecutor(max_workers=4) as ex:
        for fut in [ex.submit(run_pair, fr, et) for fr, et in jobs]:
            try:
                seq, et, result = fut.result()
                if discovery:
                    discovered[seq] = result
                else:
                    verdict_map[(seq, et)] = result
            except Exception as exc:
                failures.append(exc)  # this (frame, event) stays missing
    if failures and len(failures) == len(jobs):
        return JSONResponse(
            status_code=502, content={"error": f"every model call failed: {failures[0]}"})

    frames_out = []
    motion_by_seq: dict[int, float | None] = {}
    previous_image = None
    for fr in frames:
        motion_by_seq[fr.seq] = fusion_mod.frame_motion_score(previous_image, fr.image)
        previous_image = fr.image
    for fr in frames:
        vs = []
        if discovery:
            for v in discovered.get(fr.seq, []):
                if not is_supported_finding(
                    v.event_type, v.grounded, motion_by_seq[fr.seq],
                    v.objects, v.detail,
                ):
                    continue
                vs.append({"event_type": v.event_type, "detected": v.detected,
                           "confidence": round(v.confidence, 3),
                           "count": v.count, "detail": v.detail,
                           "grounded": v.grounded, "objects": v.objects})
        else:
            for et in requested:
                v = verdict_map.get((fr.seq, et))
                if v is not None:
                    vs.append({"event_type": et, "detected": v.detected,
                               "confidence": round(v.confidence, 3),
                               "count": v.count, "detail": v.detail})
        frames_out.append({
            "index": fr.seq,
            "t_sec": round(fr.seq / fps, 1) if fps else fr.seq,
            "thumb": _thumb(fr.image),
            "objects": _object_payload(visible_by_seq[fr.seq]),
            "tracks": tracks_by_seq[fr.seq],
            "verdicts": vs,
        })

    # Per event type: peak-confidence frame that cleared the threshold → one
    # representative event, so a clip yields a handful of events, not dozens.
    # The set of types is whatever appeared (discovered or requested).
    if discovery:
        hits_by_type: dict[str, list] = {}
        for seq, vs in discovered.items():
            fr = next((f for f in frames if f.seq == seq), None)
            for v in vs:
                if fr is None or not is_supported_finding(
                    v.event_type, v.grounded, motion_by_seq[seq],
                    v.objects, v.detail,
                ):
                    continue
                hits_by_type.setdefault(v.event_type, []).append((fr, v))
    else:
        hits_by_type = {
            et: [(fr, verdict_map[(fr.seq, et)]) for fr in frames if (fr.seq, et) in verdict_map]
            for et in requested
        }

    summary, events_out = [], []
    for et, hits in hits_by_type.items():
        detected = [(fr, v) for fr, v in hits if v.detected and v.confidence >= min_confidence]
        peak = max(detected, key=lambda x: x[1].confidence, default=None)
        summary.append({
            "event_type": et,
            "fired": bool(detected),
            "frames_detected": len(detected),
            "frames_total": len(hits),
            "peak_confidence": round(peak[1].confidence, 3) if peak else 0.0,
            "count": peak[1].count if peak else None,
        })
        if peak:
            fr, v = peak
            events_out.append(
                emit_mod.build_event(et, v, zone, fr,
                                     snapshot_base_url=_cfg.snapshot_base_url, model=emit_tag)
            )

    grounded_any = discovery and any(
        v.grounded is not None for vs in discovered.values() for v in vs
    )
    return {
        "kind": "video", "model": emit_tag, "mock": used_mock,
        "grounding": grounded_any,
        "grounding_model": _object_detector_model_name(),
        "object_detector_provider": _detector_provider.provider_name,
        "mode": "discover" if discovery else "targeted",
        "fps": fps, "frames_analyzed": len(frames),
        "frames": frames_out, "summary": summary, "events": events_out,
    }


class CameraCreate(BaseModel):
    """Request body for POST /cameras. `source` accepts "webcam", an integer
    index string, an rtsp:// or http(s):// URL, or a handle from
    /discover/resolve. With ALLOW_LOCAL_SOURCES=1 it also takes a file path,
    ``screen[:X,Y,W,H]`` or ``window:App Name``."""

    name: str
    source: str
    zone: str
    # Sampling rate must be a positive, sane value: fps <= 0 would busy-spin the
    # worker / fire the VLM with no throttle; an absurd upper value would hammer
    # it. Out-of-range values return 422.
    fps: float = Field(default=2.0, gt=0, le=30)
    events: list[str] = []
    mock: bool = False
    # Tri-state routing control:
    #   True  → always front the source with go2rtc (falls back if it's down),
    #   False → never (direct sampling, the legacy path),
    #   None  → auto: route rtsp URLs through go2rtc when it's reachable.
    use_gateway: bool | None = None


def _require_allowed_source(source: str) -> None:
    error = source_error(source)
    if error:
        raise HTTPException(status_code=422, detail=error)


@app.post("/cameras", status_code=201)
def create_camera(body: CameraCreate):
    """Create and start a live-capture worker; returns its state object.

    When gateway routing applies, the worker samples the normalized go2rtc RTSP
    stream while the original request source is preserved as ``origin`` for
    display. Local devices (webcam / index / file) always stay direct.
    """
    if body.events and all(is_never_supported(event) for event in body.events):
        raise HTTPException(422, detail="falls cannot be detected; pick another event")
    source = body.source
    if source.startswith(onvif_mod.HANDLE_PREFIX):
        source = onvif_mod.stream_for(source) or ""
        if not source:
            raise HTTPException(422, detail="camera handle expired; resolve it again")
    _require_allowed_source(source)
    # go2rtc also runs `exec:` and `ffmpeg:` sources, and follows HTTP redirects
    # past the check above, so only an rtsp:// URL that passed it is handed over.
    should_route = body.use_gateway is not False and source.lower().startswith("rtsp://")

    sample_source = source
    origin = None
    stream_key = None
    # available() is only consulted when routing is on the table, so the direct
    # path stays untouched when go2rtc isn't in play. If routing was wanted but
    # go2rtc is unreachable — or the PUT itself fails — fall back to the direct
    # source (best-effort). The stream is keyed on a unique id, not the display
    # name, so two cameras with the same name don't collide/cross-delete.
    if should_route and gateway.available():
        candidate_key = f"{gateway.slug(body.name)}-{uuid4().hex[:6]}"
        normalized = gateway.register(candidate_key, source)
        if normalized is not None:
            sample_source = normalized
            origin = source
            stream_key = candidate_key

    # Store the stream key atomically with the camera's existence, so a DELETE
    # that lands right after create can always find and release the exact stream
    # (no window where the camera is visible but its stream key isn't recorded).
    try:
        state = _cameras.create(
            name=body.name,
            source=sample_source,
            zone=body.zone,
            fps=body.fps,
            events=body.events,
            mock=body.mock,
            origin=origin,
            gateway_stream=stream_key,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return state


@app.get("/cameras")
def list_cameras():
    return _cameras.list()


@app.get("/cameras/{cam_id}")
def get_camera(cam_id: str):
    state = _cameras.get(cam_id)
    if state is None:
        raise HTTPException(status_code=404, detail="unknown camera")
    return state


@app.post("/cameras/{cam_id}/pause")
def pause_camera(cam_id: str):
    state = _cameras.pause(cam_id)
    if state is None:
        raise HTTPException(status_code=404, detail="unknown camera")
    return state


@app.post("/cameras/{cam_id}/resume")
def resume_camera(cam_id: str):
    state = _cameras.resume(cam_id)
    if state is None:
        raise HTTPException(status_code=404, detail="unknown camera")
    return state


@app.delete("/cameras/{cam_id}", status_code=204)
def delete_camera(cam_id: str):
    # Read the camera's stream key BEFORE deleting; delete() drops the state.
    state = _cameras.get(cam_id)
    if state is None or not _cameras.delete(cam_id):
        raise HTTPException(status_code=404, detail="unknown camera")
    # Unregister the exact go2rtc stream this camera was routed through (its
    # unique stream key, not one derived from the display name, so we never
    # touch another camera's stream). Only routed cameras carry a key.
    stream_key = state.get("gateway_stream")
    if stream_key is not None:
        gateway.unregister(stream_key)  # best-effort; never raises
    return Response(status_code=204)


@app.get("/cameras/{cam_id}/latest.jpg")
def camera_latest(cam_id: str):
    if _cameras.get(cam_id) is None:
        raise HTTPException(status_code=404, detail="unknown camera")
    jpeg = _cameras.latest_jpeg(cam_id)
    if jpeg is None:
        raise HTTPException(status_code=404, detail="no frame sampled yet")
    return Response(content=jpeg, media_type="image/jpeg")


@app.get("/cameras/{cam_id}/stream.mjpg")
async def camera_stream(cam_id: str):
    """Persistent low-latency preview stream.

    The browser keeps one connection open and receives each newly captured
    JPEG, avoiding cache-busted polling and duplicate HTTP requests.
    """
    if _cameras.get(cam_id) is None:
        raise HTTPException(status_code=404, detail="unknown camera")

    async def frames():
        previous = None
        while _cameras.get(cam_id) is not None:
            jpeg = _cameras.latest_jpeg(cam_id)
            if jpeg is not None and jpeg != previous:
                previous = jpeg
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(jpeg)).encode()
                    + b"\r\n\r\n"
                    + jpeg
                    + b"\r\n"
                )
            await asyncio.sleep(0.03)

    return StreamingResponse(
        frames(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-store, no-cache, must-revalidate",
            "Pragma": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


class SignRequest(BaseModel):
    """Request body for POST /sign."""

    path: str


@app.post("/sign")
def sign_url(body: SignRequest) -> dict[str, str]:
    """A short-lived URL for one stream or image, for use in an <img>."""
    if not _SIGNABLE.fullmatch(body.path):
        raise HTTPException(status_code=422, detail="that path cannot be signed")
    return {"path": sign_path(body.path)}


@app.get("/snapshots/{name}")
def snapshot(name: str) -> FileResponse:
    path = Path(_cfg.snapshot_dir).resolve() / name
    if not _SIGNABLE.fullmatch(f"/snapshots/{name}") or not path.is_file():
        raise HTTPException(status_code=404, detail="unknown snapshot")
    return FileResponse(path, media_type="image/jpeg")


class ResolveRequest(BaseModel):
    """Request body for POST /discover/resolve."""

    xaddr: str
    username: str
    password: str
    profile_index: int = 0


@app.get("/discover")
def discover_cameras(timeout: float = Query(4.0, gt=0, le=15)):
    """WS-Discovery probe for ONVIF cameras on the LAN. Best-effort: missing
    ONVIF deps or an empty LAN both yield {"cameras": []} — never a 500.

    ``timeout`` is clamped to (0, 15] so an out-of-range value (e.g. ?timeout=inf)
    returns 422 instead of tying up a worker on an unbounded WS-Discovery wait."""
    try:
        cameras = onvif_mod.discover(timeout)
    except Exception as e:  # optional deps / probe failure — degrade to empty
        print(f"  ! /discover failed: {e}", file=sys.stderr)
        cameras = []
    return {"cameras": cameras}


@app.post("/discover/resolve")
def resolve_camera(body: ResolveRequest):
    """Resolve an ONVIF camera's stream via GetStreamUri. Returns a short-lived
    handle for POST /cameras, not the URL, which carries the password.
    Bad creds / unreachable host / missing ONVIF deps → 400 with a detail."""
    try:
        rtsp_url = onvif_mod.resolve_stream(
            body.xaddr, body.username, body.password, body.profile_index
        )
    except Exception as e:
        message = gateway.redact(str(e))
        if body.password:
            message = message.replace(body.password, "***")
        raise HTTPException(status_code=400, detail=f"could not resolve stream: {message}")
    return {"handle": onvif_mod.remember_stream(rtsp_url), "url": gateway.redact(rtsp_url)}


def main():
    import uvicorn

    port = int(os.getenv("PERCEPTION_PORT", "8008"))
    uvicorn.run(app, host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
