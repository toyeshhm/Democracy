r"""Record the run that the dashboard plays back at /demo.

Real code, real order, no live camera: each clip goes frame by frame through
the perception service's /detect route (the vision model plus local YOLO), the
events it returns are posted to a real automation service, and everything both
services answered is written to dashboard/public/recording/.

Nothing is sent anywhere else. The automation service starts with an empty
Composio key and no MCP server, so an outside step fails the way it does on a
fresh install, and it gets a throwaway database.

Needs ffmpeg, and both services' requirements in one environment:

    uv pip install --python perception/.venv/bin/python \
        -r perception/requirements.txt -r automation/requirements.txt
    NVIDIA_API_KEY=... perception/.venv/bin/python scripts/record_demo.py
    perception/.venv/bin/python scripts/record_demo.py --mock --out /tmp/rec

Any OpenAI-compatible vision model works. The published run used Qwen2.5-VL 7B in
Ollama, copied under a new name with num_ctx 16384 because a before-and-after
pair does not fit Ollama's default window:

    VLM_BASE_URL=http://127.0.0.1:11434/v1 VLM_API_KEY=ollama VLM_MODEL=qwen2.5vl:7b-16k \
        perception/.venv/bin/python scripts/record_demo.py
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import requests

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "dashboard" / "public" / "recording"
AUTOMATION_PORT = 8100
PERCEPTION_PORT = 8108
AUTOMATION = f"http://127.0.0.1:{AUTOMATION_PORT}"
PERCEPTION = f"http://127.0.0.1:{PERCEPTION_PORT}"
TRACK_FPS = 5.0
MAX_REQUESTS = 150
ATTEMPTS = 4  # only for a failed API call, never for a dull answer

CC_BY = {"licence": "CC BY 4.0", "licence_url": "https://creativecommons.org/licenses/by/4.0/"}
CLIPS: list[dict[str, Any]] = [
    {
        "file": "06_warehouse_corner_cctv.mp4",
        "slug": "warehouse-aisle",
        "name": "Warehouse aisle",
        "zone": "warehouse_aisle",
        "fps": 0.5,
        "credit": {
            "title": "Warehouse_026, Camera_0000",
            "author": "NVIDIA Physical AI Smart Spaces",
            "source_url": "https://huggingface.co/datasets/nvidia/PhysicalAI-SmartSpaces",
            **CC_BY,
        },
    },
    {
        "file": "16_retailaction_take.mp4",
        "slug": "store-cooler",
        "name": "Store cooler",
        "zone": "store_cooler",
        "fps": 1.0,
        "credit": {
            "title": "RetailAction, rank0_video",
            "author": "Standard Cognition Corp.",
            "source_url": "https://huggingface.co/datasets/Voxel51/RetailAction",
            "licence": "Standard.AI Dataset License",
            "licence_url": "/recording/NOTICE.txt",
        },
    },
    {
        "file": "11_warehouse_loading_dock.mp4",
        "slug": "loading-dock",
        "name": "Loading dock",
        "zone": "loading_dock",
        "fps": 0.5,
        "credit": {
            "title": "Amazon warehouse BHX4 loading docks 2",
            "author": "domdomegg, Wikimedia Commons",
            "source_url": "https://commons.wikimedia.org/wiki/File:Amazon_warehouse_BHX4_loading_docks_2.webm",
            **CC_BY,
        },
    },
]

INVENTORY = {"sku": "cooler-item", "name": "Cooler item", "quantity": 24, "location": "store_cooler"}
WORKFLOWS: list[dict[str, Any]] = [
    {
        "id": "wf_alert_lead",
        "name": "Tell the shift lead",
        "enabled": True,
        "trigger": {"event_type": "*", "min_confidence": 0.5, "cooldown_sec": 0},
        "steps": [
            {"id": "s1", "type": "condition", "config": {"expression": "payload.grounded == true"}},
            {
                "id": "s2",
                "type": "composio",
                "config": {
                    "action": "slack_message",
                    "channel": "#shift-leads",
                    "text": "{{event.event_type}} in {{event.location}}: {{event.payload.detail}}",
                },
            },
        ],
    },
    {
        "id": "wf_cooler_count",
        "name": "Take one off the cooler count",
        "enabled": True,
        "trigger": {
            "event_type": "item_removed_from_shelf",
            "zone": "store_cooler",
            "min_confidence": 0.5,
            "cooldown_sec": 0,
        },
        "steps": [{"id": "s1", "type": "inventory_adjust", "config": {"sku": "cooler-item", "delta": -1}}],
    },
]


def call(method: str, url: str, **kwargs: Any) -> Any:
    response = requests.request(
        method, url, headers={"Authorization": f"Bearer {os.environ['API_TOKEN']}"}, timeout=120, **kwargs
    )
    if not response.ok:
        raise RuntimeError(f"{method} {url} -> {response.status_code} {response.text[:300]}")
    return response.json()


def wait_until(check: Callable[[], bool], what: str, seconds: float = 90) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            if check():
                return
        except requests.ConnectionError:
            pass
        time.sleep(0.3)
    raise RuntimeError(f"timed out waiting for {what}")


@contextmanager
def automation_service(work: Path) -> Iterator[None]:
    # A hand-written environment: no inherited keys. The empty values also stop
    # automation/.env from supplying them, since it never overrides a set name.
    env = {
        "PATH": os.environ["PATH"],
        "HOME": os.environ["HOME"],
        "API_TOKEN": os.environ["API_TOKEN"],
        "AUTOMATION_DB": str(work / "automation.db"),
        "COMPOSIO_API_KEY": "",
        "MCP_SERVER_URL": "",
        "MCP_SERVER_TOKEN": "",
        "NVIDIA_API_KEY": "",
        "VLM_API_KEY": "",
    }
    process = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "main:app", "--host", "127.0.0.1",
         "--port", str(AUTOMATION_PORT), "--log-level", "warning"],
        cwd=ROOT / "automation", env=env,
    )
    try:
        wait_until(
            lambda: process.poll() is not None or requests.get(f"{AUTOMATION}/health", timeout=2).ok, "automation"
        )
        if process.poll() is not None:
            raise RuntimeError(f"automation did not start, or port {AUTOMATION_PORT} is already in use")
        yield
    finally:
        process.terminate()
        process.wait(timeout=10)


def perception_service() -> Any:
    """Run perception.server in this process, so its model calls can be counted."""
    import uvicorn

    from perception import server

    app = uvicorn.Server(uvicorn.Config(server.app, host="127.0.0.1", port=PERCEPTION_PORT, log_level="warning"))
    threading.Thread(target=app.run, daemon=True).start()
    wait_until(lambda: app.started, "perception", 900)  # the first run downloads the YOLO weights
    return server


def tap(detector: Any) -> list[dict[str, Any]]:
    """Note each request and what the model claimed, before grounding judges it."""
    from perception.vlm import extract_json_array

    calls: list[dict[str, Any]] = []
    for name in ("discover", "discover_transition"):
        original = getattr(detector, name)

        def wrapped(*images: Any, _original: Callable[..., Any] = original) -> Any:
            if len(calls) >= MAX_REQUESTS:
                raise RuntimeError(f"stopped at {MAX_REQUESTS} requests")
            entry: dict[str, Any] = {"claims": [], "readable": True}
            calls.append(entry)
            found = _original(*images)
            entry["claims"] = [
                {"event_type": v.event_type, "confidence": round(v.confidence, 3), "detail": v.detail}
                for v in found
            ]
            return found

        setattr(detector, name, wrapped)
    if hasattr(detector, "_chat"):
        chat = detector._chat

        def heard(*args: Any, **kwargs: Any) -> str:
            text: str = chat(*args, **kwargs)
            calls[-1]["readable"] = extract_json_array(text) is not None
            return text

        detector._chat = heard
    return calls


def web_copy(source: Path, out: Path, slug: str) -> Path:
    """The copy visitors see is also the one perception reads."""
    video = out / f"{slug}.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(source), "-an", "-vf", "scale='min(1280,iw)':-2",
         "-c:v", "libx264", "-preset", "slow", "-crf", "27", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(video)],
        check=True,
    )
    return video


def frames(video: Path, fps: float) -> Iterator[tuple[float, np.ndarray]]:
    capture = cv2.VideoCapture(str(video))
    native = capture.get(cv2.CAP_PROP_FPS)
    step = max(1, round(native / fps))
    index = 0
    while True:
        ok, image = capture.read()
        if not ok:
            break
        if index % step == 0:
            yield round(index / native, 3), image
        index += 1
    capture.release()


def track(server: Any, video: Path, slug: str) -> list[dict[str, Any]]:
    """The live overlay's tracker, on clip time instead of wall-clock time."""
    from perception.tracking import TrackingManager

    manager = TrackingManager()
    previous = None
    out = []
    for t, image in frames(video, TRACK_FPS):
        detections = server._detect_semantic_objects(image)
        tracks, _, _ = manager.update(slug, detections, previous, image, timestamp=t, emit_observation=False)
        previous = image
        # Trails are not drawn on the live overlay and would triple the file.
        out.append({"t": t, "tracks": [{k: v for k, v in item.items() if k != "trail"} for item in tracks]})
    return out


def detect(server: Any, image: np.ndarray, clip: dict[str, Any], mock: bool) -> dict[str, Any]:
    from perception.vlm import encode_jpeg

    before = server._detect_previous_frames.get(clip["slug"])
    for attempt in range(1, ATTEMPTS + 1):
        try:
            result: dict[str, Any] = call(
                "POST", f"{PERCEPTION}/detect",
                files={"file": ("frame.jpg", encode_jpeg(image), "image/jpeg")},
                data={"zone": clip["zone"], "source_id": clip["slug"], "min_confidence": "0.5",
                      "update_tracking": "false", "mock": str(mock).lower()},
            )
            return result
        except RuntimeError as error:
            if attempt == ATTEMPTS:
                raise
            print(f"  ! attempt {attempt} failed: {error}", file=sys.stderr)
            # The failed call already stored this frame as the one to compare with.
            if before is None:
                server._detect_previous_frames.pop(clip["slug"], None)
            else:
                server._detect_previous_frames[clip["slug"]] = before
            time.sleep(20 * attempt)
    raise AssertionError("unreachable")


def record_clip(server: Any, clip: dict[str, Any], out: Path, calls: list[dict[str, Any]], mock: bool) -> dict[str, Any]:
    from perception.capture import CameraState

    print(f"{clip['name']} ({clip['file']})")
    video = web_copy(ROOT / "sample_data" / clip["file"], out, clip["slug"])
    tracked = track(server, video, clip["slug"])
    checks, event_times, size = [], {}, (0, 0)
    last = datetime.now(timezone.utc)
    for t, image in frames(video, clip["fps"]):
        size = (image.shape[1], image.shape[0])
        if t == 0:
            cv2.imwrite(str(out / f"{clip['slug']}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 80])
        last = datetime.now(timezone.utc)
        result = detect(server, image, clip, mock)
        for event in result["events"]:
            call("POST", f"{AUTOMATION}/events", json=event)
            event_times[event["event_id"]] = t
        checks.append({"t": t, **calls[-1], "kept": [v["event_type"] for v in result["verdicts"]]})
        print(f"  {t:5.1f}s claims={calls[-1]['claims']} kept={checks[-1]['kept']} events={len(result['events'])}")
    camera = CameraState(
        id=f"cam_{secrets.token_hex(4)}", name=clip["name"], source=clip["file"], zone=clip["zone"],
        fps=clip["fps"], mock=mock, status="offline", last_frame_at=last,
        frames_sampled=len(checks), events_emitted=len(event_times),
    )
    return {
        "camera": camera.to_dict(),
        "video": f"/recording/{video.name}",
        "poster": f"/recording/{clip['slug']}.jpg",
        "width": size[0],
        "height": size[1],
        "credit": clip["credit"],
        "frames": tracked,
        "checks": checks,
        "event_times": event_times,
    }


def keep_used_snapshots(out: Path, events: list[dict[str, Any]]) -> None:
    used = {Path(event["snapshot_url"]).name for event in events}
    for path in (out / "snapshots").glob("*.jpg"):
        if path.name not in used:
            path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mock", action="store_true", help="stub verdicts, no API calls; needs --out")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    out: Path = args.out.resolve()
    if args.mock and out == DEFAULT_OUT:
        parser.error("a mock run must not replace the published recording; pass --out")
    if out.exists() and not (out / "recording.json").exists():
        parser.error(f"{out} exists and is not a recording, so it will not be replaced")

    sys.path.insert(0, str(ROOT))
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "recording"
        work.mkdir()
        # A relative snapshot folder makes perception write the URLs the site serves.
        os.environ.update(
            API_TOKEN=secrets.token_urlsafe(24), SNAPSHOT_BASE_URL="/recording", SNAPSHOT_DIR="snapshots",
            YOLO_MODEL=str(ROOT / "yolo11m.pt"), HAND_POSE_MODEL=str(ROOT / "yolo11n-pose.pt"),
        )
        os.chdir(work)
        with automation_service(Path(tmp)):
            server = perception_service()
            if not server._object_detector_ready():
                raise RuntimeError(f"YOLO did not load: {server._grounder.load_error}")
            detector, _ = server._detector(args.mock)
            calls = tap(detector)
            call("PUT", f"{AUTOMATION}/inventory/{INVENTORY['sku']}", json=INVENTORY)
            for workflow in WORKFLOWS:
                call("POST", f"{AUTOMATION}/workflows", json=workflow)
            started = datetime.now(timezone.utc)
            clips = [record_clip(server, clip, work, calls, args.mock) for clip in CLIPS]
            wait_until(
                lambda: all(run["status"] != "running" for run in call("GET", f"{AUTOMATION}/runs")), "runs to finish"
            )
            events = call("GET", f"{AUTOMATION}/events?limit=1000")
            recording = {
                "recorded_at": started.isoformat(),
                "mock": args.mock,
                "reasoner": "mock" if args.mock else server._cfg.discover_model,
                "detector": Path(server._cfg.yolo_model).stem,
                "requests": len(calls),
                "clips": clips,
                "events": events,
                "runs": call("GET", f"{AUTOMATION}/runs?limit=1000"),
                "workflows": call("GET", f"{AUTOMATION}/workflows"),
                "inventory": call("GET", f"{AUTOMATION}/inventory"),
                "status": call("GET", f"{AUTOMATION}/status"),
            }
        keep_used_snapshots(work, events)
        shutil.copy(ROOT / "sample_data" / "RETAILACTION_NOTICE.txt", work / "NOTICE.txt")
        (work / "recording.json").write_text(json.dumps(recording, separators=(",", ":")) + "\n")
        os.chdir(ROOT)
        # Only a finished recording replaces the last one.
        shutil.rmtree(out, ignore_errors=True)
        shutil.copytree(work, out)
    size = sum(path.stat().st_size for path in out.rglob("*") if path.is_file())
    print(f"{out}: {size / 1e6:.1f} MB, {len(events)} events, {len(recording['runs'])} runs, "
          f"{0 if args.mock else len(calls)} model requests")


if __name__ == "__main__":
    main()
