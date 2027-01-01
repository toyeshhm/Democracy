# perception

Video in → cached local object detection + hand landmarks + motion tracking → vision reasoning → events out.

Samples frames from a webcam, RTSP stream, or clip. A fast local path returns
cached object boxes, hand regions, and generic movement fallbacks with stable
IDs, lifecycle state, speed, direction, and trails. Browser cameras send
MediaPipe hand landmarks to `/track`; server-side pose remains the fallback for
RTSP, clips, and unavailable browser assets. A separate NVIDIA
vision-language path names higher-level incidents,
normalizes them into the [shared event schema](../shared/event_schema.json), and
POSTs actionable incident starts to `automation/`'s `/events` endpoint.

## Run

One-time setup (from inside `perception/`):

```bash
cd perception
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # set API_TOKEN; fill in NVIDIA_API_KEY (or use --mock)
```

YOLO is the default local object detector. RF-DETR is an optional alternative
and is kept out of the core install:

```bash
pip install -r requirements-rfdetr.txt
# in .env: OBJECT_DETECTOR_PROVIDER=rfdetr
```

All API requests and camera workers reuse one detector instance, so adding
camera streams does not load another copy of the model weights.

Optional backends deliberately use isolated environments. See
[OPTIONAL_VISION_BACKENDS.md](OPTIONAL_VISION_BACKENDS.md) before installing
tracking, SAHI, MediaPipe Python, RF-DETR, or Grounded SAM 2 dependencies.

Run everything from the repo root (`Democracy/`), not from `perception/`,
because `perception` has to be importable as a package. Keep the venv activated:

```bash
cd ..                                   # back to Democracy/ (repo root)
source perception/.venv/bin/activate    # if not already active

# Offline smoke test, no API key, no camera:
python -m perception.make_test_clip --out demo/synthetic.mp4
python -m perception --source demo/synthetic.mp4 --zone zone_b --mock \
  --events spill,person_count,safety_violation,foot_traffic --dump out.jsonl

# Real detection against a clip, POSTing to automation/:
python -m perception --source demo/spill.mp4 --zone zone_b

# Live webcam:
python -m perception --source webcam --zone zone_a

# Any visible camera viewer: capture the primary display, or only
# the app's X,Y,width,height region. Run perception on macOS, not in Docker,
# and grant the terminal Screen Recording permission when prompted.
python -m perception --source screen --zone security_camera
python -m perception --source "screen:120,180,1280,720" --zone security_camera
python -m perception --source "window:Camera Viewer" --zone security_camera
# ...or crop out the app's own toolbars, keeping only the video feed. X,Y,W,H
# are pixels in the captured window's own space (measure them off a screenshot
# of that window — top-left origin, no need to know its on-screen position).
python -m perception --source "window:Camera Viewer:0,80,1280,600" --zone security_camera

# Detect API for the dashboard Testing page:
python -m perception.server                 # http://localhost:8008
# (equivalently: uvicorn perception.server:app --port 8008 --app-dir .)

```

The server binds 127.0.0.1, needs `API_TOKEN` on every route but `/health`, and
serves saved frames at `/snapshots/<name>.jpg`. The `--source screen` and
`window:` commands above are the CLI; to add such sources (or files) through the
API, set `ALLOW_LOCAL_SOURCES=1`.

`.env` is loaded automatically by absolute path, so the commands above pick up
your `NVIDIA_API_KEY` from any working directory.

## Files

| File | Role |
|---|---|
| `sampler.py` | OpenCV capture; frame skipping (files) or wall-clock gating (live); saves JPEGs to `snapshots/` |
| `detector_factory.py` | Selects and shares the configured local detector provider |
| `objects.py` | Local YOLO inference, device selection, and normalized per-object boxes |
| `rfdetr_detector.py` | Lazy optional RF-DETR adapter using the same detection contract |
| `hands.py` | Server-side pose fallback that grounds confident wrist/hand regions |
| `live_labels.py` | Bounded per-camera asynchronous semantic cache for nonblocking live tracking |
| `tracking.py` | Per-source temporal IDs, semantic-motion fusion, trails, observations, and incident lifecycle gating |
| `vlm.py` | `VLMDetector` (Cosmos 3 via NIM) + `MockDetector` (offline); defensive JSON extraction that strips `<think>…</think>` |
| `prompts.py` | One prompt per event type; all return `{detected, confidence, count, detail}` |
| `emit.py` | Builds schema-valid events (validates via `jsonschema`), POSTs or dumps JSONL |
| `pipeline.py` | Orchestration + `TrafficAggregator` |
| `server.py` | Fast `/track`, semantic `/detect`, video analysis, and camera-control HTTP APIs |
| `__main__.py` | CLI |
| `source_policy.py` | Which camera sources the API accepts |
| `snapshot_server.py` | Old loopback-only frame host; `server.py` now serves snapshots |
| `make_test_clip.py` | Synthetic clip generator for offline tests |

## Notes / decisions

- **Model** is configurable (`VLM_MODEL` / `--model`). Default is
  `nvidia/nemotron-nano-12b-v2-vl`, a Nemotron-VL model verified working on
  hosted inference (build.nvidia.com); it reads frames and returns our JSON
  verdict. NVIDIA's Cosmos physical-AI reasoner (`nvidia/cosmos-reason2-8b`)
  is the intended primary, but it 404s on hosted inference for our account.
  It needs a self-hosted NIM container / GPU access. Point `VLM_BASE_URL` at
  that NIM and set `VLM_MODEL=nvidia/cosmos-reason2-8b` once GPUs are
  available. The NIM call is OpenAI-compatible chat-completions with a base64
  image part, so any of these drop in without code changes.
- **`foot_traffic` is derived from `person_count`** over a sliding window
  (`--traffic-window`, default 30s), not a separate per-frame model call,
  since throughput is inherently temporal. A `foot_traffic` prompt still exists in
  `prompts.py` if you want per-frame throughput instead.
- **Live tracking:** detections start as tentative, become visible after
  confirmation, survive a one-second occlusion as `lost`, then end once. The
  event feed receives `started`, `updated`, and `ended` lifecycle updates using
  one stable key per stream and category instead of a new row per frame.
- **Dedup:** `/track` emits observation updates on a stable observation key;
  `/detect` emits one actionable event when an incident starts and rearms only
  after it clears. Automation also rejects duplicate event IDs before starting
  workflows. `--cooldown` remains available for standalone CLI runs.
- **`--mock`** produces deterministic verdicts from a frame hash so the whole
  pipeline runs with no API key. Use it to develop against `automation/` and
  the dashboard before touching credits.
