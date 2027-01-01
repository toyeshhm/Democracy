# Democracy

> Any security camera, turned into an agent that sees an incident and does the
> follow-up work on its own.

Democracy watches a space through an ordinary security camera, understands what
is happening, and reacts by driving real software: updating spreadsheets,
saving files to Drive, calling MCP tools, and posting to Slack.

- [The problem](#the-problem)
- [What it does](#what-it-does)
- [Demo](#demo)
- [How it works](#how-it-works)
- [Features](#features)
- [Built with](#built-with)
- [Architecture](#architecture)
- [Getting started](#getting-started)
- [Configuration](#configuration)
- [Testing](#testing)
- [Roadmap](#roadmap)
- [Team](#team)

## The problem

Every shop, warehouse, and lobby already runs cameras. They record everything
and act on nothing. Someone still has to watch a wall of monitors, or scrub the
footage after the incident already happened, and then do the work by hand: file
the facilities ticket, update the inventory sheet, reorder the stock, message
the manager. Usually no one is watching, so the spill sits, the shelf stays
empty, and the hazard goes unlogged until it turns into a problem.

The follow-up is the bottleneck. It has to happen every time, within seconds,
and today a person has to be watching for it to happen at all. Structured APIs,
workflow actions, and local inventory updates can handle that follow-up reliably.

## What it does

Democracy closes the gap. It watches a space, names what it sees, and runs the
response as an ordered set of steps.

A configured camera emits grounded events, and user-created workflows decide
which external or local actions run. New installations start with no cameras,
inventory, workflows, events, runs, or linked-account claims.

## Demo

Point a camera at the space. Perception runs each frame through NVIDIA's vision
reasoner, and the moment it sees a spill or an empty shelf the workflow engine
fires: Composio can write the row to Google Sheets, the manager gets a Slack
message, and persisted inventory can update locally. Every step streams into
the dashboard as it happens.

Run it with `make up`, configure a camera and workflow, then open the dashboard.
The Testing page can exercise the real configured services without inserting
sample records into a fresh installation.

Mock detection is an explicit testing mode only. Production inference requires
an NVIDIA-compatible model endpoint, and external actions require a confirmed
Composio execution result.

## How it works

```
video
  -> cached local detector (YOLO11m by default; RF-DETR optional)
  -> MediaPipe hand landmarks + server pose fallback + motion tracking
  -> stable box IDs, lifecycle state, direction, speed, and trails
  -> NVIDIA vision reasoner on NIM (independent slower path)
  -> event normalizer + configured local-detector grounding
  -> POST /events
  -> workflow engine (trigger match, dedup/cooldown)
  -> workflow steps: Composio + MCP + inventory + conditions
  -> live runs view in the dashboard
```

Perception samples frames from any camera and asks NVIDIA's vision reasoner what
is going on. The model names events on its own, like `spill`, `blocked_exit`,
`overcrowding`, or `missing_ppe`, instead of choosing from a fixed list, and each
one is cross-checked against the configured local detector so the confidence
you see is grounded rather than guessed. YOLO11m is the production default;
RF-DETR can be evaluated behind the same detection contract.

Every event flows into a workflow engine. You compose automations visually: a
trigger (event type, zone, confidence, cooldown) and an ordered list of steps.
Steps call Composio for Drive, Sheets, and Slack, invoke configured MCP tools,
or adjust persisted inventory. A live dashboard shows
every detection and workflow run step by step.

## Features

- **Open-ended perception:** the model names events itself, so the system is not
  limited to a handful of hard-coded classes.
- **Grounded confidence:** VLM findings are fused with a local object detector, and
  physical interactions also need visible motion between frames before they fire.
  Fall detection is not supported.
- **Live temporal tracking:** people remain visible while stationary; browser
  cameras use MediaPipe hand landmarks while a server-side pose model provides
  the fallback. Moving bottles, phones, and other known objects keep semantic
  labels, while OpenCV motion regions follow anything outside the local models'
  class list. Tentative and overlapping detections are suppressed, confirmed
  tracks survive short occlusions, and the overlay updates without waiting for
  the slower vision-language request.
- **Visual workflow builder:** drag-and-connect nodes for triggers and steps, or
  describe the automation in plain English and let the NVIDIA Nemotron builder
  draft it for you.
- **Fail-closed actions:** external calls report failure instead
  of silently claiming success, so the run log reflects what actually happened.
- **Durable runtime:** cooldown claims and inventory counts live in SQLite and
  survive restarts, so a camera cannot fire the same incident twice.
- **Scheduled workflows:** cron triggers and 24-hour event digests, not just
  live reactions.
- **Bring your own camera:** a go2rtc gateway plus ONVIF auto-discovery connect
  Hikvision, Dahua, Amcrest, Reolink, and other ONVIF cameras. Scan the LAN, pick
  a camera, connect. Camera streams remain local; when a hosted vision reasoner
  is configured, sampled frames are sent to that provider for semantic analysis.
  Self-host the reasoner to keep that analysis on the local network too.

## Built with

- **NVIDIA** vision reasoning on NIM (the Cosmos physical-AI reasoner where GPUs
  are available, a Nemotron vision-language model on hosted inference), plus
  **Ultralytics YOLO** by default or optional **RF-DETR** for local grounding.
- **MediaPipe Tasks Vision** for browser-side hand landmarks, with server-side
  pose and OpenCV motion fallbacks.
- **Composio** for Drive, Sheets, and Slack.
- **FastAPI** and SQLite for the workflow engine, **React** and **Vite** for the
  dashboard, **OpenCV** for frame sampling.

## Architecture

Three services talk over one HTTP event contract, so each half can run and be
tested on its own.

```
perception/    video to vision-reasoner detections to events (Python)
automation/    events to triggers to deterministic workflow actions (FastAPI)
dashboard/     live event feed, workflow builder, and run activity (React)
shared/        event and workflow schemas, the contract between the halves
demo/          placeholder (mock) events
sample_data/   evaluation clips, with their sources and licences
deploy/        Docker images and the edge camera-gateway bundle
```

Perception runs at the edge, next to the camera. Local grounding and tracking
stay beside the camera. A configured hosted vision reasoner receives sampled
frames; a self-hosted reasoner keeps the complete video path local. Small event
payloads are posted to the automation service, which can live anywhere. See
[PLAN.md](PLAN.md) for the full architecture and
[docs/CAMERA_INTEGRATION.md](docs/CAMERA_INTEGRATION.md) for how cameras connect.

## Getting started

You need Docker and Docker Compose. For local development without Docker, use
Node 22 or newer for the dashboard and Python 3.11 or newer for the services.

```bash
cp .env.example .env   # then set API_TOKEN in it
make up       # build and supervise dashboard, automation, and perception
make logs     # follow all service logs
make down
```

Docker Compose health-checks each service and restarts failures. The automation
database lives in the named `automation-data` volume, including durable workflow
cooldown claims and inventory counts, so restarts do not reset them. Enable the
optional LAN camera gateway with
`docker compose --profile camera-gateway up --build -d`. The gateway listens on
127.0.0.1 only, so use it with perception run directly on the same machine.

Open http://localhost:5173 and sign in with your `API_TOKEN`. Ports are published
on 127.0.0.1 only.

## Configuration

Democracy starts empty and fails closed when required services or credentials
are unavailable. Copy each `.env.example` and configure the deployment:

- `.env` (Docker Compose): `API_TOKEN` and `CORS_ORIGINS` for both services.
  Without Docker, set the same `API_TOKEN` in `automation/.env` and
  `perception/.env`.
- `perception/.env`: `NVIDIA_API_KEY` for the vision reasoner.
  `OBJECT_DETECTOR_PROVIDER` selects `yolo` (the default) or the separately
  installed `rfdetr` adapter. `YOLO_MODEL`, `YOLO_CONF`, and `YOLO_IMGSZ` tune
  the default accuracy/latency tradeoff. `--mock` is explicit test mode only.
- `automation/.env`: `COMPOSIO_API_KEY` for Drive, Sheets, and Slack.
- `dashboard/.env`: `VITE_AUTOMATION_URL` and `VITE_PERCEPTION_URL` point the UI
  at the two backends. The pinned MediaPipe asset URLs have optional overrides
  for self-hosted or air-gapped deployments.

Every API route except `/health` needs `Authorization: Bearer $API_TOKEN`, and
with no token set the services refuse everything. The console asks for the token
at sign-in and keeps it in the browser tab's `sessionStorage`. Images and streams
use signed URLs that expire in two minutes. One shared token is not per-user
access control, so add that before exposing a deployment to other people.

Over the API, camera sources are limited to device indexes and `rtsp`/`http(s)`
URLs that are not loopback, link-local or cloud metadata addresses. Set
`ALLOW_LOCAL_SOURCES=1` in `perception/.env` to allow files, screen and window
capture too. HTTP redirects are not followed, and only `rtsp` sources go through
go2rtc. The check covers the address you enter: an RTSP redirect, an HLS
playlist that points elsewhere, or a DNS name that changes its answer can still
reach other hosts, so add only cameras you trust.

See [perception/OPTIONAL_VISION_BACKENDS.md](perception/OPTIONAL_VISION_BACKENDS.md)
for isolated dependency lanes, reproducible detector benchmarks, and promotion
gates for RF-DETR, SAHI, dedicated MediaPipe workers, and Grounded SAM 2.

## Testing

```bash
make check
```

The first run creates an isolated `.venv-check` with only the Python packages the
automation and perception suites need, and installs the dashboard's packages. It
needs Python, Node and Docker Compose. The check runs both Python suites, the
dashboard interaction tests, the production dashboard build, and Docker Compose
configuration validation.

These checks stay external on purpose and are not reported as verified by the
local suite:

- a physical ONVIF/RTSP camera on the same LAN;
- live third-party MCP destinations;
- Composio tool execution with linked destination accounts.

## Roadmap

- Package perception and the go2rtc gateway as a single edge bundle for a
  mini-PC or Raspberry Pi in the shop.
- Add the cloud-camera bridges (Wyze, Nest, Ring) behind the same gateway.
- Run the Cosmos physical-AI reasoner self-hosted on a GPU box once one is
  available, in place of the hosted vision-language fallback.
- Secret storage for camera and destination credentials.
