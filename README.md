<p align="center"><img src="dashboard/public/social.jpg" alt="A model shop on a cutting mat, lit from inside, next to the words Give every camera a job." width="100%"></p>

# Democracy

[![check](https://github.com/toyeshhm/Democracy/actions/workflows/check.yml/badge.svg)](https://github.com/toyeshhm/Democracy/actions/workflows/check.yml)

Point Democracy at the cameras you already have. When one sees a problem, it runs the steps you set: post to Slack, add a row to a sheet, change a stock count, or call an MCP tool.

**[See it at democracy-dashboard-sooty.vercel.app](https://democracy-dashboard-sooty.vercel.app)**, or go straight to a [recorded run](https://democracy-dashboard-sooty.vercel.app/demo).

Most security cameras record everything and do nothing about it. Someone has to be watching when the jar breaks, then write it up by hand. Democracy does the watching and the writing up, and keeps a log of what it did and what failed.

It is not a safety system. It can miss things and get them wrong, and it does not detect falls.

## What it does

![The recorded run in the console: a store cooler clip with the detector's boxes, and the two findings beside it, one marked wrong](docs/images/overview.png)

**Watches for what you name.** Type an event in your own words, such as `spill`, `blocked_exit` or `missing_ppe`, and a vision model checks frames from that camera for it. There is no fixed list of classes.

**Checks its own guesses.** Name nothing and the vision model says what it sees. A local object detector then looks at the same frame, and a finding is dropped unless the detector sees at least one thing it names. A person counts, so an invented object next to a real person can still get through, and so can an invented action. In the recorded run at `/demo`, 1 of the 2 findings is wrong, because a shopper was standing at a cooler that was still shut. The detector knows 80 everyday objects and no spills, so name a spill if you want to hear about one.

**Runs your workflow.** Pick what to react to (event, zone, confidence, cooldown), then line up the steps. Drag them together in the builder, or describe what you want and edit the draft.

![Two workflows, each with its trigger and its steps](docs/images/workflow.png)

**Says when a step failed.** A step counts as done only after the other service confirms it. Otherwise the run shows the error.

![One run, step by step](docs/images/run.png)

**Runs on a clock too.** A workflow can start from a cron schedule and report on the last 24 hours of events.

**Finds your cameras.** It scans the network for ONVIF cameras and reads RTSP streams and webcams. See [docs/CAMERA_INTEGRATION.md](docs/CAMERA_INTEGRATION.md).

## Run it

You need Docker with Compose and an [NVIDIA API key](https://build.nvidia.com).

```bash
git clone https://github.com/toyeshhm/Democracy.git
cd Democracy
cp .env.example .env                         # set API_TOKEN
cp perception/.env.example perception/.env   # set NVIDIA_API_KEY
cp automation/.env.example automation/.env   # same key, for drafting workflows
make up
```

Open http://localhost:5173, sign in with your `API_TOKEN`, and add a camera. It starts empty: no cameras, workflows or events.

For Slack and Sheets, set `COMPOSIO_API_KEY` in `automation/.env`.

The containers read RTSP cameras. A webcam, or a scan for ONVIF cameras, needs the perception service running outside Docker: see [perception/README.md](perception/README.md).

`make logs` follows all three services and `make down` stops them. Events, cooldowns and stock counts survive a restart.

To find and restream LAN cameras through go2rtc, start the gateway as well:

```bash
docker compose --profile camera-gateway up --build -d
```

It listens on 127.0.0.1 only, so use it with perception running directly on the same machine.

## How it works

```mermaid
flowchart LR
  cam[Camera] --> det[Local detector<br/>boxes and tracking]
  cam -->|sampled frames| vlm[Vision model<br/>on NVIDIA NIM]
  det --> check[Check one<br/>against the other]
  vlm --> check
  check -->|event| eng[Workflow engine<br/>match, cooldown]
  eng --> out[Slack, Sheets<br/>MCP, inventory]
  eng --> log[Run log]
```

| Folder | What's in it |
|---|---|
| `perception/` | Reads cameras, runs both models, sends events. Python, FastAPI, OpenCV, YOLO11m |
| `automation/` | Matches events to workflows and runs the steps. Python, FastAPI, SQLite |
| `dashboard/` | The website and console. React, TypeScript, Vite |
| `shared/` | The event and workflow formats both services use |
| `deploy/` | The camera gateway, and a config for hosting NVIDIA's Cosmos model yourself |
| `sample_data/` | Test clips, each with its source and licence |

## Where your video goes

The camera stream, the object detector, the event log and your workflows stay on your machine. Sampled still frames go to the vision model. By default that is NVIDIA's hosted one. Point `VLM_BASE_URL` at your own and the frames stay with you too.

## Settings

| File | Setting | What it does |
|---|---|---|
| `.env` | `API_TOKEN` | Required. The console asks for it, and every API route but `/health` refuses requests without it |
| `.env` | `CORS_ORIGINS` | Which sites may call the APIs |
| `perception/.env` | `NVIDIA_API_KEY` | The hosted vision model |
| `perception/.env` | `VLM_BASE_URL`, `VLM_MODEL` | Use a different vision model or host |
| `perception/.env` | `OBJECT_DETECTOR_PROVIDER` | `yolo` (default) or `rfdetr`. See [optional backends](perception/OPTIONAL_VISION_BACKENDS.md) |
| `perception/.env` | `ALLOW_LOCAL_SOURCES` | Set to `1` to let the API open files, screens and windows |
| `automation/.env` | `COMPOSIO_API_KEY` | Slack and Sheets |

Without Docker, set the same `API_TOKEN` in `automation/.env` and `perception/.env`.

### Before you expose it

Everything listens on 127.0.0.1. One shared token is not a user system, so add real accounts before you let other people in.

The API refuses camera addresses that point at this machine, link-local ranges or cloud metadata, and it doesn't follow HTTP redirects. It checks the address you type. An RTSP redirect, an HLS playlist that points elsewhere, or a DNS name that changes its answer can still reach other hosts, so add only cameras you trust.

## Tests

```bash
make check
```

This runs both Python suites, the dashboard tests and build, and checks the Compose file. It needs Python 3.11 or newer, Node 22 or newer and Docker Compose, and sets up its own packages the first time.

It does not cover a physical camera on a LAN, a live third-party MCP server, or Composio with linked accounts.

## Team

Built by [Toyeshh Medikonda](https://github.com/toyeshhm), [Huzaifa Rehan](https://github.com/MrFibonacc1), [Ethan Zhou](https://github.com/ethanzhoucool) and [michaelmzl](https://github.com/michaelmzl).
