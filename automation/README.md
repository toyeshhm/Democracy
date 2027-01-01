# automation

Events in → workflow engine → actions. Implemented and working.

FastAPI service: `POST /events` + workflow/run CRUD (the API the dashboard's
workflow builder talks to). The trigger matcher (event type + zone +
confidence + per-(workflow, zone) cooldown) starts async runs; the engine
executes steps sequentially with `{{event.*}}` templating and persists
per-step status live:

- **composio**: Slack / Drive / Sheets via Composio SDK; fails unless execution is confirmed. See [NOTES.md](NOTES.md).
- **condition**: gate on event payload, e.g. `payload.count > 20`.
- **inventory_adjust**: idempotent persisted stock changes with before/after counts.

- **mcp**: invoke a configured MCP tool and record its real result.

Contracts: [../shared/event_schema.json](../shared/event_schema.json),
[../shared/workflow_schema.json](../shared/workflow_schema.json). Fresh databases
start empty; cameras, workflows, inventory, events, and runs are user-created.

## Quickstart

```bash
cd automation
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env   # then set API_TOKEN
.venv/bin/uvicorn main:app --port 8000 --reload
```

Then in another terminal:

```bash
.venv/bin/python send_event.py spill --zone zone_b
# Every route but /health needs the token from .env.
export API_TOKEN=...   # same value
curl -s -H "Authorization: Bearer $API_TOKEN" localhost:8000/runs | python3 -m json.tool   # watch steps progress
```

No API keys are needed to develop the engine, but Composio steps fail closed
until real execution is configured. To go real, follow [NOTES.md](NOTES.md).

## Layout

```
main.py            # FastAPI app + routes
engine.py          # matching, cooldown, templating, run execution
storage.py         # SQLite (events / workflows / runs as JSON rows)
steps/             # Composio, condition, inventory, and MCP executors
send_event.py      # dev tool: post schema-valid events
NOTES.md           # external integration handbook
```
