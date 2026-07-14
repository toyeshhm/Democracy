# Democracy architecture

Democracy turns camera and video input into grounded, structured events and
deterministic workflow actions.

## Core pipeline

```text
camera / clip / screen
  -> OpenCV frame sampling
  -> asynchronous local objects + hand landmarks + temporal tracking
  -> NVIDIA vision-language inference for higher-level incidents
  -> configured local-detector grounding and motion checks
  -> canonical event normalization
  -> FastAPI event ingestion
  -> workflow trigger matching and durable cooldown
  -> ordered actions
  -> dashboard event and run views
```

## Services

- `perception/`: capture, frame sampling, vision inference, object grounding,
  motion validation, and camera-control APIs on port 8008.
- `automation/`: event ingestion, workflow matching, SQLite persistence,
  schedules, and non-agent action execution on port 8000.
- `dashboard/`: React/Vite console for cameras, testing, workflows,
  integrations, events, inventory, and run history on port 5173.
- `shared/`: JSON schemas and event normalization shared across service
  boundaries.

## Workflow actions

Supported step types are deliberately explicit:

- `condition`: stop or continue based on event payload values.
- `inventory_adjust`: idempotently change persisted inventory.
- `composio`: execute confirmed Slack, Google Drive, or Google Sheets actions.
- `mcp`: call a configured MCP server and tool.

Computer-use agents and agent harnesses are not part of Democracy. External
actions must use a defined integration and report failure when execution is not
confirmed.

## Data contracts

- `shared/event_schema.json` defines perception-to-automation events.
- `shared/workflow_schema.json` defines workflow triggers and action steps.
- SQLite stores events, workflows, runs, cooldown claims, schedules, and
  inventory.

## Runtime principles

- Vision findings that imply physical interaction require local grounding and
  motion evidence.
- Raw model labels are retained while canonical event types drive workflows.
- Video stays local when using edge capture; event payloads cross the service
  boundary.
- External actions fail closed and the run log reflects the real outcome.
- Every service can run independently and supports offline development paths.
