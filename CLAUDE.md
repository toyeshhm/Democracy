# Democracy: repository context

Democracy is a camera/video perception and workflow system. Cameras feed an
NVIDIA vision reasoner, local YOLO grounding and motion validation produce
structured events, and a FastAPI workflow engine runs explicit non-agent
actions. Read [PLAN.md](PLAN.md) for the architecture.

## Hard rules

- Preserve the HTTP boundary between `perception/`, `automation/`, and
  `dashboard/`.
- Keep `shared/event_schema.json` and `shared/workflow_schema.json` synchronized
  with both Python and TypeScript consumers.
- Do not report an external action as successful unless execution is confirmed.
- Keep credentials in ignored environment files and never print them.
- NVIDIA inference is used for video understanding; local YOLO and motion checks
  ground high-risk or physical-interaction findings.

## Local runtime

- Dashboard: `cd dashboard && npm run dev` on port 5173.
- Automation: `cd automation && .venv/bin/python -m uvicorn main:app --port 8000 --reload`.
- Perception: from the repository root, `perception/.venv/bin/python -m perception.server` on port 8008.
- Full verification: `make check`.

## Secrets

- `NVIDIA_API_KEY`: hosted vision and workflow-drafting inference.
- `COMPOSIO_API_KEY`: confirmed Drive, Sheets, and Slack actions.
- Dashboard backend URLs are configured with `VITE_AUTOMATION_URL` and
  `VITE_PERCEPTION_URL`.
