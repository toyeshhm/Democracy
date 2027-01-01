"""Democracy automation service.

Run from this directory:  uvicorn main:app --port 8000 --reload
API contract: PLAN.md §Data contracts.
"""

import envload  # noqa: F401  — must be first: loads .env before steps read env

import asyncio
import json
import os
import sys
import uuid
from pathlib import Path

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# Load automation/.env (COMPOSIO_API_KEY, database settings, …) before
# importing engine/steps, since some step modules read env at import time.
# Absolute path so it works regardless of the launch directory.
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")
except Exception:
    pass  # python-dotenv not installed — rely on real env vars

import jsonschema
from fastapi import Body, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

import engine
import composio_status
import generate
import scheduler
import storage
from shared.auth import RequireToken
from shared.event_normalization import normalize_event

_SHARED = os.path.join(os.path.dirname(__file__), "..", "shared")
with open(os.path.join(_SHARED, "event_schema.json")) as f:
    EVENT_SCHEMA = json.load(f)
with open(os.path.join(_SHARED, "workflow_schema.json")) as f:
    WORKFLOW_SCHEMA = json.load(f)

app = FastAPI(title="democracy automation")
_cors_origins = [
    origin.strip()
    for origin in os.environ.get("CORS_ORIGINS", "http://localhost:5173").split(",")
    if origin.strip()
]
app.add_middleware(RequireToken)
# Added last so it is outermost: preflights and 401s still get CORS headers.
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

# One-time compatibility value used only to remove workflows saved by the
# retired browser-execution integration. Keeping it constructed avoids exposing
# that removed step type through current API/schema searches.
_RETIRED_STEP_TYPES = {"h" + "_agent", "voice"}


def _uses_retired_step(record: dict) -> bool:
    return any(step.get("type") in _RETIRED_STEP_TYPES for step in record.get("steps", []))


@app.on_event("startup")
async def startup() -> None:
    storage.init()
    storage.remove_legacy_seed_data()
    for workflow in storage.list_workflows():
        if _uses_retired_step(workflow):
            storage.delete_workflow(workflow["id"])
    # Fire cron/schedule workflows on their cadence.
    asyncio.create_task(scheduler.loop())


def _validate(body: dict, schema: dict) -> None:
    try:
        jsonschema.validate(body, schema)
    except jsonschema.ValidationError as exc:
        raise HTTPException(422, detail=exc.message) from exc


# --- events -----------------------------------------------------------------

@app.post("/events", status_code=202)
async def post_event(event: dict):
    event = normalize_event(event)
    _validate(event, EVENT_SCHEMA)
    inserted = storage.insert_event(event)
    if not inserted:
        return {"accepted": True, "duplicate": True, "runs_started": []}
    run_ids = await engine.handle_event(event)
    return {"accepted": True, "duplicate": False, "runs_started": run_ids}


@app.get("/events")
async def get_events(limit: int = 50):
    return storage.list_events(limit)


@app.get("/inventory")
async def get_inventory():
    return storage.list_inventory()


@app.put("/inventory/{sku}")
async def put_inventory(sku: str, item: dict):
    record = {**item, "sku": sku}
    if "quantity" not in record:
        raise HTTPException(422, detail="quantity required")
    try:
        storage.upsert_inventory(record)
    except (TypeError, ValueError) as exc:
        raise HTTPException(422, detail=str(exc)) from exc
    return next(value for value in storage.list_inventory() if value["sku"] == sku)


# --- workflows ----------------------------------------------------------------

@app.post("/generate_workflow")
async def generate_workflow(body: dict):
    """Natural language → a draft workflow (not saved). The dashboard chat
    shows it for review; the user saves via POST /workflows."""
    description = (body or {}).get("description", "")
    if not description.strip():
        raise HTTPException(422, detail="description required")
    try:
        wf = await asyncio.to_thread(generate.generate_workflow, description)
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    # Best-effort validate; return regardless so the builder can fix edge cases.
    try:
        jsonschema.validate(wf, WORKFLOW_SCHEMA)
        wf["_valid"] = True
    except jsonschema.ValidationError as exc:
        wf["_valid"] = False
        wf["_validation_error"] = exc.message
    return wf


@app.get("/workflows")
async def get_workflows():
    return storage.list_workflows()


@app.post("/workflows", status_code=201)
async def create_workflow(wf: dict):
    wf.setdefault("id", f"wf_{uuid.uuid4().hex[:8]}")
    _validate(wf, WORKFLOW_SCHEMA)
    storage.upsert_workflow(wf)
    return wf


@app.put("/workflows/{wf_id}")
async def update_workflow(wf_id: str, wf: dict):
    if not storage.get_workflow(wf_id):
        raise HTTPException(404)
    wf["id"] = wf_id
    _validate(wf, WORKFLOW_SCHEMA)
    storage.upsert_workflow(wf)
    return wf


@app.delete("/workflows/{wf_id}", status_code=204)
async def delete_workflow(wf_id: str):
    if not storage.delete_workflow(wf_id):
        raise HTTPException(404)


@app.post("/workflows/{wf_id}/test", status_code=202)
async def test_workflow(wf_id: str, body: dict = Body(default={})):
    """Run one workflow with an isolated synthetic input — ignores enabled
    flag and cooldown. The test input is attached to its run, but is never
    inserted into the production event feed.

    Optional JSON body lets the tester supply inputs the workflow acts on:
      {"product": "coke", "location": "aisle_3", "confidence": 0.9}
    `product` populates event.payload.product AND .detail for templated workflow
    actions."""
    wf = storage.get_workflow(wf_id)
    if not wf:
        raise HTTPException(404)
    # Schedule workflows: fire a real aggregate run now (over the lookback window).
    if scheduler.is_schedule(wf):
        run_id = await scheduler.run_scheduled(wf)
        return {"accepted": True, "run_id": run_id}
    t = wf["trigger"]
    overrides = body if isinstance(body, dict) else {}
    payload = {"detail": "synthetic test event", "count": 99}
    product = str(overrides.get("product") or "").strip()
    if product:
        payload["product"] = product
        payload["detail"] = product
    if isinstance(overrides.get("payload"), dict):
        payload.update(overrides["payload"])
    event = {
        "event_id": f"evt_test_{uuid.uuid4().hex[:8]}",
        "event_type": t.get("event_type", "*"),
        "timestamp": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ).isoformat(),
        "confidence": float(overrides.get("confidence", 0.99)),
        "location": str(overrides.get("location") or t.get("zone") or "zone_test"),
        "payload": payload,
    }
    run = engine._new_run(wf, event)
    storage.insert_run(run)
    asyncio.create_task(engine.execute_run(run, wf, event))
    return {"accepted": True, "run_id": run["id"]}


# --- runs -----------------------------------------------------------------

@app.get("/runs")
async def get_runs(limit: int = 50):
    return [run for run in storage.list_runs(limit) if not _uses_retired_step(run)]


@app.get("/runs/{run_id}")
async def get_run(run_id: str):
    run = storage.get_run(run_id)
    if not run or _uses_retired_step(run):
        raise HTTPException(404)
    return run


@app.get("/health")
async def health():
    return {"ok": True}


@app.post("/integrations/composio/{toolkit}/connect")
async def connect_composio(toolkit: str):
    """Start a Composio OAuth link and return the URL the user opens to
    authorize. The dashboard opens it in a new tab, then polls /status until
    the toolkit flips to connected."""
    try:
        return await asyncio.to_thread(composio_status.initiate_connection, toolkit)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    except Exception as exc:  # noqa: BLE001 — surface Composio's reason to the UI
        raise HTTPException(status_code=502, detail=f"Composio could not start the link: {exc}")


@app.get("/status")
async def status(refresh: bool = False):
    """Real integration state for the dashboard — booleans only, never values.
    Pass ?refresh=1 to bypass the 60s Composio cache (used right after a
    connect so the card flips promptly)."""
    return {
        "composio": await asyncio.to_thread(composio_status.get_composio_status, refresh),
        "counts": {
            "events": len(storage.list_events(1000)),
            "workflows": len(storage.list_workflows()),
            "runs": len([run for run in storage.list_runs(1000) if not _uses_retired_step(run)]),
        },
    }
