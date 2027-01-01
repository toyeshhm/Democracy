"""Natural-language → workflow generator.

Turns a plain-English description ("when there's a spill, log time and location
to my google doc") into a valid Democracy workflow (see shared/workflow_schema).

Uses an OpenAI-compatible LLM (NVIDIA NIM / Nemotron by default, same key as
perception). Model or configuration failures are surfaced instead of returning
a fabricated workflow.
"""

import json
import os
import re
import uuid

import httpx

LLM_BASE_URL = (
    os.environ.get("LLM_BASE_URL")
    or os.environ.get("VLM_BASE_URL")
    or "https://integrate.api.nvidia.com/v1"
)
LLM_MODEL = os.environ.get("LLM_MODEL") or os.environ.get("VLM_MODEL") or "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"
LLM_API_KEY = (os.environ.get("NVIDIA_API_KEY") or os.environ.get("LLM_API_KEY") or "").strip()

_SYSTEM = """You convert a plain-English request into ONE Democracy automation \
workflow, returned as a single JSON object and NOTHING else (no prose, no \
markdown fences).

A workflow reacts to a camera-detected event and runs ordered steps.

Shape:
{
  "name": "<short title>",
  "enabled": true,
  "trigger": { "event_type": "<snake_case slug>", "zone": "<optional zone>",
               "min_confidence": 0.0-1.0, "cooldown_sec": <int seconds> },
  "steps": [ <step>, ... ]
}

event_type is an open-ended snake_case slug describing the physical event, e.g.
spill, person_count, foot_traffic, safety_violation, blocked_exit, low_stock,
missing_ppe. Use "*" to match any event. Omit "zone" unless the user names one.

SCHEDULE (cron) triggers: if the request is time-based ("every day at 9am",
"each morning", "hourly", "check the last 24 hours"), use a schedule trigger
instead:
  "trigger": { "type": "schedule", "cron": "0 9 * * *", "lookback_hours": 24,
               "event_type": "<optional filter, e.g. foot_traffic, or omit>" }
cron is 5 fields (min hour dom mon dow); "0 9 * * *" = daily 09:00. On each run
the engine aggregates the event log over lookback_hours and gives steps a
summary event with: {{event.payload.total_events}}, {{event.payload.total_count}}
(e.g. total people), {{event.payload.busiest_zone}}, {{event.payload.window_hours}}.
For "all human traffic" set event_type to "foot_traffic" (or "person_count").

Step types and their config:
- composio -> an API action. config: { "action": "slack_message", "channel": "#alerts", "text": "..." }
    (also sheets_append).
- condition -> gate the run. config: { "expression": "payload.count > 20" }  (ops: > < >= <= == !=)
    Put a condition FIRST when the user says "if busy/quiet/over/under/more than N".
- mcp -> call any MCP tool. config: { "server_url": "...", "tool": "...", "arguments": {} }
- inventory_adjust -> persisted stock mutation. config: { "sku": "<user-supplied sku>", "delta": <integer> }

Every step needs an "id" (s1, s2, ...) and a "type" and a "config".

Example — "when there's a spill, log the time and location to my sheet":
{"name":"Spill → log to Google Sheet","enabled":true,
 "trigger":{"event_type":"spill","min_confidence":0.6,"cooldown_sec":60},
 "steps":[{"id":"s1","type":"composio","config":{"action":"sheets_append",
   "spreadsheet_id":"<spreadsheet id>","sheet_name":"Events",
   "values":[["{{event.timestamp}}","{{event.location}}","spill"]]}}]}

Example — "every day at 9am, check the last 24h of foot traffic and email me a summary":
{"name":"Daily 9am foot-traffic digest","enabled":true,
 "trigger":{"type":"schedule","cron":"0 9 * * *","lookback_hours":24,"event_type":"foot_traffic"},
 "steps":[{"id":"s1","type":"composio","config":{"action":"slack_message","channel":"#operations",
   "text":"Daily summary: {{event.payload.total_count}} people across {{event.payload.window_hours}}h; busiest zone {{event.payload.busiest_zone}}."}}]}

Return ONLY the JSON object."""


def generate_workflow(description: str) -> dict:
    if not LLM_API_KEY:
        raise RuntimeError("workflow generation requires NVIDIA_API_KEY or LLM_API_KEY")
    try:
        return _normalize(_extract_json(_call_llm(description)), description)
    except Exception as exc:
        raise RuntimeError(f"workflow generation failed: {exc}") from exc


def _call_llm(description: str) -> str:
    r = httpx.post(
        f"{LLM_BASE_URL.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {LLM_API_KEY}"},
        json={
            "model": LLM_MODEL,
            "messages": [
                {"role": "system", "content": _SYSTEM},
                {"role": "user", "content": description},
            ],
            "temperature": 0.2,
            "max_tokens": 4096,
        },
        timeout=90,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


def _extract_json(text: str) -> dict:
    text = _THINK_RE.sub("", text)
    # find the first balanced {...}
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in LLM output")
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start : i + 1])
    raise ValueError("unbalanced JSON in LLM output")


_CRON_RE = re.compile(r"^\s*\S+\s+\S+\s+\S+\s+\S+\s+\S+\s*$")


def _normalize(wf: dict, description: str) -> dict:
    """Coerce an LLM object into a schema-valid workflow."""
    trig = wf.get("trigger") or {}
    schedule = trig.get("type") == "schedule" or bool(trig.get("cron")) or _looks_scheduled(description)

    if schedule:
        cron = trig.get("cron") if isinstance(trig.get("cron"), str) and _CRON_RE.match(trig["cron"]) else _guess_cron(description)
        norm_trigger: dict = {
            "type": "schedule",
            "cron": cron,
            "lookback_hours": _num(trig.get("lookback_hours"), 24),
        }
        et = trig.get("event_type")
        if et:
            norm_trigger["event_type"] = _slug(et)
        if trig.get("zone"):
            norm_trigger["zone"] = str(trig["zone"])
    else:
        norm_trigger = {
            "event_type": _slug(trig.get("event_type") or _guess_event(description)),
            "min_confidence": _num(trig.get("min_confidence"), 0.6),
            "cooldown_sec": int(_num(trig.get("cooldown_sec"), 60)),
        }
        if trig.get("zone"):
            norm_trigger["zone"] = str(trig["zone"])

    steps = []
    for i, s in enumerate(wf.get("steps") or [], start=1):
        stype = s.get("type")
        if stype not in ("composio", "condition", "mcp", "inventory_adjust"):
            continue
        steps.append({"id": s.get("id") or f"s{i}", "type": stype, "config": s.get("config") or {}})
    if not steps:
        raise ValueError("model returned no supported workflow steps")

    return {
        "id": f"wf_{uuid.uuid4().hex[:8]}",
        "name": str(wf.get("name") or _title(description)),
        "enabled": bool(wf.get("enabled", True)),
        "trigger": norm_trigger,
        "steps": steps,
    }


# --- input normalization helpers -------------------------------------------

_EVENT_HINTS = [
    (r"spill|leak|liquid|wet", "spill"),
    (r"busy|crowd|traffic|queue|line|foot", "foot_traffic"),
    (r"occupan|capacity|people|person", "person_count"),
    (r"stock|shelf|empty|inventory|restock", "low_stock"),
    (r"ppe|helmet|hard ?hat|hairnet", "missing_ppe"),
    (r"exit|blocked|fire", "blocked_exit"),
    (r"safety|hazard|violation", "safety_violation"),
]


def _guess_event(text: str) -> str:
    low = text.lower()
    for pat, ev in _EVENT_HINTS:
        if re.search(pat, low):
            return ev
    return "*"


_SCHEDULE_RE = re.compile(
    r"every day|each day|daily|each morning|every morning|each night|nightly|"
    r"hourly|every hour|every \d+ ?(min|minute|hour)|weekly|每|at \d{1,2}\s*(am|pm|:)|schedule|cron",
    re.IGNORECASE,
)


def _looks_scheduled(text: str) -> bool:
    return bool(_SCHEDULE_RE.search(text or ""))


def _guess_cron(text: str) -> str:
    low = (text or "").lower()
    m = re.search(r"every\s+(\d+)\s*(min|minute)", low)
    if m:
        return f"*/{max(5, int(m.group(1)))} * * * *"
    if re.search(r"hourly|every hour", low):
        return "0 * * * *"
    # "at 9am", "9 am", "at 9", "9:30am"
    m = re.search(r"(?:at\s*)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)?", low)
    if m and ("am" in low or "pm" in low or "at " in low):
        hour = int(m.group(1)) % 12
        if m.group(3) == "pm":
            hour += 12
        minute = int(m.group(2) or 0)
        return f"{minute} {hour} * * *"
    return "0 9 * * *"  # sensible default: daily 09:00


def _slug(s: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", str(s).lower()).strip("_")
    return s or "*"


def _num(v, default):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _title(description: str) -> str:
    t = description.strip().rstrip(".")
    return (t[:48] + "…") if len(t) > 49 else (t or "New workflow")
