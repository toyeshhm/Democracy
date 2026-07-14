# Automation integration notes

The automation service executes explicit, non-agent workflow actions. Every
external integration fails closed when credentials, account linkage, or an
execution result cannot be confirmed.

## Composio

Set `COMPOSIO_API_KEY` and link the destination accounts used by workflows.
Supported built-in actions are:

- `slack_message`
- `drive_upload`
- `sheets_append`

Use `GET /status` to inspect `execution_ready`, toolkit linkage, and the reason
an integration is unavailable. Key presence alone is not treated as readiness.

## MCP

An `mcp` step needs `server_url`, `tool`, and `arguments`. The step performs the
real MCP initialization and tool call and surfaces protocol or tool errors in
the run output.

## Local-only steps

- `condition` evaluates supported comparisons against the event payload.
- `inventory_adjust` persists idempotent inventory changes keyed by event ID.

## Useful environment variables

| Variable | Purpose |
|---|---|
| `AUTOMATION_DB` | SQLite database path |
| `COMPOSIO_API_KEY` | Composio execution credentials |
| `COMPOSIO_USER_ID` | Composio connected-account owner |
