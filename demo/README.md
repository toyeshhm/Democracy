# demo

`grocery_events.jsonl` holds 39 events produced in mock mode (their
`payload.model` is `mock`). They are placeholders in the shape of
`shared/event_schema.json`, not real detections, and their snapshot URLs point at
files that are not in the repository.

There are no demo clips or run scripts here. Clips are in
[`sample_data/`](../sample_data/README.md). To post a single test event to a
running automation service, use `automation/send_event.py`:

```bash
cd automation
.venv/bin/python send_event.py spill --zone zone_b
```
