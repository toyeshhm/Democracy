import asyncio
import os
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

AUTOMATION_DIR = Path(__file__).resolve().parents[1]
if str(AUTOMATION_DIR) not in sys.path:
    sys.path.insert(0, str(AUTOMATION_DIR))

import engine
class EngineComposioFailureTests(unittest.TestCase):
    def test_unavailable_composio_marks_step_and_run_failed(self):
        event = {
            "event_id": "evt_test",
            "event_type": "spill",
            "location": "floor",
            "confidence": 0.99,
        }
        workflow = {
            "id": "wf_test",
            "name": "Notify team",
            "enabled": True,
            "trigger": {"event_type": "spill", "min_confidence": 0.5},
            "steps": [{
                "id": "s2",
                "type": "composio",
                "config": {"action": "slack_message", "channel": "#alerts", "text": "Spill"},
            }],
        }
        run = engine._new_run(workflow, event)
        snapshots = []

        with patch.dict(os.environ, {}, clear=True), patch.object(
            engine.storage, "update_run", side_effect=lambda value: snapshots.append(deepcopy(value))
        ):
            asyncio.run(engine.execute_run(run, workflow, event))

        self.assertEqual(run["steps"][0]["status"], "failed")
        self.assertIn("action was not sent", run["steps"][0]["output"]["error"])
        self.assertEqual(run["status"], "failed")
        self.assertTrue(any(item["status"] == "failed" for item in snapshots))


class RenderTests(unittest.TestCase):
    def test_falsy_values_render_as_themselves(self):
        # Regression: a quiet-night count of 0 (or 0.0 / False) must not
        # collapse to "" — only a missing path should.
        event = {
            "event_type": "foot_traffic",
            "location": "zone_a",
            "confidence": 0.0,
            "payload": {"count": 0, "busy": False},
        }
        self.assertEqual(engine.render("{{event.payload.count}} people", event), "0 people")
        self.assertEqual(engine.render("conf {{event.confidence}}", event), "conf 0.0")
        self.assertEqual(engine.render("busy={{event.payload.busy}}", event), "busy=False")

    def test_missing_path_renders_empty(self):
        event = {"event_type": "spill", "payload": {}}
        self.assertEqual(engine.render("x={{event.payload.nope}}", event), "x=")

    def test_step_output_chaining(self):
        event = {"event_type": "spill", "payload": {}}
        steps = {"s1": {"answer": "42 units low"}}
        self.assertEqual(
            engine.render("Report: {{steps.s1.answer}}", event, steps),
            "Report: 42 units low",
        )


if __name__ == "__main__":
    unittest.main()
