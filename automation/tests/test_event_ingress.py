import asyncio
import os
import sys
import unittest
from unittest.mock import AsyncMock, patch

AUTOMATION_DIR = os.path.dirname(os.path.dirname(__file__))
if AUTOMATION_DIR not in sys.path:
    sys.path.insert(0, AUTOMATION_DIR)

import main


class EventIngressTests(unittest.TestCase):
    def test_discovery_alias_is_canonical_before_persistence_and_matching(self):
        event = {
            "event_id": "evt_alias",
            "event_type": "person_holding_item",
            "timestamp": "2026-07-12T00:00:00Z",
            "confidence": 0.9,
            "location": "front_shelf",
            "payload": {"detail": "shopper selected product"},
        }
        with patch.object(
            main.storage, "insert_event", return_value=True
        ) as insert, patch.object(
            main.engine, "handle_event", new=AsyncMock(return_value=[])
        ) as handle:
            result = asyncio.run(main.post_event(event))

        persisted = insert.call_args.args[0]
        dispatched = handle.call_args.args[0]
        self.assertEqual(persisted["event_type"], "item_removed_from_shelf")
        self.assertEqual(dispatched["event_type"], "item_removed_from_shelf")
        self.assertEqual(persisted["payload"]["raw_event_type"], "person_holding_item")
        self.assertEqual(
            result,
            {"accepted": True, "duplicate": False, "runs_started": []},
        )

    def test_duplicate_event_is_accepted_without_starting_workflows(self):
        event = {
            "event_id": "evt_duplicate",
            "event_type": "person_detected",
            "timestamp": "2026-07-12T00:00:00Z",
            "confidence": 0.9,
            "location": "front_door",
        }
        with patch.object(main.storage, "insert_event", return_value=False), patch.object(
            main.engine, "handle_event", new=AsyncMock()
        ) as handle:
            result = asyncio.run(main.post_event(event))

        handle.assert_not_awaited()
        self.assertEqual(
            result,
            {"accepted": True, "duplicate": True, "runs_started": []},
        )

    def test_workflow_test_does_not_enter_the_live_event_feed(self):
        workflow = {
            "id": "wf_test",
            "name": "Isolated test",
            "enabled": True,
            "trigger": {"event_type": "spill", "zone": "aisle_1"},
            "steps": [],
        }
        with patch.object(main.storage, "get_workflow", return_value=workflow), patch.object(
            main.storage, "insert_event"
        ) as insert_event, patch.object(main.storage, "insert_run"), patch.object(
            main.engine, "execute_run", new=AsyncMock(return_value=None)
        ):
            result = asyncio.run(main.test_workflow("wf_test", {}))

        insert_event.assert_not_called()
        self.assertTrue(result["accepted"])
        self.assertTrue(result["run_id"].startswith("run_"))


if __name__ == "__main__":
    unittest.main()
