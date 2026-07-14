import os
import sys
import tempfile
import unittest
from unittest.mock import patch

AUTOMATION_DIR = os.path.dirname(os.path.dirname(__file__))
if AUTOMATION_DIR not in sys.path:
    sys.path.insert(0, AUTOMATION_DIR)

import storage


class EventStorageTests(unittest.TestCase):
    def test_insert_event_is_idempotent_and_preserves_original(self):
        original = {
            "event_id": "evt-once",
            "event_type": "person_detected",
            "timestamp": "2026-07-12T00:00:00Z",
            "confidence": 0.91,
            "location": "front_door",
        }
        retry = {**original, "confidence": 0.2, "location": "changed_by_retry"}

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            storage, "DB_PATH", os.path.join(tmp, "events.db")
        ):
            storage.init()
            self.assertTrue(storage.insert_event(original))
            self.assertFalse(storage.insert_event(retry))

            self.assertEqual(storage.list_events(), [original])


if __name__ == "__main__":
    unittest.main()
