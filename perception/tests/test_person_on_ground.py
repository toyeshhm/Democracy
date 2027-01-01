"""Fall detection is not supported: nothing may ask the model for it or report it."""
import asyncio
import io
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
from fastapi import UploadFile

from perception import prompts, server
from perception.objects import Detection


class NoObjects:
    enabled = True
    model_name = "test-yolo"

    def detect_all(self, _frame: np.ndarray) -> list[Detection]:
        return []


ASKED = "person_on_ground,fallen_person,spill"


class PersonOnGroundTests(unittest.TestCase):
    def tearDown(self) -> None:
        server._detect_previous_frames.clear()
        server._tracking.clear()
        server._live_labels.clear()

    def test_prompts_do_not_ask_for_it(self) -> None:
        for prompt in (prompts.discover(), prompts.discover_transition(),
                       prompts.for_event("spill")):
            self.assertNotIn("person_on_ground", prompt)
            self.assertNotIn("person on the ground", prompt)

    def test_targeted_detect_leaves_it_out(self) -> None:
        ok, encoded = cv2.imencode(".jpg", np.zeros((80, 120, 3), dtype=np.uint8))
        self.assertTrue(ok)
        with patch.object(server, "_grounder", NoObjects()):
            payload = asyncio.run(server.detect(
                file=UploadFile(file=io.BytesIO(encoded.tobytes()), filename="frame.jpg"),
                events=ASKED, zone="test", min_confidence=0.0, mock=True,
            ))
        self.assertEqual([v["event_type"] for v in payload["verdicts"]], ["spill"])
        self.assertLessEqual({e["event_type"] for e in payload["events"]}, {"spill"})

    def test_targeted_video_leaves_it_out(self) -> None:
        clip = Path(__file__).resolve().parents[2] / "sample_data" / "06_warehouse_corner_cctv.mp4"
        with patch.object(server, "_grounder", NoObjects()):
            with clip.open("rb") as handle:
                payload = asyncio.run(server.detect_video(
                    file=UploadFile(file=handle, filename=clip.name), events=ASKED,
                    zone="test", min_confidence=0.0, fps=0.5, max_frames=1, mock=True,
                ))
        self.assertEqual([s["event_type"] for s in payload["summary"]], ["spill"])

    def test_asking_only_for_it_does_not_switch_to_discovery(self) -> None:
        ok, encoded = cv2.imencode(".jpg", np.zeros((80, 120, 3), dtype=np.uint8))
        self.assertTrue(ok)
        with patch.object(server, "_grounder", NoObjects()):
            payload = asyncio.run(server.detect(
                file=UploadFile(file=io.BytesIO(encoded.tobytes()), filename="frame.jpg"),
                events="person_on_ground", zone="test", min_confidence=0.0, mock=True,
            ))
        self.assertEqual((payload["mode"], payload["verdicts"], payload["events"]),
                         ("targeted", [], []))


if __name__ == "__main__":
    unittest.main()
