import asyncio
import io
import json
import time
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from fastapi import UploadFile
from fastapi import HTTPException

from perception import server
from perception.objects import Detection
from perception.vlm import Verdict


class DetectObjectsTests(unittest.TestCase):
    def tearDown(self):
        server._detect_previous_frames.clear()
        server._tracking_previous_frames.clear()
        server._tracking.clear()
        for task in list(server._live_label_tasks.values()):
            task.cancel()
        server._live_label_tasks.clear()
        server._semantic_pending.clear()
        server._live_labels.clear()

    def test_production_detection_does_not_silently_fall_back_to_mock(self):
        with patch.object(server._cfg, "api_key", None):
            with self.assertRaises(HTTPException) as raised:
                server._detector(False)
        self.assertEqual(raised.exception.status_code, 503)

    def test_detect_rejects_blank_zone_before_analysis(self):
        response = asyncio.run(
            server.detect(
                file=UploadFile(file=io.BytesIO(b""), filename="frame.jpg"),
                events="",
                zone="  ",
                min_confidence=0.5,
                mock=False,
            )
        )
        self.assertEqual(response.status_code, 422)

    def test_detect_returns_visible_objects_when_there_are_no_actionable_findings(self):
        class EmptyDiscoveryDetector:
            def discover(self, _frame):
                return []

        class ObjectDetector:
            enabled = True
            model_name = "test-yolo"

            def detect_all(self, _frame):
                return [Detection("person", 0.91, [[0.1, 0.2, 0.7, 0.95]])]

        ok, encoded = cv2.imencode(".jpg", np.zeros((80, 120, 3), dtype=np.uint8))
        self.assertTrue(ok)

        with patch.object(server, "_detector", return_value=(EmptyDiscoveryDetector(), False)):
            with patch.object(server, "_grounder", ObjectDetector()):
                payload = asyncio.run(
                    server.detect(
                        file=UploadFile(file=io.BytesIO(encoded.tobytes()), filename="frame.jpg"),
                        events="",
                        zone="test",
                        min_confidence=0.5,
                        mock=False,
                    )
                )

        self.assertEqual(payload["events"], [])
        self.assertEqual(payload["verdicts"], [])
        self.assertEqual(payload["objects"], [{
            "phrase": "person",
            "confidence": 0.91,
            "boxes": [[0.1, 0.2, 0.7, 0.95]],
            "box_confidences": [],
            "provider": "yolo",
        }])

    def test_track_default_never_waits_for_semantic_inference(self):
        before = np.zeros((240, 320, 3), dtype=np.uint8)
        after = before.copy()
        cv2.rectangle(before, (40, 80), (60, 105), (255, 255, 255), -1)
        cv2.rectangle(after, (82, 80), (102, 105), (255, 255, 255), -1)
        ok_before, encoded_before = cv2.imencode(".jpg", before)
        ok_after, encoded_after = cv2.imencode(".jpg", after)
        self.assertTrue(ok_before and ok_after)

        with patch.object(server, "_queue_live_label_refresh") as queued:
            with patch.object(
                server,
                "_detect_semantic_objects",
                side_effect=AssertionError("semantic models must stay off the request path"),
            ):
                first = asyncio.run(server.track_frame(
                    file=UploadFile(file=io.BytesIO(encoded_before.tobytes()), filename="before.jpg"),
                    zone="local_camera",
                    source_id="fast-track-test",
                    frame_seq=1,
                    include_objects=False,
                ))
                second = asyncio.run(server.track_frame(
                    file=UploadFile(file=io.BytesIO(encoded_after.tobytes()), filename="after.jpg"),
                    zone="local_camera",
                    source_id="fast-track-test",
                    frame_seq=2,
                    include_objects=False,
                ))

        self.assertEqual(first["tracks"], [])
        self.assertEqual(second["model"], "motion-tracker")
        self.assertEqual(second["objects"], [])
        self.assertEqual(len(second["tracks"]), 1)
        self.assertEqual(second["tracks"][0]["source"], "motion")
        self.assertEqual(queued.call_count, 2)

    def test_semantic_scheduler_keeps_one_worker_and_latest_queued_frame(self):
        async def scenario():
            first_started = asyncio.Event()
            release_first = asyncio.Event()
            calls: list[int] = []

            async def fake_offload(_func, frame):
                marker = int(frame[0, 0, 0])
                calls.append(marker)
                if marker == 1:
                    first_started.set()
                    await release_first.wait()
                return []

            with patch.object(server, "_offload", side_effect=fake_offload):
                self.assertTrue(server._queue_live_label_refresh(
                    "camera-a", np.full((2, 2, 3), 1, dtype=np.uint8),
                ))
                await first_started.wait()
                self.assertTrue(server._queue_live_label_refresh(
                    "camera-b", np.full((2, 2, 3), 2, dtype=np.uint8),
                ))
                self.assertTrue(server._queue_live_label_refresh(
                    "camera-b", np.full((2, 2, 3), 3, dtype=np.uint8),
                ))
                self.assertEqual(len(server._live_label_tasks), 1)
                release_first.set()
                await next(iter(server._live_label_tasks.values()))

            self.assertEqual(calls, [1, 3])

        asyncio.run(scenario())

    def test_track_reuses_cached_stationary_person_without_blocking(self):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        ok, encoded = cv2.imencode(".jpg", frame)
        self.assertTrue(ok)
        server._live_labels.store(
            "semantic-track-test",
            [Detection("person", 0.93, [[0.1, 0.1, 0.7, 0.95]])],
            captured_at=time.monotonic(),
        )

        with patch.object(server, "_queue_live_label_refresh"):
            payload = asyncio.run(server.track_frame(
                file=UploadFile(file=io.BytesIO(encoded.tobytes()), filename="frame.jpg"),
                zone="local_camera",
                source_id="semantic-track-test",
                frame_seq=1,
                include_objects=False,
            ))

        self.assertEqual(payload["semantic"]["status"], "ready")
        self.assertEqual(len(payload["tracks"]), 1)
        self.assertEqual(payload["tracks"][0]["label"], "person")
        self.assertFalse(payload["tracks"][0]["moving"])

    def test_client_hand_boxes_are_validated_and_join_the_fast_tracker(self):
        frames = []
        for x in (100, 130, 160):
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            cv2.rectangle(frame, (x, 80), (x + 20, 105), (255, 255, 255), -1)
            ok, encoded = cv2.imencode(".jpg", frame)
            self.assertTrue(ok)
            frames.append(encoded.tobytes())

        boxes = (
            [0.30, 0.30, 0.40, 0.48],
            [0.39, 0.30, 0.50, 0.48],
            [0.48, 0.30, 0.60, 0.48],
        )
        results = []
        with patch.object(server, "_queue_live_label_refresh"):
            for index, (encoded, box) in enumerate(zip(frames, boxes), start=1):
                results.append(asyncio.run(server.track_frame(
                    file=UploadFile(file=io.BytesIO(encoded), filename="frame.jpg"),
                    zone="local_camera",
                    source_id="client-hand-test",
                    frame_seq=index,
                    include_objects=False,
                    client_detections=json.dumps([{
                        "label": "hand",
                        "confidence": 0.96,
                        "box": box,
                    }]),
                )))

        self.assertEqual(results[-1]["frame_seq"], 3)
        self.assertEqual(results[-1]["stream_id"], "client-hand-test")
        hands = [track for track in results[-1]["tracks"] if track["label"] == "hand"]
        self.assertEqual(len(hands), 1)
        self.assertEqual(hands[0]["provider"], "mediapipe-client")
        self.assertEqual(hands[0]["kind"], "hand")
        self.assertEqual(hands[0]["state"], "confirmed")

    def test_client_detection_parser_rejects_untrusted_labels_and_bad_boxes(self):
        detections = server._parse_client_detections(json.dumps([
            {"label": "person", "confidence": 0.99, "box": [0.1, 0.1, 0.9, 0.9]},
            {"label": "hand", "confidence": 0.99, "box": [0.8, 0.8, 0.2, 0.2]},
            {"label": "hand", "confidence": 0.91, "box": [0.1, 0.1, 0.3, 0.3]},
        ]))

        self.assertEqual(len(detections), 1)
        self.assertEqual(detections[0].phrase, "hand")
        self.assertEqual(detections[0].source, "mediapipe-client")

    def test_detect_uses_adjacent_frames_for_item_removal_reasoning(self):
        previous = np.zeros((80, 120, 3), dtype=np.uint8)
        current = np.full((80, 120, 3), 255, dtype=np.uint8)
        server._detect_previous_frames["shelf"] = previous

        class TransitionDetector:
            def discover(self, _frame):
                raise AssertionError("single-frame discovery should not be used")

            def discover_transition(self, before, after):
                self.before = before
                self.after = after
                return [Verdict(
                    "item_removed_from_shelf", True, 0.9,
                    detail="person removes a bottle from the shelf",
                )]

        detector = TransitionDetector()

        class ObjectDetector:
            enabled = True
            model_name = "test-yolo"

            def detect_all(self, _frame):
                return [
                    Detection("person", 0.92, [[0.1, 0.1, 0.8, 0.9]]),
                    Detection("bottle", 0.85, [[0.4, 0.4, 0.6, 0.8]]),
                ]

        ok, encoded = cv2.imencode(".jpg", current)
        self.assertTrue(ok)
        with patch.object(server, "_detector", return_value=(detector, False)):
            with patch.object(server, "_grounder", ObjectDetector()):
                payload = asyncio.run(server.detect(
                    file=UploadFile(file=io.BytesIO(encoded.tobytes()), filename="frame.jpg"),
                    events="", zone="shelf", min_confidence=0.5, mock=False,
                ))

        self.assertTrue(np.array_equal(detector.before, previous))
        self.assertTrue(np.array_equal(detector.after, current))
        self.assertEqual(payload["events"][0]["event_type"], "item_removed_from_shelf")


if __name__ == "__main__":
    unittest.main()
