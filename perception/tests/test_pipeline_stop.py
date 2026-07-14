import threading
import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from perception import pipeline
from perception.sampler import Frame
from perception.vlm import Verdict


class PipelineStopTests(unittest.TestCase):
    def test_stop_during_blocking_detection_prevents_late_emit(self):
        detection_started = threading.Event()
        release_detection = threading.Event()
        stop = threading.Event()
        emitted: list[dict] = []

        class Detector:
            def detect(self, _image, event_type):
                detection_started.set()
                release_detection.wait(timeout=2)
                return Verdict(event_type, True, 0.9)

        class Grounder:
            enabled = False

        class Provider:
            provider_name = "test"
            object_detector = Grounder()

        class Emitter:
            sent = 0
            failed = 0

            def __init__(self, *args, **kwargs):
                pass

            def emit(self, event):
                emitted.append(event)
                self.sent += 1

            def close(self):
                pass

        frame = Frame(
            1,
            np.zeros((16, 16, 3), dtype=np.uint8),
            datetime.now(timezone.utc),
            "",
            "frame.jpg",
        )

        def sample_frames(**_kwargs):
            # Deliberately ignore should_stop so the regression test verifies
            # pipeline's post-inference guard rather than sampler behavior.
            yield frame

        cfg = SimpleNamespace(
            model="model",
            discover_model="model",
            snapshot_dir="snapshots",
            snapshot_base_url=None,
        )
        args = SimpleNamespace(
            mock=False,
            dump=None,
            automation_url="http://127.0.0.1:9",
            events="test_event",
            traffic_window=30.0,
            fps=1.0,
            source="camera",
            zone="zone",
            cooldown=0.0,
            limit=None,
            max_seconds=None,
            no_save=True,
            min_confidence=0.5,
            should_stop=stop.is_set,
        )

        with patch.object(
            pipeline.vlm_mod, "build_detector", return_value=Detector()
        ), patch.object(
            pipeline.sampler_mod, "sample_frames", side_effect=sample_frames
        ), patch.object(pipeline.emit_mod, "Emitter", Emitter):
            worker = threading.Thread(
                target=pipeline.run,
                args=(cfg, args),
                kwargs={"detector_provider": Provider()},
            )
            worker.start()
            self.assertTrue(detection_started.wait(timeout=1))
            stop.set()
            release_detection.set()
            worker.join(timeout=2)

        self.assertFalse(worker.is_alive())
        self.assertEqual(emitted, [])
