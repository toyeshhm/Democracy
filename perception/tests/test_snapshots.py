import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from perception.capture import CameraWorker
from perception.sampler import Frame


class SnapshotTests(unittest.TestCase):
    def test_a_live_camera_saves_the_frame_behind_an_event(self):
        with tempfile.TemporaryDirectory() as folder:
            worker = CameraWorker.__new__(CameraWorker)
            worker.cfg = SimpleNamespace(snapshot_dir=str(Path(folder) / "snapshots"))
            image = np.zeros((16, 16, 3), dtype=np.uint8)
            frame = Frame(1, image, datetime.now(timezone.utc), "", "frame.jpg")

            worker._persist_frame(frame)

            self.assertTrue(frame.path)
            self.assertGreater(Path(frame.path).stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
