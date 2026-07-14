import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from perception.capture import CameraRegistry, CameraState, CameraWorker
from perception.config import Config
from perception.detector_factory import DetectorProvider, build_object_detector
from perception.objects import YoloDetector
from perception.rfdetr_detector import RFDetrDetector


class _FakePredictions:
    def __init__(self, boxes=(), confidences=(), class_ids=(), names=()):
        self.xyxy = np.asarray(boxes, dtype=np.float32).reshape((-1, 4))
        self.confidence = np.asarray(confidences, dtype=np.float32)
        self.class_id = np.asarray(class_ids, dtype=np.int64)
        self.data = {"class_name": np.asarray(names, dtype=object)}


class _FakeRFDetrModel:
    def __init__(self):
        self.calls = []

    def predict(self, image, **kwargs):
        self.calls.append((image.copy(), kwargs))
        if image.shape[:2] == (64, 64):
            return _FakePredictions()
        return _FakePredictions(
            boxes=(
                (20, 10, 100, 80),
                (110, 20, 190, 90),
                (5, 5, 25, 35),
            ),
            confidences=(0.91, 0.72, 0.83),
            class_ids=(1, 1, 44),
            names=("person", "person", "bottle"),
        )


class DetectorFactoryTests(unittest.TestCase):
    def test_default_provider_builds_yolo_without_loading_weights(self):
        with patch.dict(os.environ, {"OBJECT_DETECTOR_PROVIDER": "yolo"}, clear=False):
            cfg = Config.from_env()
        provider = DetectorProvider(cfg)

        self.assertEqual(provider.provider_name, "yolo")
        self.assertIsInstance(provider.object_detector, YoloDetector)
        self.assertIsNone(provider.object_detector._model)
        self.assertIs(provider.object_detector, provider.object_detector)

    def test_rfdetr_factory_is_lazy_and_does_not_require_package_at_construction(self):
        with patch.dict(os.environ, {"OBJECT_DETECTOR_PROVIDER": "rfdetr"}, clear=False):
            cfg = Config.from_env()
        detector = build_object_detector(cfg)

        self.assertIsInstance(detector, RFDetrDetector)
        self.assertIsNone(detector._model)
        self.assertTrue(detector.enabled)

    def test_rfdetr_adapter_converts_rgb_groups_boxes_and_preserves_source(self):
        fake_model = _FakeRFDetrModel()
        loader_calls = []
        cfg = SimpleNamespace(
            object_detector_provider="rfdetr",
            rfdetr_model="small",
            rfdetr_conf=0.35,
            rfdetr_device="cpu",
        )

        def loader(variant, device):
            loader_calls.append((variant, device))
            return fake_model

        detector = RFDetrDetector(cfg, model_loader=loader)
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        frame[0, 0] = (10, 20, 30)  # OpenCV BGR
        detections = detector.detect_all(frame)

        self.assertEqual(loader_calls, [("small", "cpu")])
        self.assertEqual(len(fake_model.calls), 2)  # warmup + real frame
        np.testing.assert_array_equal(fake_model.calls[-1][0][0, 0], [30, 20, 10])
        self.assertEqual([d.phrase for d in detections], ["person", "bottle"])
        self.assertEqual(detections[0].source, "rfdetr")
        self.assertEqual(detections[0].boxes[0], [0.1, 0.1, 0.5, 0.8])
        self.assertEqual(len(detections[0].boxes), 2)
        self.assertAlmostEqual(detections[0].confidence, 0.91, places=5)

    def test_camera_workers_share_registry_owned_detector(self):
        detector = object()
        provider = SimpleNamespace(object_detector=detector)
        cfg = SimpleNamespace(model="model", discover_model="discover")
        first = CameraWorker(
            CameraState("cam_1", "one", "screen", "zone"),
            cfg,
            "http://127.0.0.1:9",
            detector_provider=provider,
        )
        second = CameraWorker(
            CameraState("cam_2", "two", "screen", "zone"),
            cfg,
            "http://127.0.0.1:9",
            detector_provider=provider,
        )

        self.assertIs(first._grounder, detector)
        self.assertIs(second._grounder, detector)

    def test_registry_passes_the_same_provider_to_every_camera(self):
        detector = object()
        provider = SimpleNamespace(object_detector=detector)
        cfg = SimpleNamespace(
            model="model",
            discover_model="discover",
            automation_url="http://127.0.0.1:9",
            api_key=None,
        )
        registry = CameraRegistry(cfg, detector_provider=provider)

        with patch("perception.capture.CameraWorker") as worker_class:
            registry.create("one", "screen", "zone", mock=True)
            registry.create("two", "screen", "zone", mock=True)

        self.assertEqual(worker_class.call_count, 2)
        self.assertTrue(all(
            call.kwargs["detector_provider"] is provider
            for call in worker_class.call_args_list
        ))

    def test_health_exposes_generic_provider_fields_and_legacy_aliases(self):
        from perception import server

        fake_detector = SimpleNamespace(
            enabled=True,
            model_name="test-model",
            load_error=None,
            conf=0.4,
            imgsz=None,
            device="cpu",
        )
        with patch.object(server, "_grounder", fake_detector), patch.object(
            server, "_object_detector_ready", return_value=True
        ), patch.object(server, "_hand_tracking_ready", return_value=True), patch.object(
            server._detector_provider, "provider_name", "test-provider"
        ):
            payload = server.health()

        self.assertTrue(payload["object_detector"])
        self.assertEqual(payload["object_detector_provider"], "test-provider")
        self.assertEqual(payload["object_detector_model"], "test-model")
        self.assertEqual(payload["grounding_model"], "test-model")


if __name__ == "__main__":
    unittest.main()
