import os
import unittest
from unittest.mock import patch

from perception.config import Config


class ConfigTests(unittest.TestCase):
    def test_a_stray_newline_never_reaches_the_auth_header(self):
        with patch.dict(os.environ, {"VLM_API_KEY": " test-key\n"}):
            self.assertEqual(Config.from_env().api_key, "test-key")

    def test_grounding_is_always_local_yolo(self):
        with patch.dict(
            os.environ,
            {
                "GROUNDING_BACKEND": "none",
                "GROUNDING_ENABLED": "0",
                "OBJECT_DETECTOR_PROVIDER": "yolo",
            },
            clear=False,
        ):
            cfg = Config.from_env()

        self.assertEqual(cfg.grounding_backend, "yolo")
        self.assertEqual(cfg.object_detector_provider, "yolo")
        self.assertTrue(cfg.grounding_enabled)
        self.assertEqual(cfg.yolo_model, "yolo11m.pt")
        self.assertEqual(cfg.yolo_imgsz, 960)
        self.assertEqual(cfg.yolo_device, "auto")
        self.assertEqual(cfg.hand_pose_model, "yolo11n-pose.pt")
        self.assertEqual(cfg.hand_pose_imgsz, 640)
        self.assertEqual(cfg.live_semantic_refresh_seconds, 0.75)

    def test_rfdetr_provider_and_settings_come_from_environment(self):
        with patch.dict(
            os.environ,
            {
                "OBJECT_DETECTOR_PROVIDER": "rf-detr",
                "RFDETR_MODEL": "medium",
                "RFDETR_CONF": "0.42",
                "RFDETR_DEVICE": "cpu",
            },
            clear=False,
        ):
            cfg = Config.from_env()

        self.assertEqual(cfg.object_detector_provider, "rfdetr")
        self.assertEqual(cfg.grounding_backend, "rfdetr")
        self.assertEqual(cfg.rfdetr_model, "medium")
        self.assertEqual(cfg.rfdetr_conf, 0.42)
        self.assertEqual(cfg.rfdetr_device, "cpu")

    def test_invalid_object_detector_provider_fails_closed(self):
        with patch.dict(
            os.environ,
            {"OBJECT_DETECTOR_PROVIDER": "hosted-demo"},
            clear=False,
        ):
            with self.assertRaisesRegex(ValueError, "OBJECT_DETECTOR_PROVIDER"):
                Config.from_env()

    def test_discovery_uses_the_chosen_model_unless_told_otherwise(self):
        env = {"VLM_MODEL": "my/model"}
        with patch.dict(os.environ, env, clear=False):
            os.environ.pop("VLM_DISCOVER_MODEL", None)
            self.assertEqual(Config.from_env().discover_model, "my/model")
        with patch.dict(os.environ, {**env, "VLM_DISCOVER_MODEL": "other/model"}, clear=False):
            self.assertEqual(Config.from_env().discover_model, "other/model")


if __name__ == "__main__":
    unittest.main()
