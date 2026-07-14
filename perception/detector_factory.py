"""Construction and sharing for local object-detector providers."""
from __future__ import annotations

from typing import Protocol

from .objects import Detection, YoloDetector
from .rfdetr_detector import RFDetrDetector


class ObjectDetector(Protocol):
    enabled: bool
    model_name: str | None
    load_error: str | None

    def warmup(self) -> bool: ...

    def detect_all(self, frame_bgr) -> list[Detection]: ...

    def detect(self, frame_bgr, phrases: list[str]) -> list[Detection]: ...


def build_object_detector(config) -> ObjectDetector:
    provider = str(
        getattr(
            config,
            "object_detector_provider",
            getattr(config, "grounding_backend", "yolo"),
        )
    ).strip().lower()
    provider = {"rf-detr": "rfdetr", "rf_detr": "rfdetr"}.get(provider, provider)
    if provider == "yolo":
        return YoloDetector(config)
    if provider == "rfdetr":
        return RFDetrDetector(config)
    raise ValueError(f"Unsupported object detector provider: {provider}")


class DetectorProvider:
    """Own one detector instance that all camera and request paths can reuse."""

    def __init__(self, config):
        self.provider_name = str(
            getattr(
                config,
                "object_detector_provider",
                getattr(config, "grounding_backend", "yolo"),
            )
        ).strip().lower()
        self.provider_name = {
            "rf-detr": "rfdetr",
            "rf_detr": "rfdetr",
        }.get(self.provider_name, self.provider_name)
        self.object_detector = build_object_detector(config)
