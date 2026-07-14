"""Optional RF-DETR adapter for the perception object-detection contract.

The ``rfdetr`` package and model weights are intentionally imported only when
this provider is selected and warmed. Core installs therefore stay lightweight
and continue to use YOLO by default.
"""
from __future__ import annotations

import threading
from collections.abc import Callable

import numpy as np

from .objects import (
    Detection,
    ObjectDetectionUnavailable,
    _CLASS_ALIASES,
    _matches,
    select_torch_device,
)


_MODEL_CLASSES = {
    "nano": "RFDETRNano",
    "small": "RFDETRSmall",
    "medium": "RFDETRMedium",
    "large": "RFDETRLarge",
}


def _canonical_variant(value: str) -> str:
    variant = value.strip().lower().replace("_", "-")
    if variant.startswith("rf-detr-"):
        variant = variant.removeprefix("rf-detr-")
    elif variant.startswith("rfdetr-"):
        variant = variant.removeprefix("rfdetr-")
    if variant not in _MODEL_CLASSES:
        choices = ", ".join(_MODEL_CLASSES)
        raise ValueError(f"RFDETR_MODEL must be one of: {choices}")
    return variant


def _load_rfdetr_model(variant: str, device: str):
    """Import and construct RF-DETR only after the provider is selected."""
    try:
        import rfdetr
    except ImportError as exc:
        raise RuntimeError(
            "RF-DETR is not installed; install perception/requirements-rfdetr.txt"
        ) from exc
    model_class = getattr(rfdetr, _MODEL_CLASSES[variant])
    return model_class(device=device)


class RFDetrDetector:
    """Expose RF-DETR through the same interface as :class:`YoloDetector`."""

    def __init__(
        self,
        config,
        *,
        model_loader: Callable[[str, str], object] | None = None,
    ):
        self.cfg = config
        provider = str(
            getattr(
                config,
                "object_detector_provider",
                getattr(config, "grounding_backend", "yolo"),
            )
        ).lower()
        self.variant = str(getattr(config, "rfdetr_model", "small"))
        self.conf = float(getattr(config, "rfdetr_conf", 0.35))
        self.device = select_torch_device(getattr(config, "rfdetr_device", "auto"))
        self.imgsz = None  # RF-DETR variants use their native inference resolution.
        self._model_loader = model_loader or _load_rfdetr_model
        self._model = None
        self._lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._load_error: str | None = None
        self.enabled = provider in {"rfdetr", "rf-detr", "rf_detr"}

    def _ensure_model(self) -> None:
        if self._model is not None or not self.enabled:
            return
        with self._lock:
            if self._model is not None or not self.enabled:
                return
            try:
                variant = _canonical_variant(self.variant)
                model = self._model_loader(variant, self.device)
                # RF-DETR expects RGB numpy images. A warm inference validates
                # weights/device readiness before the first camera frame.
                model.predict(
                    np.zeros((64, 64, 3), dtype=np.uint8),
                    threshold=self.conf,
                    include_source_image=False,
                )
                self.variant = variant
                self._model = model
            except Exception as exc:
                self._load_error = str(exc)
                self.enabled = False

    @property
    def model_name(self) -> str | None:
        if not self.enabled:
            return None
        try:
            return f"rf-detr-{_canonical_variant(self.variant)}"
        except ValueError:
            return None

    @property
    def load_error(self) -> str | None:
        return self._load_error

    def warmup(self) -> bool:
        self._ensure_model()
        return self.enabled and self._model is not None

    def detect_all(self, frame_bgr) -> list[Detection]:
        self._ensure_model()
        if not self.enabled or self._model is None:
            raise ObjectDetectionUnavailable(
                self._load_error or "RF-DETR object detector is unavailable"
            )
        if frame_bgr is None or getattr(frame_bgr, "ndim", 0) < 2:
            raise ValueError("frame must be a decoded image")
        height, width = frame_bgr.shape[:2]
        if height <= 0 or width <= 0:
            raise ValueError("frame must have positive dimensions")

        # OpenCV supplies BGR; RF-DETR's numpy contract is RGB.
        frame_rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        try:
            with self._inference_lock:
                result = self._model.predict(
                    frame_rgb,
                    threshold=self.conf,
                    include_source_image=False,
                )
        except Exception as exc:
            self._load_error = f"inference failed: {exc}"
            self.enabled = False
            raise ObjectDetectionUnavailable(self._load_error) from exc

        boxes = np.asarray(getattr(result, "xyxy", []))
        confidences = np.asarray(getattr(result, "confidence", []))
        class_ids = np.asarray(getattr(result, "class_id", []))
        by_class: dict[str, Detection] = {}
        for index, (box, confidence, class_id) in enumerate(
            zip(boxes, confidences, class_ids)
        ):
            label = _prediction_label(result, index, int(class_id))
            if not label:
                continue
            x1, y1, x2, y2 = (float(value) for value in box)
            norm = [
                round(min(1.0, max(0.0, x1 / width)), 4),
                round(min(1.0, max(0.0, y1 / height)), 4),
                round(min(1.0, max(0.0, x2 / width)), 4),
                round(min(1.0, max(0.0, y2 / height)), 4),
            ]
            if norm[2] <= norm[0] or norm[3] <= norm[1]:
                continue
            score = float(confidence)
            detection = by_class.get(label)
            if detection is None:
                by_class[label] = Detection(
                    phrase=label,
                    confidence=score,
                    boxes=[norm],
                    box_confidences=[round(score, 3)],
                    source="rfdetr",
                )
            else:
                detection.confidence = max(detection.confidence, score)
                detection.boxes.append(norm)
                detection.box_confidences.append(round(score, 3))
        return list(by_class.values())

    def detect(self, frame_bgr, phrases: list[str]) -> list[Detection]:
        detections = self.detect_all(frame_bgr)
        if not phrases:
            return detections
        wanted = [phrase.strip().lower() for phrase in phrases if phrase.strip()]
        return [
            detection
            for detection in detections
            if _matches(
                detection.phrase.lower(),
                _CLASS_ALIASES.get(detection.phrase.lower(), [detection.phrase.lower()]),
                wanted,
            )
        ]


def _prediction_label(result, index: int, class_id: int) -> str:
    data = getattr(result, "data", {}) or {}
    class_names = data.get("class_name") if hasattr(data, "get") else None
    if class_names is not None and index < len(class_names):
        label = str(class_names[index]).strip()
        if label and label != "__background__":
            return label
    try:
        from rfdetr.assets.coco_classes import COCO_CLASSES

        if hasattr(COCO_CLASSES, "get"):
            return str(COCO_CLASSES.get(class_id, "")).strip()
        if 0 <= class_id < len(COCO_CLASSES):
            return str(COCO_CLASSES[class_id]).strip()
    except (ImportError, IndexError, KeyError, TypeError):
        pass
    return ""
