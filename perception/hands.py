"""Hand-region detection derived from a lightweight human pose model.

The existing COCO object detector has no ``hand`` class. YOLO pose does expose
left/right wrist keypoints, so this module turns confident wrist/forearm
geometry into one padded hand box. The result is only displayed when motion
intersects it; an ungrounded motion region is never guessed to be a hand.
"""
from __future__ import annotations

import math
import threading

from .objects import Detection, ObjectDetectionUnavailable, select_torch_device


class HandPoseDetector:
    """Lazy YOLO pose wrapper that emits normalized ``hand`` detections."""

    def __init__(self, config):
        self.weights = getattr(config, "hand_pose_model", "yolo11n-pose.pt")
        self.person_conf = float(getattr(config, "hand_pose_conf", 0.25))
        self.keypoint_conf = float(getattr(config, "hand_keypoint_conf", 0.45))
        self.imgsz = int(getattr(config, "hand_pose_imgsz", 640))
        self.device = select_torch_device(getattr(config, "yolo_device", "auto"))
        self.enabled = bool(self.weights)
        self._model = None
        self._lock = threading.Lock()
        self._inference_lock = threading.Lock()
        self._load_error: str | None = None

    def _ensure_model(self):
        if self._model is not None or not self.enabled:
            return
        with self._lock:
            if self._model is not None:
                return
            try:
                import numpy as np
                from ultralytics import YOLO

                model = YOLO(self.weights)
                model(
                    np.zeros((self.imgsz, self.imgsz, 3), dtype="uint8"),
                    verbose=False,
                    imgsz=self.imgsz,
                    device=self.device,
                )
                self._model = model
            except Exception as exc:
                self._load_error = str(exc)
                self.enabled = False

    @property
    def model_name(self) -> str | None:
        return self.weights if self.enabled else None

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
                self._load_error or "hand pose detector is unavailable"
            )
        try:
            with self._inference_lock:
                result = self._model(
                    frame_bgr,
                    verbose=False,
                    conf=self.person_conf,
                    imgsz=self.imgsz,
                    device=self.device,
                )[0]
        except Exception as exc:
            self._load_error = f"hand pose inference failed: {exc}"
            raise ObjectDetectionUnavailable(self._load_error) from exc

        boxes, confidences = hand_boxes_from_pose_result(
            result,
            frame_bgr.shape[:2],
            keypoint_conf=self.keypoint_conf,
        )
        if not boxes:
            return []
        return [Detection(
            phrase="hand",
            confidence=max(confidences),
            boxes=boxes,
            box_confidences=confidences,
            source="pose",
        )]


def hand_boxes_from_pose_result(
    result,
    frame_shape: tuple[int, int],
    keypoint_conf: float = 0.45,
) -> tuple[list[list[float]], list[float]]:
    """Convert COCO elbow/wrist keypoints into padded normalized hand boxes."""
    height, width = frame_shape
    if height <= 0 or width <= 0:
        return [], []
    keypoints = getattr(result, "keypoints", None)
    raw_points = getattr(keypoints, "data", None)
    result_boxes = getattr(result, "boxes", None)
    raw_person_boxes = getattr(result_boxes, "xyxy", None)
    raw_person_conf = getattr(result_boxes, "conf", None)
    if raw_points is None or raw_person_boxes is None:
        return [], []

    points_by_person = raw_points.detach().cpu().tolist()
    person_boxes = raw_person_boxes.detach().cpu().tolist()
    person_confidences = (
        raw_person_conf.detach().cpu().tolist()
        if raw_person_conf is not None
        else [1.0] * len(person_boxes)
    )
    hand_boxes: list[list[float]] = []
    confidences: list[float] = []
    # COCO pose indices: left/right elbow 7/8, left/right wrist 9/10.
    for person_index, points in enumerate(points_by_person):
        if person_index >= len(person_boxes) or len(points) <= 10:
            continue
        px1, py1, px2, py2 = person_boxes[person_index]
        person_width = max(1.0, px2 - px1)
        person_height = max(1.0, py2 - py1)
        radius = max(8.0, person_width * 0.09, person_height * 0.055)
        radius = min(radius, min(width, height) * 0.10)
        person_conf = float(person_confidences[person_index])
        for elbow_index, wrist_index in ((7, 9), (8, 10)):
            wrist = points[wrist_index]
            if len(wrist) < 3 or float(wrist[2]) < keypoint_conf:
                continue
            wrist_x, wrist_y, wrist_conf = map(float, wrist[:3])
            center_x, center_y = wrist_x, wrist_y
            elbow = points[elbow_index]
            if len(elbow) >= 3 and float(elbow[2]) >= keypoint_conf * 0.7:
                # A wrist landmark sits at the start of the hand. Shift the box
                # slightly beyond it along the forearm direction.
                center_x += (wrist_x - float(elbow[0])) * 0.18
                center_y += (wrist_y - float(elbow[1])) * 0.18
            x1 = max(0.0, center_x - radius)
            y1 = max(0.0, center_y - radius)
            x2 = min(float(width), center_x + radius)
            y2 = min(float(height), center_y + radius)
            if x2 <= x1 or y2 <= y1:
                continue
            hand_boxes.append([
                round(x1 / width, 4),
                round(y1 / height, 4),
                round(x2 / width, 4),
                round(y2 / height, 4),
            ])
            # Blend instance and wrist evidence instead of taking the lower
            # value. A partially visible person can have a modest box score
            # while the wrist itself is localized confidently.
            confidences.append(round(math.sqrt(max(0.0, person_conf * wrist_conf)), 3))
    return hand_boxes, confidences
