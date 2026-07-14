#!/usr/bin/env python3
"""Benchmark a selected object detector against a COCO-style image dataset.

Only Python's standard library is imported until ``--backend`` is selected.
This keeps ``--help`` and dataset validation usable without optional vision
packages and prevents experimental runtimes from becoming core dependencies.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import statistics
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    box: Box


@dataclass(frozen=True)
class GroundTruth:
    label: str
    box: Box


@dataclass(frozen=True)
class Example:
    image_id: int
    path: Path
    ground_truths: tuple[GroundTruth, ...]


class DetectorBackend(Protocol):
    name: str
    model_name: str
    device: str

    def predict(self, image_path: Path, threshold: float) -> list[Prediction]: ...


class BenchmarkError(RuntimeError):
    """A concise, actionable benchmark configuration/runtime error."""


def _select_torch_device(requested: str, torch_module: Any) -> str:
    if requested != "auto":
        return requested
    if torch_module.cuda.is_available():
        return "cuda:0"
    mps = getattr(torch_module.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


class YoloBackend:
    name = "yolo"

    def __init__(self, model_name: str, device: str, image_size: int) -> None:
        try:
            import torch
            from ultralytics import YOLO
        except ImportError as exc:
            raise BenchmarkError(
                "YOLO selected but Ultralytics/Torch is unavailable; install the core perception runtime"
            ) from exc
        self.model_name = model_name
        self.device = _select_torch_device(device, torch)
        self.image_size = image_size
        self._model = YOLO(model_name)

    def predict(self, image_path: Path, threshold: float) -> list[Prediction]:
        result = self._model(
            str(image_path),
            conf=threshold,
            device=self.device,
            imgsz=self.image_size,
            verbose=False,
        )[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []
        coordinates = boxes.xyxy.detach().cpu().tolist()
        confidences = boxes.conf.detach().cpu().tolist()
        class_ids = boxes.cls.detach().cpu().tolist()
        names = result.names
        return [
            Prediction(
                label=_class_name(names, int(class_id)),
                confidence=float(confidence),
                box=_xyxy(coordinate),
            )
            for coordinate, confidence, class_id in zip(
                coordinates, confidences, class_ids, strict=True
            )
        ]


class RFDetrBackend:
    name = "rfdetr"
    _VARIANTS = {
        "nano": "RFDETRNano",
        "small": "RFDETRSmall",
        "medium": "RFDETRMedium",
        "large": "RFDETRLarge",
    }

    def __init__(self, variant: str, device: str, _image_size: int) -> None:
        normalized = variant.strip().lower().removeprefix("rf-detr-")
        class_name = self._VARIANTS.get(normalized)
        if class_name is None:
            choices = ", ".join(self._VARIANTS)
            raise BenchmarkError(f"unknown RF-DETR variant {variant!r}; choose {choices}")
        try:
            import torch
            import rfdetr
        except ImportError as exc:
            raise BenchmarkError(
                "RF-DETR selected but its isolated lane is unavailable; install requirements-rfdetr.txt"
            ) from exc
        self.model_name = normalized
        self.device = _select_torch_device(device, torch)
        self._model = getattr(rfdetr, class_name)(device=self.device)

    def predict(self, image_path: Path, threshold: float) -> list[Prediction]:
        detections = self._model.predict(
            str(image_path), threshold=threshold, include_source_image=False
        )
        coordinates = _to_list(getattr(detections, "xyxy", []))
        confidences = _to_list(getattr(detections, "confidence", []))
        class_ids = _to_list(getattr(detections, "class_id", []))
        data = getattr(detections, "data", {}) or {}
        labels = _to_list(data.get("class_name", [])) if hasattr(data, "get") else []
        predictions: list[Prediction] = []
        for index, (coordinate, confidence, class_id) in enumerate(
            zip(coordinates, confidences, class_ids, strict=True)
        ):
            label = str(labels[index]) if index < len(labels) else str(int(class_id))
            predictions.append(
                Prediction(label=label, confidence=float(confidence), box=_xyxy(coordinate))
            )
        return predictions


def _to_list(value: Any) -> list[Any]:
    converter = getattr(value, "tolist", None)
    converted = converter() if callable(converter) else value
    return list(converted or [])


def _class_name(names: Any, class_id: int) -> str:
    if isinstance(names, dict):
        return str(names.get(class_id, names.get(str(class_id), class_id)))
    try:
        return str(names[class_id])
    except (IndexError, KeyError, TypeError):
        return str(class_id)


def _xyxy(values: Sequence[float]) -> Box:
    if len(values) != 4:
        raise BenchmarkError(f"backend returned a box with {len(values)} coordinates")
    x1, y1, x2, y2 = (float(value) for value in values)
    return Box(x1, y1, x2, y2)


def _coco_box(values: Sequence[float]) -> Box:
    if len(values) != 4:
        raise BenchmarkError(f"annotation bbox must contain four values, got {len(values)}")
    x, y, width, height = (float(value) for value in values)
    return Box(x, y, x + width, y + height)


def _normalized_label(value: str) -> str:
    return " ".join(value.strip().lower().split())


def load_coco_dataset(
    annotation_path: Path, image_dir: Path, max_images: int
) -> tuple[list[Example], int]:
    try:
        payload = json.loads(annotation_path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise BenchmarkError(f"annotation file not found: {annotation_path}") from exc
    except json.JSONDecodeError as exc:
        raise BenchmarkError(f"invalid COCO JSON in {annotation_path}: {exc}") from exc

    categories = {
        int(category["id"]): str(category["name"])
        for category in payload.get("categories", [])
    }
    if not categories:
        raise BenchmarkError("COCO JSON has no categories")

    ground_truths: dict[int, list[GroundTruth]] = defaultdict(list)
    ignored_crowd = 0
    for annotation in payload.get("annotations", []):
        if annotation.get("iscrowd"):
            ignored_crowd += 1
            continue
        category_id = int(annotation["category_id"])
        if category_id not in categories:
            raise BenchmarkError(f"annotation references unknown category_id {category_id}")
        ground_truths[int(annotation["image_id"])].append(
            GroundTruth(categories[category_id], _coco_box(annotation["bbox"]))
        )

    images = sorted(payload.get("images", []), key=lambda image: int(image["id"]))
    if max_images > 0:
        images = images[:max_images]
    if not images:
        raise BenchmarkError("COCO JSON has no benchmark images")

    examples: list[Example] = []
    missing: list[Path] = []
    for image in images:
        image_id = int(image["id"])
        path = image_dir / str(image["file_name"])
        if not path.is_file():
            missing.append(path)
            continue
        examples.append(Example(image_id, path, tuple(ground_truths.get(image_id, []))))
    if missing:
        preview = ", ".join(str(path) for path in missing[:3])
        suffix = " ..." if len(missing) > 3 else ""
        raise BenchmarkError(f"{len(missing)} benchmark images are missing: {preview}{suffix}")
    return examples, ignored_crowd


def _intersection_over_union(left: Box, right: Box) -> float:
    width = max(0.0, min(left.x2, right.x2) - max(left.x1, right.x1))
    height = max(0.0, min(left.y2, right.y2) - max(left.y1, right.y1))
    intersection = width * height
    left_area = max(0.0, left.x2 - left.x1) * max(0.0, left.y2 - left.y1)
    right_area = max(0.0, right.x2 - right.x1) * max(0.0, right.y2 - right.y1)
    union = left_area + right_area - intersection
    return intersection / union if union > 0 else 0.0


def _evaluate_image(
    predictions: list[Prediction], ground_truths: tuple[GroundTruth, ...], iou_threshold: float
) -> dict[str, list[int]]:
    by_label: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    matched: set[int] = set()
    ordered = sorted(predictions, key=lambda prediction: prediction.confidence, reverse=True)
    for prediction in ordered:
        label = _normalized_label(prediction.label)
        best_index: int | None = None
        best_iou = 0.0
        for index, truth in enumerate(ground_truths):
            if index in matched or _normalized_label(truth.label) != label:
                continue
            overlap = _intersection_over_union(prediction.box, truth.box)
            if overlap > best_iou:
                best_iou, best_index = overlap, index
        if best_index is not None and best_iou >= iou_threshold:
            matched.add(best_index)
            by_label[label][0] += 1
        else:
            by_label[label][1] += 1
    for index, truth in enumerate(ground_truths):
        if index not in matched:
            by_label[_normalized_label(truth.label)][2] += 1
    return by_label


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(len(ordered) * percentile) - 1))
    return ordered[index]


def _peak_rss_mb() -> float:
    value = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # macOS reports bytes; Linux and other supported Unix hosts report KiB.
    return value / (1024 * 1024) if sys.platform == "darwin" else value / 1024


def build_backend(args: argparse.Namespace) -> DetectorBackend:
    if args.backend == "yolo":
        model = args.model or os.environ.get("YOLO_MODEL", "yolo11m.pt")
        return YoloBackend(model, args.device, args.image_size)
    return RFDetrBackend(args.model or "medium", args.device, args.image_size)


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    examples, ignored_crowd = load_coco_dataset(
        args.annotations.resolve(), args.images.resolve(), args.max_images
    )
    rss_before = _peak_rss_mb()
    started = time.perf_counter()
    backend = build_backend(args)
    load_ms = (time.perf_counter() - started) * 1000

    warmup_times: list[float] = []
    for index in range(args.warmup):
        started = time.perf_counter()
        backend.predict(examples[index % len(examples)].path, args.confidence)
        warmup_times.append((time.perf_counter() - started) * 1000)

    totals: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    latencies: list[float] = []
    prediction_count = 0
    for example in examples:
        started = time.perf_counter()
        predictions = backend.predict(example.path, args.confidence)
        latencies.append((time.perf_counter() - started) * 1000)
        prediction_count += len(predictions)
        image_counts = _evaluate_image(predictions, example.ground_truths, args.iou)
        for label, counts in image_counts.items():
            for index, value in enumerate(counts):
                totals[label][index] += value

    true_positives = sum(counts[0] for counts in totals.values())
    false_positives = sum(counts[1] for counts in totals.values())
    false_negatives = sum(counts[2] for counts in totals.values())
    precision = _ratio(true_positives, true_positives + false_positives)
    recall = _ratio(true_positives, true_positives + false_negatives)
    per_class: dict[str, dict[str, float | int]] = {}
    for label, (tp, fp, fn) in sorted(totals.items()):
        class_precision = _ratio(tp, tp + fp)
        class_recall = _ratio(tp, tp + fn)
        per_class[label] = {
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "precision": round(class_precision, 6),
            "recall": round(class_recall, 6),
        }

    peak_rss = _peak_rss_mb()
    report: dict[str, Any] = {
        "backend": backend.name,
        "model": backend.model_name,
        "device": backend.device,
        "dataset": {
            "annotations": str(args.annotations.resolve()),
            "images": str(args.images.resolve()),
            "image_count": len(examples),
            "ground_truth_count": true_positives + false_negatives,
            "prediction_count": prediction_count,
            "ignored_crowd_annotations": ignored_crowd,
        },
        "thresholds": {
            "confidence": args.confidence,
            "iou": args.iou,
        },
        "metrics": {
            "true_positives": true_positives,
            "false_positives": false_positives,
            "false_negatives": false_negatives,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(_ratio(2 * precision * recall, precision + recall), 6),
            "per_class": per_class,
        },
        "latency_ms": {
            "backend_load": round(load_ms, 3),
            "warmup_total": round(sum(warmup_times), 3),
            "mean": round(statistics.fmean(latencies), 3),
            "p50": round(statistics.median(latencies), 3),
            "p95": round(_percentile(latencies, 0.95), 3),
            "p99": round(_percentile(latencies, 0.99), 3),
            "max": round(max(latencies), 3),
        },
        "memory_mb": {
            "peak_rss": round(peak_rss, 3),
            "peak_rss_increase": round(max(0.0, peak_rss - rss_before), 3),
            "note": "process RSS excludes accelerator VRAM",
        },
    }

    failures: list[str] = []
    if args.fail_under_precision is not None and precision < args.fail_under_precision:
        failures.append(f"precision {precision:.4f} < {args.fail_under_precision:.4f}")
    if args.fail_under_recall is not None and recall < args.fail_under_recall:
        failures.append(f"recall {recall:.4f} < {args.fail_under_recall:.4f}")
    p95 = _percentile(latencies, 0.95)
    if args.fail_over_p95_ms is not None and p95 > args.fail_over_p95_ms:
        failures.append(f"p95 latency {p95:.1f} ms > {args.fail_over_p95_ms:.1f} ms")
    if args.fail_over_peak_rss_mb is not None and peak_rss > args.fail_over_peak_rss_mb:
        failures.append(
            f"peak RSS {peak_rss:.1f} MB > {args.fail_over_peak_rss_mb:.1f} MB"
        )
    report["acceptance"] = {"passed": not failures, "failures": failures}
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare a selected vision backend on a labeled COCO-style image set.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--backend", choices=("yolo", "rfdetr"), required=True)
    parser.add_argument("--model", help="YOLO weights path/name or RF-DETR nano/small/medium/large")
    parser.add_argument("--annotations", type=Path, required=True, help="COCO instances JSON")
    parser.add_argument("--images", type=Path, required=True, help="directory containing image file_name entries")
    parser.add_argument("--device", default="auto", help="auto, cpu, mps, cuda, or cuda:N")
    parser.add_argument("--image-size", type=int, default=960, help="YOLO inference size; ignored by RF-DETR")
    parser.add_argument("--confidence", type=float, default=0.30)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--warmup", type=int, default=1, help="unmeasured warm-up predictions")
    parser.add_argument("--max-images", type=int, default=0, help="zero benchmarks all images")
    parser.add_argument("--output", type=Path, help="optional JSON report path")
    parser.add_argument("--json", action="store_true", help="print the full JSON report")
    parser.add_argument("--fail-under-precision", type=float)
    parser.add_argument("--fail-under-recall", type=float)
    parser.add_argument("--fail-over-p95-ms", type=float)
    parser.add_argument("--fail-over-peak-rss-mb", type=float)
    return parser


def _validate_args(args: argparse.Namespace) -> None:
    if not 0.0 <= args.confidence <= 1.0:
        raise BenchmarkError("--confidence must be between 0 and 1")
    if not 0.0 < args.iou <= 1.0:
        raise BenchmarkError("--iou must be greater than 0 and at most 1")
    if args.warmup < 0 or args.max_images < 0 or args.image_size <= 0:
        raise BenchmarkError("warmup/max-images must be nonnegative and image-size must be positive")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        _validate_args(args)
        report = run_benchmark(args)
    except BenchmarkError as exc:
        parser.error(str(exc))

    serialized = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    if args.json:
        print(serialized)
    else:
        metrics = report["metrics"]
        latency = report["latency_ms"]
        memory = report["memory_mb"]
        print(
            f"{report['backend']}:{report['model']} on {report['device']} — "
            f"precision={metrics['precision']:.4f} recall={metrics['recall']:.4f} "
            f"p50={latency['p50']:.1f}ms p95={latency['p95']:.1f}ms "
            f"peak_rss={memory['peak_rss']:.1f}MB"
        )
        for failure in report["acceptance"]["failures"]:
            print(f"FAIL: {failure}", file=sys.stderr)
        if args.output:
            print(f"report: {args.output}")
    return 0 if report["acceptance"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
