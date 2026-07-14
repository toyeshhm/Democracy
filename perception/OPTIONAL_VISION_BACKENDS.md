# Optional vision runtime lanes

The live `/track` path must remain lightweight. Object and hand semantics run
asynchronously and feed its cache; sliced inference, experimental detectors,
and segmentation never run synchronously in that request path.

## Runtime contract

- Develop and test perception on Python 3.12, matching its container runtime.
- Install exactly one OpenCV wheel variant in a Python environment. The
  standard, headless, and contrib distributions all provide the same `cv2`
  package and cannot safely coexist.
- Treat the files below as isolated lanes, not cumulative requirements files.
- Import an optional package only after its backend is explicitly enabled.
- Download and checksum model weights before serving traffic; never install a
  package or download a model from an HTTP request.

| Lane | Requirements | Placement |
|---|---|---|
| Tracking | `requirements-tracking.txt` | Standard-OpenCV worker or future normalized core image |
| SAHI | `requirements-sahi.txt` | Slow sampled-keyframe worker only |
| MediaPipe hands | `requirements-hands.txt` | Dedicated process/container; Linux x86_64 or macOS arm64 |
| RF-DETR | `requirements-rfdetr.txt` | Experimental detector worker until it wins the benchmark |
| Grounded SAM 2 | Git-SHA-pinned CUDA image | Dedicated NVIDIA worker; never the MPS/core environment |

MediaPipe's lane uses `opencv-contrib-python`; tracking and SAHI use
`opencv-python`. The existing pose hand detector remains the fallback when the
MediaPipe worker is absent or the host is Linux arm64.

Grounded SAM 2 additionally needs a tested CUDA/PyTorch matrix and compiled
Grounding DINO operators. Pin repository commits and the CUDA base-image digest
after validating that worker; do not add those Git dependencies to the core
requirements file.

## Detector benchmark

Use a COCO-style annotation JSON and its image directory:

```bash
python scripts/benchmark_perception.py \
  --backend yolo \
  --model yolo11m.pt \
  --annotations data/instances_validation.json \
  --images data/validation \
  --device auto \
  --output artifacts/yolo11m-validation.json

# Run from the RF-DETR lane, using the identical dataset and thresholds.
python scripts/benchmark_perception.py \
  --backend rfdetr \
  --model medium \
  --annotations data/instances_validation.json \
  --images data/validation \
  --device auto \
  --output artifacts/rfdetr-medium-validation.json
```

The benchmark reports exact-match class precision/recall at one IoU threshold,
latency percentiles, backend load/warm-up time, and process peak RSS. It is not
a replacement for official COCO mAP evaluation, and RSS does not include GPU
VRAM. Compare backends using the same labeled images, confidence threshold,
IoU threshold, hardware, and warm-up count.

## Acceptance gates

- `/track` p95 latency: at most 100 ms on the target host.
- Stationary-person recall: at least 0.98.
- One moving hand: duplicate-box rate below 0.02 and no more than one ID switch
  per ten seconds.
- Semantic boxes suppress overlapping generic-motion boxes.
- Track identity survives a one-second occlusion.
- Semantic freshness p95: at most one second on GPU/MPS or three seconds on
  the supported CPU deployment.
- Enable SAHI only when small-object recall improves by at least 0.10 on the
  validation set without violating the asynchronous worker budget.
- Promote RF-DETR only after it beats the current detector on the agreed
  per-class recall/precision target without regressing latency or peak memory.
