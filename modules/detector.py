from __future__ import annotations

import time
import logging
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

from config import (
    DETECTION_DEVICE,
    RELEVANT_COCO_CLASSES,
    YOLO_CONFIDENCE_THRESHOLD,
    YOLO_IOU_THRESHOLD,
    YOLO_MODEL_NAME,
)

logger = logging.getLogger(__name__)


@dataclass
class Detection:
    """
    A single 2-D detection on a camera frame.

    Attributes:
        class_id: Integer class id reported by the detector (COCO).
        class_name: Resolved class label (e.g. 'car').
        confidence: Detection confidence in [0, 1].
        bbox_xyxy: (x1, y1, x2, y2) pixel coordinates of the bounding box.
        timestamp_us: Frame timestamp in microseconds.
        track_id: Tracker-assigned id (filled in by the tracker, optional).
    """

    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]
    timestamp_us: int
    track_id: Optional[int] = None
    extras: dict = field(default_factory=dict)

    def bbox_center(self) -> Tuple[float, float]:
        x1, y1, x2, y2 = self.bbox_xyxy
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

    def bbox_area(self) -> float:
        x1, y1, x2, y2 = self.bbox_xyxy
        return max(x2 - x1, 0.0) * max(y2 - y1, 0.0)


class YoloDetector:
    """Ultralytics YOLOv8 wrapper specialised for our pipeline."""

    def __init__(
        self,
        model_name: str = YOLO_MODEL_NAME,
        device: str = DETECTION_DEVICE,
        conf: float = YOLO_CONFIDENCE_THRESHOLD,
        iou: float = YOLO_IOU_THRESHOLD,
        class_allow_list: Sequence[str] = RELEVANT_COCO_CLASSES,
    ) -> None:
        """
        Initialise the YOLOv8 detector.

        Args:
            model_name: Ultralytics model checkpoint (e.g. 'yolov8n.pt').
            device: 'cpu', 'mps', 'cuda' or 'auto'.
            conf: Confidence threshold.
            iou: NMS IoU threshold.
            class_allow_list: Class names to keep; others are filtered out.
        """
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required. Install with `uv pip install ultralytics`."
            ) from exc

        self._model = YOLO(model_name)
        self._conf = conf
        self._iou = iou
        self._device = self._resolve_device(device)
        self._class_allow = set(class_allow_list)
        self._names = self._model.names # {id: name}

        logger.info(
            "YoloDetector ready — model=%s device=%s conf=%.2f iou=%.2f",
            model_name,
            self._device,
            conf,
            iou,
        )

    def detect(self, image_bgr: np.ndarray, timestamp_us: int) -> List[Detection]:
        """Run detection on a single BGR image and return filtered detections."""
        start = time.perf_counter()
        results = self._model.predict(
            source=image_bgr,
            conf=self._conf,
            iou=self._iou,
            device=self._device,
            verbose=False,
        )
        latency_ms = (time.perf_counter() - start) * 1000.0

        detections: List[Detection] = []
        if not results:
            logger.debug("YOLO returned no results (%.1f ms)", latency_ms)
            return detections

        boxes = results[0].boxes
        if boxes is None or boxes.xyxy is None:
            return detections

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy().astype(int)
        for box, conf, cid in zip(xyxy, confs, cls_ids):
            name = self._names.get(int(cid), str(cid))
            if name not in self._class_allow:
                continue
            detections.append(
                Detection(
                    class_id=int(cid),
                    class_name=name,
                    confidence=float(conf),
                    bbox_xyxy=tuple(float(v) for v in box),
                    timestamp_us=timestamp_us,
                )
            )
        logger.debug(
            "Detection: %d kept of %d (%.1f ms)",
            len(detections),
            xyxy.shape[0],
            latency_ms,
        )
        return detections

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device != "auto":
            return device
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"


if __name__ == "__main__":
    import numpy as np

    logging.basicConfig(level=logging.INFO)
    detector = YoloDetector()
    dummy = np.zeros((640, 640, 3), dtype=np.uint8)
    dets = detector.detect(dummy, timestamp_us=0)
    print(f"Detections on blank image: {len(dets)} (expected 0)")
