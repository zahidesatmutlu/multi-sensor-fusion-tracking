from __future__ import annotations

import json
import logging
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
from dataclasses import dataclass, field

from modules.detector import Detection
from config import (
    DETECTION_DEVICE,
    ID_SWITCH_IOU_THRESHOLD,
    RELEVANT_COCO_CLASSES,
    TRACKER_CONFIG_NAME,
    TRACKER_LOG_PATH,
    TRACK_LOST_AGE_FRAMES,
    TRACK_PERSIST,
    YOLO_CONFIDENCE_THRESHOLD,
    YOLO_IOU_THRESHOLD,
    YOLO_MODEL_NAME,
)

logger = logging.getLogger(__name__)


@dataclass
class TrackerEvent:
    """Structured tracker event for downstream analysis."""

    frame_index: int
    timestamp_us: int
    event: str # 'lost' | 'id_switch' | 'birth'
    track_id: int
    details: dict = field(default_factory=dict)

def _bbox_iou(a: Tuple[float, ...], b: Tuple[float, ...]) -> float:
    """Compute IoU between two axis-aligned (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, inter_x2 - inter_x1), max(0.0, inter_y2 - inter_y1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0

class ByteTrackWrapper:
    """Ultralytics YOLO + ByteTrack convenience wrapper."""

    def __init__(
        self,
        model_name: str = YOLO_MODEL_NAME,
        tracker_cfg: str = TRACKER_CONFIG_NAME,
        device: str = DETECTION_DEVICE,
        conf: float = YOLO_CONFIDENCE_THRESHOLD,
        iou: float = YOLO_IOU_THRESHOLD,
    ) -> None:
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "ultralytics is required for tracking. Install via uv pip."
            ) from exc

        self._model = YOLO(model_name)
        self._tracker_cfg = tracker_cfg
        self._device = self._resolve_device(device)
        self._conf = conf
        self._iou = iou
        self._allow = set(RELEVANT_COCO_CLASSES)
        self._names = self._model.names

        # Bookkeeping
        self._last_bbox_by_id: Dict[int, Tuple[float, float, float, float]] = {}
        self._last_seen_frame: Dict[int, int] = {}
        self._events: List[TrackerEvent] = []
        self._frame_index: int = -1

        logger.info(
            "ByteTrackWrapper ready — model=%s tracker=%s device=%s",
            model_name,
            tracker_cfg,
            self._device,
        )

    def update(self, image_bgr: np.ndarray, timestamp_us: int) -> List[Detection]:
        """Run detection + tracking on a single image, return tracked detections."""
        self._frame_index += 1
        results = self._model.track(
            source=image_bgr,
            persist=TRACK_PERSIST,
            tracker=self._tracker_cfg,
            conf=self._conf,
            iou=self._iou,
            device=self._device,
            verbose=False,
        )
        if not results:
            return []

        boxes = results[0].boxes
        tracked: List[Detection] = []
        active_ids: set[int] = set()

        if boxes is None or boxes.xyxy is None:
            self._log_lost(timestamp_us, active_ids)
            return tracked

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy() if boxes.conf is not None else np.ones(len(xyxy))
        cls_ids = (
            boxes.cls.cpu().numpy().astype(int)
            if boxes.cls is not None
            else np.zeros(len(xyxy), dtype=int)
        )
        track_ids = (
            boxes.id.cpu().numpy().astype(int)
            if boxes.id is not None
            else np.full(len(xyxy), -1, dtype=int)
        )

        for box, conf, cid, tid in zip(xyxy, confs, cls_ids, track_ids):
            name = self._names.get(int(cid), str(cid))
            if name not in self._allow:
                continue
            bbox = tuple(float(v) for v in box)
            if int(tid) >= 0:
                self._check_id_switch(int(tid), bbox, timestamp_us)
                self._last_bbox_by_id[int(tid)] = bbox
                self._last_seen_frame[int(tid)] = self._frame_index
            if int(tid) >= 0 and int(tid) not in active_ids and self._is_birth(int(tid)):
                self._events.append(
                    TrackerEvent(
                        frame_index=self._frame_index,
                        timestamp_us=timestamp_us,
                        event="birth",
                        track_id=int(tid),
                        details={"class": name, "conf": float(conf)},
                    )
                )
            active_ids.add(int(tid))
            tracked.append(
                Detection(
                    class_id=int(cid),
                    class_name=name,
                    confidence=float(conf),
                    bbox_xyxy=bbox,
                    timestamp_us=timestamp_us,
                    track_id=int(tid) if int(tid) >= 0 else None,
                )
            )
        self._log_lost(timestamp_us, active_ids)
        return tracked

    def events(self) -> List[TrackerEvent]:
        return list(self._events)

    def dump_log(self, path: Path = TRACKER_LOG_PATH) -> None:
        """Persist the in-memory tracker event log to disk as JSON."""
        path = Path(path)
        payload = [
            {
                "frame_index": e.frame_index,
                "timestamp_us": e.timestamp_us,
                "event": e.event,
                "track_id": e.track_id,
                "details": e.details,
            }
            for e in self._events
        ]
        path.write_text(json.dumps(payload, indent=2))
        logger.info("Tracker log written to %s (%d events)", path, len(payload))

    def _is_birth(self, tid: int) -> bool:
        # Birth if we've never seen this id before this frame
        return self._last_seen_frame.get(tid) == self._frame_index and tid not in {
            ev.track_id for ev in self._events if ev.event == "birth"
        }

    def _check_id_switch(
        self,
        tid: int,
        new_bbox: Tuple[float, ...],
        timestamp_us: int,
    ) -> None:
        prev = self._last_bbox_by_id.get(tid)
        if prev is None:
            return
        iou = _bbox_iou(prev, new_bbox)
        if iou < ID_SWITCH_IOU_THRESHOLD:
            self._events.append(
                TrackerEvent(
                    frame_index=self._frame_index,
                    timestamp_us=timestamp_us,
                    event="id_switch",
                    track_id=tid,
                    details={"prev_bbox": prev, "new_bbox": new_bbox, "iou": iou},
                )
            )

    def _log_lost(self, timestamp_us: int, active_ids: set[int]) -> None:
        for tid, last_frame in list(self._last_seen_frame.items()):
            if tid in active_ids:
                continue
            age = self._frame_index - last_frame
            if age == TRACK_LOST_AGE_FRAMES:
                self._events.append(
                    TrackerEvent(
                        frame_index=self._frame_index,
                        timestamp_us=timestamp_us,
                        event="lost",
                        track_id=tid,
                        details={"missed_frames": age},
                    )
                )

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
    logging.basicConfig(level=logging.INFO)
    tracker = ByteTrackWrapper()
    blank = np.zeros((640, 640, 3), dtype=np.uint8)
    results = tracker.update(blank, timestamp_us=0)
    print(f"tracked: {len(results)}; events: {len(tracker.events())}")
