from __future__ import annotations

import logging
import numpy as np
from dataclasses import dataclass, field
from scipy.optimize import linear_sum_assignment
from typing import Dict, List, Optional, Sequence, Tuple

from modules.tracker import _bbox_iou
from modules.detector import Detection
from modules.projector import ProjectedPoints
from config import (
    ASSOCIATION_MAX_COST,
    LIDAR_DEPTH_AGGREGATION_TOPK,
    MIN_LIDAR_POINTS_IN_BBOX,
)

logger = logging.getLogger(__name__)


@dataclass
class FusedObject:
    """A camera detection enriched with LiDAR-derived 3-D distance."""

    detection: Detection
    distance_m: Optional[float]
    lidar_point_count: int
    camera_only: bool
    track_id: Optional[int] = None
    extras: dict = field(default_factory=dict)


def attach_lidar_depth(
    detections: Sequence[Detection],
    projected_lidar: ProjectedPoints,
) -> List[FusedObject]:
    """
    Attach a LiDAR-derived distance estimate to each detection.

    Args:
        detections: Camera detections for the current frame.
        projected_lidar: LiDAR points projected into the camera image.

    Returns:
        A list of `FusedObject` of the same length and ordering as
        `detections`.
    """
    fused: List[FusedObject] = []
    if projected_lidar.uv.shape[0] == 0:
        for det in detections:
            fused.append(
                FusedObject(
                    detection=det,
                    distance_m=None,
                    lidar_point_count=0,
                    camera_only=True,
                    track_id=det.track_id,
                )
            )
        return fused

    uv = projected_lidar.uv
    depths = projected_lidar.depths
    for det in detections:
        x1, y1, x2, y2 = det.bbox_xyxy
        in_box = (
            (uv[:, 0] >= x1) & (uv[:, 0] <= x2)
            & (uv[:, 1] >= y1) & (uv[:, 1] <= y2)
        )
        sub_depths = depths[in_box]
        count = int(sub_depths.shape[0])

        if count < MIN_LIDAR_POINTS_IN_BBOX:
            fused.append(
                FusedObject(
                    detection=det,
                    distance_m=None,
                    lidar_point_count=count,
                    camera_only=True,
                    track_id=det.track_id,
                )
            )
            continue

        nearest = np.sort(sub_depths)[: LIDAR_DEPTH_AGGREGATION_TOPK]
        distance = float(np.median(nearest))
        fused.append(
            FusedObject(
                detection=det,
                distance_m=distance,
                lidar_point_count=count,
                camera_only=False,
                track_id=det.track_id,
            )
        )
    return fused

# Hungarian association
def associate_detections_to_tracks(
    detections: Sequence[Detection],
    predicted_tracks: Dict[int, Tuple[float, float, float, float]],
    max_cost: float = ASSOCIATION_MAX_COST,
) -> Tuple[Dict[int, int], List[int]]:
    """Hungarian association between current detections and predicted tracks.

    Args:
        detections: Current frame detections.
        predicted_tracks: Mapping `{track_id: predicted_bbox_xyxy}`.
        max_cost: Reject assignments whose cost (1 - IoU) exceeds this value.

    Returns:
        (assigned, unmatched):
            assigned: `{detection_index: track_id}`.
            unmatched: List of detection indices with no track assigned.
    """
    if not detections or not predicted_tracks:
        return {}, list(range(len(detections)))

    track_ids = list(predicted_tracks.keys())
    cost = np.ones((len(detections), len(track_ids)), dtype=np.float64)
    for i, det in enumerate(detections):
        for j, tid in enumerate(track_ids):
            iou = _bbox_iou(det.bbox_xyxy, predicted_tracks[tid])
            cost[i, j] = 1.0 - iou

    det_idx, trk_idx = linear_sum_assignment(cost)
    assigned: Dict[int, int] = {}
    matched_det = set()
    for di, tj in zip(det_idx, trk_idx):
        if cost[di, tj] <= max_cost:
            assigned[int(di)] = int(track_ids[tj])
            matched_det.add(int(di))

    unmatched = [i for i in range(len(detections)) if i not in matched_det]
    logger.debug(
        "Hungarian: %d/%d detections matched (max_cost=%.2f)",
        len(assigned),
        len(detections),
        max_cost,
    )
    return assigned, unmatched


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    d1 = Detection(2, "car", 0.9, (10, 10, 100, 100), 0, track_id=None)
    d2 = Detection(2, "car", 0.8, (200, 50, 280, 130), 0, track_id=None)
    tracks = {7: (12, 12, 102, 102), 9: (500, 500, 600, 600)}
    assigned, unmatched = associate_detections_to_tracks([d1, d2], tracks)
    print("assigned:", assigned, "unmatched:", unmatched)
