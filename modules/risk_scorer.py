from __future__ import annotations

import logging
import numpy as np
from enum import Enum
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from modules.fusion import FusedObject
from config import (
    LIDAR_MATCH_BONUS,
    RISK_HIGH_THRESHOLD,
    RISK_MEDIUM_THRESHOLD,
    RISK_NORM_CLOSING_SPEED_MPS,
    RISK_NORM_INV_DISTANCE_M,
    RISK_WEIGHTS,
)

logger = logging.getLogger(__name__)


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


@dataclass
class RiskAssessment:
    """Risk score and classification for a single object."""

    track_id: Optional[int]
    score: float
    level: RiskLevel
    components: Dict[str, float]
    distance_m: Optional[float]
    closing_speed_mps: float


class RiskScorer:
    """Stateful scorer that remembers the previous distance per track id."""

    def __init__(self, dt_s: float) -> None:
        """Initialise the scorer.

        Args:
            dt_s: Frame interval in seconds, used to derive closing speed
                  when no Kalman velocity is available.
        """
        self._dt_s = dt_s
        self._prev_distance: Dict[int, float] = {}

    def score(
        self,
        fused: FusedObject,
        kalman_velocity_xy: Optional[Tuple[float, float]] = None,
    ) -> RiskAssessment:
        """Compute a `RiskAssessment` for one fused object."""
        track_id = fused.track_id
        distance = fused.distance_m
        camera_conf = fused.detection.confidence

        # Closing speed
        closing_speed = self._compute_closing_speed(
            track_id=track_id,
            distance=distance,
            kalman_velocity=kalman_velocity_xy,
        )
        if track_id is not None and distance is not None:
            self._prev_distance[track_id] = distance

        # Components
        f_dist = (
            float(np.clip((1.0 / distance) / (1.0 / RISK_NORM_INV_DISTANCE_M), 0.0, 1.0))
            if distance and distance > 0
            else 0.0
        )
        f_close = float(np.clip(max(closing_speed, 0.0) / RISK_NORM_CLOSING_SPEED_MPS, 0.0, 1.0))
        f_conf = float(np.clip(camera_conf, 0.0, 1.0))
        f_lidar = 0.0 if fused.camera_only else LIDAR_MATCH_BONUS

        score = (
            RISK_WEIGHTS.w1_distance * f_dist
            + RISK_WEIGHTS.w2_closing_speed * f_close
            + RISK_WEIGHTS.w3_camera_conf * f_conf
            + RISK_WEIGHTS.w4_lidar_bonus * f_lidar
        )
        score = float(np.clip(score, 0.0, 1.0))
        level = self._classify(score)

        return RiskAssessment(
            track_id=track_id,
            score=score,
            level=level,
            components={
                "f_dist": f_dist,
                "f_close": f_close,
                "f_conf": f_conf,
                "f_lidar": f_lidar,
            },
            distance_m=distance,
            closing_speed_mps=closing_speed,
        )

    def _compute_closing_speed(
        self,
        track_id: Optional[int],
        distance: Optional[float],
        kalman_velocity: Optional[Tuple[float, float]],
    ) -> float:
        """
        Closing speed estimation.

        Preference order:
            1. Kalman velocity component along the line-of-sight (when we
               have both a distance and (vx, vy)). We approximate LOS as the
               unit vector from ego to the object on the BEV plane.
            2. Finite-difference of distance.
            3. Zero.
        """
        if kalman_velocity is not None and distance is not None and distance > 1e-6:
            vx, vy = kalman_velocity
            return float(-vx)

        if track_id is not None and distance is not None:
            prev = self._prev_distance.get(track_id)
            if prev is not None and self._dt_s > 0:
                return float((prev - distance) / self._dt_s)
        return 0.0

    @staticmethod
    def _classify(score: float) -> RiskLevel:
        if score >= RISK_HIGH_THRESHOLD:
            return RiskLevel.HIGH
        if score >= RISK_MEDIUM_THRESHOLD:
            return RiskLevel.MEDIUM
        return RiskLevel.LOW


if __name__ == "__main__":
    from modules.detector import Detection

    logging.basicConfig(level=logging.INFO)
    scorer = RiskScorer(dt_s=0.5)
    det = Detection(2, "car", 0.85, (0, 0, 10, 10), 0, track_id=1)
    fused = FusedObject(detection=det, distance_m=8.0, lidar_point_count=12, camera_only=False, track_id=1)
    r1 = scorer.score(fused)
    print(r1)
    fused2 = FusedObject(detection=det, distance_m=5.0, lidar_point_count=12, camera_only=False, track_id=1)
    r2 = scorer.score(fused2)
    print(r2)
