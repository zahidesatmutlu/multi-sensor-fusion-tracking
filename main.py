from __future__ import annotations

import cv2
import sys
import random
import logging
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, Tuple

from metrics import PerformanceMonitor
from modules.risk_scorer import RiskScorer
from modules.tracker import ByteTrackWrapper
from modules.projector import LidarToCameraProjector
from modules.kalman_filter import ConstantVelocityKF
from visualizer import FailureCaseRecorder, FrameVisualizer
from modules.data_loader import NuScenesLoader, SensorBundle
from modules.fusion import associate_detections_to_tracks, attach_lidar_depth
from config import (
    DEFAULT_DATA_ROOT,
    DEFAULT_MAX_FRAMES,
    FAILURE_CASES_DIR,
    KALMAN_DEFAULT_DT_S,
    LOG_LEVEL,
    NUSCENES_VERSION,
    RANDOM_SEED,
    TRACKER_LOG_PATH,
    VISUALIZED_FRAMES_DIR,
)

logger = logging.getLogger("pipeline")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-sensor fusion tracking pipeline.")
    parser.add_argument(
        "--data_path",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help=f"nuScenes data root (default: {DEFAULT_DATA_ROOT}).",
    )
    parser.add_argument(
        "--version",
        type=str,
        default=NUSCENES_VERSION,
        help="nuScenes dataset version.",
    )
    parser.add_argument(
        "--max_frames",
        type=int,
        default=DEFAULT_MAX_FRAMES,
        help="Maximum number of key-frames to process.",
    )
    parser.add_argument(
        "--scene_index",
        type=int,
        default=None,
        help="Restrict to a single scene index (optional).",
    )
    parser.add_argument(
        "--log_level",
        type=str,
        default=LOG_LEVEL,
        help="Logging level (DEBUG, INFO, WARNING).",
    )
    return parser.parse_args()


class Pipeline:
    """Stateful orchestrator that wires modules together."""

    def __init__(self) -> None:
        self.tracker = ByteTrackWrapper()
        self.scorer = RiskScorer(dt_s=KALMAN_DEFAULT_DT_S)
        self.visualizer = FrameVisualizer(VISUALIZED_FRAMES_DIR)
        self.failure_recorder = FailureCaseRecorder(FAILURE_CASES_DIR)
        self.metrics = PerformanceMonitor()
        self.kalmans: Dict[int, ConstantVelocityKF] = {}
        self._last_bbox_by_id: Dict[int, Tuple[float, float, float, float]] = {}

    # Frame loop

    def process(self, frame_index: int, bundle: SensorBundle) -> None:
        self.metrics.frame_begin()

        # Load image
        with self.metrics.stage("data_load"):
            image_bgr = cv2.imread(str(bundle.image_path))
            if image_bgr is None:
                logger.warning("Failed to read image %s", bundle.image_path)
                self.metrics.frame_end()
                return

        # Detection + tracking
        self.metrics.stages["detection"].append(0.0)
        with self.metrics.stage("tracking"):
            tracked_detections = self.tracker.update(image_bgr, bundle.timestamp_us)

        # LiDAR projection
        with self.metrics.stage("projection"):
            h, w = image_bgr.shape[:2]
            projector = LidarToCameraProjector(image_size_hw=(h, w))
            projected = projector.project(
                bundle.lidar_points if bundle.lidar_points is not None else np.zeros((0, 3)),
                sensor_calib=bundle.lidar_calib,
                sensor_ego_pose=bundle.lidar_ego_pose,
                camera_calib=bundle.camera_calib,
                camera_ego_pose=bundle.camera_ego_pose,
            )

        # Depth attribution + association
        with self.metrics.stage("fusion"):
            fused = attach_lidar_depth(tracked_detections, projected)
            assigned, unmatched_idx = associate_detections_to_tracks(
                tracked_detections,
                self._last_bbox_by_id,
            )
            # `tracker.update` already provides track_ids; we simply log how
            # many would have matched under our Hungarian gate.
            for det_idx in unmatched_idx:
                tracked_detections[det_idx].extras = {"camera_only_assoc": True}

        # Kalman + risk
        with self.metrics.stage("risk"):
            risks = []
            for fobj in fused:
                tid = fobj.track_id
                vel = None
                if tid is not None:
                    kf = self.kalmans.setdefault(
                        tid,
                        ConstantVelocityKF(initial_xy=np.array([fobj.distance_m or 0.0, 0.0])),
                    )
                    kf.predict(KALMAN_DEFAULT_DT_S)
                    if fobj.distance_m is not None:
                        kf.update(
                            np.array([fobj.distance_m, 0.0]),
                            source="lidar" if not fobj.camera_only else "camera",
                        )
                    vel = (float(kf.velocity[0]), float(kf.velocity[1]))
                    logger.debug(
                        "track=%d covariance_trace=%.3f", tid, kf.covariance_trace()
                    )
                risks.append(self.scorer.score(fobj, kalman_velocity_xy=vel))

        # Visualisation + failure cases
        with self.metrics.stage("visualize"):
            self.visualizer.draw(image_bgr, fused, risks, projected, frame_index)
            self.failure_recorder.observe(frame_index, fused)
            self.failure_recorder.maybe_capture(frame_index, image_bgr, self.tracker.events())

        # Update last bbox lookup for next frame's Hungarian gate
        self._last_bbox_by_id = {
            det.track_id: det.bbox_xyxy
            for det in tracked_detections
            if det.track_id is not None
        }
        self.metrics.frame_end()
        logger.info(
            "frame=%d detections=%d failure_cases=%d",
            frame_index,
            len(tracked_detections),
            len(self.failure_recorder.cases()),
        )

    def run(self, data_path: Path, version: str, max_frames: int, scene_index: int = None) -> None:
        loader = NuScenesLoader(
            data_root=data_path,
            version=version,
            max_frames=max_frames,
            scene_index=scene_index,
        )
        for frame_index, bundle in enumerate(loader):
            self.process(frame_index, bundle)

        self.tracker.dump_log(TRACKER_LOG_PATH)
        self.metrics.dump()
        logger.info("Pipeline finished — failure cases: %d", len(self.failure_recorder.cases()))

def main() -> int:
    args = _parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    if not args.data_path.exists():
        logger.error(
            "Dataset path '%s' does not exist. Download nuScenes mini to that "
            "directory first (see README).",
            args.data_path,
        )
        return 1

    pipeline = Pipeline()
    pipeline.run(
        data_path=args.data_path,
        version=args.version,
        max_frames=args.max_frames,
        scene_index=args.scene_index,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
