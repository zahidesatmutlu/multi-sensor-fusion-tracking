from __future__ import annotations

from typing import Tuple
from pathlib import Path
from dataclasses import dataclass


# Paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT: Path = PROJECT_ROOT / "data" / "nuscenes"
VISUALIZED_FRAMES_DIR: Path = PROJECT_ROOT / "visualized_frames"
FAILURE_CASES_DIR: Path = PROJECT_ROOT / "failure_cases"
METRICS_REPORT_PATH: Path = PROJECT_ROOT / "metrics_report.json"
TRACKER_LOG_PATH: Path = PROJECT_ROOT / "tracker_log.json"


# Dataset
NUSCENES_VERSION: str = "v1.0-mini"
CAMERA_CHANNEL: str = "CAM_FRONT"
LIDAR_CHANNEL: str = "LIDAR_TOP"
RADAR_CHANNEL: str = "RADAR_FRONT"
# Nominal sensor frequencies (Hz)
SENSOR_FREQUENCIES_HZ: dict = {
    "CAM_FRONT": 12.0,
    "LIDAR_TOP": 20.0,
    "RADAR_FRONT": 13.0,
    "IMU_GPS": 100.0,
}

# Maximum samples to process per run (default for the assignment: ≥ 10 frames)
DEFAULT_MAX_FRAMES: int = 20


# Detection
YOLO_MODEL_NAME: str = "yolov8s.pt"
YOLO_CONFIDENCE_THRESHOLD: float = 0.30
YOLO_IOU_THRESHOLD: float = 0.45
RELEVANT_COCO_CLASSES: Tuple[str, ...] = (
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "boat",
)
DETECTION_DEVICE: str = "mps"  # "cpu" | "mps" | "cuda" | "auto"

# Tracking
TRACKER_CONFIG_NAME: str = "bytetrack.yaml"  # ultralytics built-in
TRACK_PERSIST: bool = True
TRACK_LOST_AGE_FRAMES: int = 5  # mark a track as lost after this many missing frames
ID_SWITCH_IOU_THRESHOLD: float = 0.3  # below this cause potential ID switch


# Projection (LiDAR to camera image)
# Drop points that fall behind the camera or beyond this depth (metres)
MIN_PROJECTION_DEPTH_M: float = 1.0
MAX_PROJECTION_DEPTH_M: float = 80.0
LIDAR_OVERLAY_POINT_RADIUS_PX: int = 2
DEPTH_COLORMAP_MIN_M: float = 1.0
DEPTH_COLORMAP_MAX_M: float = 60.0


# Fusion / Association
# Maximum allowed 1 - IoU cost for Hungarian assignment between detection and
# track predictions. Detections above this cost remain unmatched.
ASSOCIATION_MAX_COST: float = 0.7
# Minimum LiDAR points that must fall inside a bbox to trust the depth estimate
MIN_LIDAR_POINTS_IN_BBOX: int = 3
# Depth is taken as the median of the closest-N points inside the bbox
LIDAR_DEPTH_AGGREGATION_TOPK: int = 10


# Risk scoring
@dataclass(frozen=True)
class RiskWeights:
    """
    Weights for the risk-score linear combination.

    Rationale:
        w1 (0.40) - proximity dominates in defence/maritime collision avoidance.
        w2 (0.30) - closing speed captures *imminence* of contact.
        w3 (0.20) - camera confidence reflects perceptual certainty.
        w4 (0.10) - LiDAR-matched bonus rewards multi-modal evidence.
    """

    w1_distance: float = 0.40
    w2_closing_speed: float = 0.30
    w3_camera_conf: float = 0.20
    w4_lidar_bonus: float = 0.10


RISK_WEIGHTS: RiskWeights = RiskWeights()
RISK_HIGH_THRESHOLD: float = 0.70
RISK_MEDIUM_THRESHOLD: float = 0.40
LIDAR_MATCH_BONUS: float = 0.20  # added when a track has a LiDAR-matched depth

# Normalisation constants for the risk formula (so each term ∈ [0, 1])
RISK_NORM_INV_DISTANCE_M: float = 50.0  # distance below 1/50 m saturates to 1.0
RISK_NORM_CLOSING_SPEED_MPS: float = 20.0  # >20 m/s closing -> 1.0


# Kalman filter (constant-velocity 2D)
@dataclass(frozen=True)
class KalmanParams:
    """Process / measurement noise for a CV Kalman filter on (x, y, vx, vy)."""

    process_noise_pos: float = 1.0 # m^2
    process_noise_vel: float = 4.0 # (m/s)^2
    meas_noise_lidar_pos: float = 0.25 # m^2 (LiDAR is accurate)
    meas_noise_camera_pos: float = 4.0 # m^2 (camera-only ground-plane est.)
    initial_pos_variance: float = 10.0
    initial_vel_variance: float = 25.0


KALMAN_PARAMS: KalmanParams = KalmanParams()
KALMAN_DEFAULT_DT_S: float = 0.5 # nuScenes key-frame interval (≈ 2 Hz samples)

# Visualisation
@dataclass(frozen=True)
class RiskColorsBGR:
    """OpenCV BGR colour codes for risk overlays."""

    high: Tuple[int, int, int] = (0, 0, 255) # red
    medium: Tuple[int, int, int] = (0, 200, 255) # yellow
    low: Tuple[int, int, int] = (0, 200, 0) # green


RISK_COLORS: RiskColorsBGR = RiskColorsBGR()
BBOX_THICKNESS_PX: int = 2
FONT_SCALE: float = 0.55
FONT_THICKNESS_PX: int = 1


# Metrics
METRIC_STAGES: Tuple[str, ...] = (
    "data_load",
    "detection",
    "projection",
    "tracking",
    "fusion",
    "risk",
    "visualize",
)
METRICS_PLOT_WIDTH: int = 900
METRICS_PLOT_HEIGHT: int = 500


# Misc
RANDOM_SEED: int = 42
LOG_LEVEL: str = "INFO"


if __name__ == "__main__":
    # Quick sanity print to confirm config is importable.
    print(f"PROJECT_ROOT = {PROJECT_ROOT}")
    print(f"NUSCENES_VERSION = {NUSCENES_VERSION}")
    print(f"YOLO_MODEL_NAME = {YOLO_MODEL_NAME}")
    print(f"RISK_WEIGHTS = {RISK_WEIGHTS}")
    print(f"KALMAN_PARAMS = {KALMAN_PARAMS}")
