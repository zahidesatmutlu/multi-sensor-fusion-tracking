from __future__ import annotations

import logging
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, Iterator, Optional

from config import (
    CAMERA_CHANNEL,
    DEFAULT_MAX_FRAMES,
    LIDAR_CHANNEL,
    NUSCENES_VERSION,
    RADAR_CHANNEL,
    SENSOR_FREQUENCIES_HZ,
)

logger = logging.getLogger(__name__)


@dataclass
class SensorCalibration:
    """
    Extrinsic + intrinsic parameters for a single sensor.

    Attributes:
        translation: (3,) translation T_sensor->ego (metres).
        rotation: (4,) unit quaternion (w, x, y, z) of R_sensor->ego.
        intrinsic: (3, 3) camera intrinsic matrix K (None for LiDAR/radar).
    """

    translation: np.ndarray
    rotation: np.ndarray
    intrinsic: Optional[np.ndarray] = None


@dataclass
class EgoPose:
    """Ego-vehicle pose in the global frame at a given timestamp."""

    translation: np.ndarray # (3,)
    rotation: np.ndarray # (4,) quaternion w,x,y,z
    timestamp_us: int # microseconds


@dataclass
class SensorBundle:
    """One synchronised key-frame bundle of camera + LiDAR + radar data."""

    sample_token: str
    timestamp_us: int

    # Camera
    image_path: Path
    camera_calib: SensorCalibration
    camera_ego_pose: EgoPose
    camera_timestamp_us: int

    # LiDAR
    lidar_path: Optional[Path]
    lidar_points: Optional[np.ndarray] # (N, 4) x, y, z, intensity in sensor frame
    lidar_calib: Optional[SensorCalibration]
    lidar_ego_pose: Optional[EgoPose]
    lidar_timestamp_us: Optional[int]

    # Radar
    radar_path: Optional[Path]
    radar_points: Optional[np.ndarray] # (M, 5+) x, y, z, vx_comp, vy_comp, …
    radar_calib: Optional[SensorCalibration]
    radar_ego_pose: Optional[EgoPose]
    radar_timestamp_us: Optional[int]

    # Diagnostics
    sync_deltas_ms: Dict[str, float] = field(default_factory=dict)


class NuScenesLoader:
    """
    Iterate over nuScenes mini key-frames yielding `SensorBundle` objects.

    The loader uses the official `nuscenes-devkit` to resolve sample tokens
    and calibration data, then loads raw point-cloud / image files lazily.
    """

    def __init__(
        self,
        data_root: Path,
        version: str = NUSCENES_VERSION,
        max_frames: int = DEFAULT_MAX_FRAMES,
        scene_index: Optional[int] = None,
    ) -> None:
        """
        Initialise the loader.

        Args:
            data_root: Root directory containing the nuScenes dataset.
            version: Dataset version (default 'v1.0-mini').
            max_frames: Hard limit on the number of samples yielded.
            scene_index: If given, restrict iteration to a single scene index.
        """
        try:
            from nuscenes.nuscenes import NuScenes
        except ImportError as exc:
            raise ImportError(
                "nuscenes-devkit is required. Install with `uv pip install nuscenes-devkit`."
            ) from exc

        self._nusc = NuScenes(version=version, dataroot=str(data_root), verbose=False)
        self._data_root = Path(data_root)
        self._max_frames = max_frames
        self._scene_index = scene_index

        logger.info(
            "NuScenesLoader ready — version=%s scenes=%d max_frames=%d",
            version,
            len(self._nusc.scene),
            max_frames,
        )
        logger.info("Nominal sensor frequencies (Hz): %s", SENSOR_FREQUENCIES_HZ)

    def __iter__(self) -> Iterator[SensorBundle]:
        scenes = (
            [self._nusc.scene[self._scene_index]]
            if self._scene_index is not None
            else self._nusc.scene
        )

        yielded = 0
        for scene in scenes:
            sample_token = scene["first_sample_token"]
            while sample_token and yielded < self._max_frames:
                sample = self._nusc.get("sample", sample_token)
                bundle = self._build_bundle(sample)
                if bundle is not None:
                    yielded += 1
                    yield bundle
                sample_token = sample["next"]
            if yielded >= self._max_frames:
                break

    def __len__(self) -> int:
        return self._max_frames

    def _build_bundle(self, sample: dict) -> Optional[SensorBundle]:
        try:
            cam_data = self._nusc.get("sample_data", sample["data"][CAMERA_CHANNEL])
            lidar_data = self._nusc.get("sample_data", sample["data"][LIDAR_CHANNEL])
            radar_data = (
                self._nusc.get("sample_data", sample["data"][RADAR_CHANNEL])
                if RADAR_CHANNEL in sample["data"]
                else None
            )
        except KeyError as exc:
            logger.warning("Missing sensor channel in sample %s: %s", sample["token"], exc)
            return None

        cam_calib = self._calibration(cam_data["calibrated_sensor_token"])
        cam_pose = self._ego_pose(cam_data["ego_pose_token"], cam_data["timestamp"])
        image_path = self._data_root / cam_data["filename"]

        lidar_calib = self._calibration(lidar_data["calibrated_sensor_token"])
        lidar_pose = self._ego_pose(lidar_data["ego_pose_token"], lidar_data["timestamp"])
        lidar_path = self._data_root / lidar_data["filename"]
        lidar_points = self._load_lidar(lidar_path)

        radar_calib = radar_points = radar_pose = radar_path = None
        radar_ts: Optional[int] = None
        if radar_data is not None:
            radar_calib = self._calibration(radar_data["calibrated_sensor_token"])
            radar_pose = self._ego_pose(radar_data["ego_pose_token"], radar_data["timestamp"])
            radar_path = self._data_root / radar_data["filename"]
            radar_points = self._load_radar(radar_path)
            radar_ts = radar_data["timestamp"]

        # Sync deltas (ms) - camera as reference
        cam_ts = cam_data["timestamp"]
        lidar_ts = lidar_data["timestamp"]
        sync = {"lidar_minus_cam_ms": (lidar_ts - cam_ts) / 1000.0}
        if radar_ts is not None:
            sync["radar_minus_cam_ms"] = (radar_ts - cam_ts) / 1000.0
        logger.debug("sample=%s sync(ms)=%s", sample["token"], sync)

        return SensorBundle(
            sample_token=sample["token"],
            timestamp_us=sample["timestamp"],
            image_path=image_path,
            camera_calib=cam_calib,
            camera_ego_pose=cam_pose,
            camera_timestamp_us=cam_ts,
            lidar_path=lidar_path,
            lidar_points=lidar_points,
            lidar_calib=lidar_calib,
            lidar_ego_pose=lidar_pose,
            lidar_timestamp_us=lidar_ts,
            radar_path=radar_path,
            radar_points=radar_points,
            radar_calib=radar_calib,
            radar_ego_pose=radar_pose,
            radar_timestamp_us=radar_ts,
            sync_deltas_ms=sync,
        )

    def _calibration(self, token: str) -> SensorCalibration:
        rec = self._nusc.get("calibrated_sensor", token)
        intrinsic = (
            np.asarray(rec["camera_intrinsic"], dtype=np.float64)
            if rec["camera_intrinsic"]
            else None
        )
        return SensorCalibration(
            translation=np.asarray(rec["translation"], dtype=np.float64),
            rotation=np.asarray(rec["rotation"], dtype=np.float64),
            intrinsic=intrinsic,
        )

    def _ego_pose(self, token: str, timestamp_us: int) -> EgoPose:
        rec = self._nusc.get("ego_pose", token)
        return EgoPose(
            translation=np.asarray(rec["translation"], dtype=np.float64),
            rotation=np.asarray(rec["rotation"], dtype=np.float64),
            timestamp_us=timestamp_us,
        )

    @staticmethod
    def _load_lidar(path: Path) -> np.ndarray:
        """Load a nuScenes LiDAR sweep (.pcd.bin) -> (N, 4) float32 array."""
        arr = np.fromfile(str(path), dtype=np.float32)
        # Each point is (x, y, z, intensity, ring) — 5 floats in nuScenes
        if arr.size % 5 == 0:
            arr = arr.reshape(-1, 5)
            return arr[:, :4]
        # Fallback to 4-column layout.
        return arr.reshape(-1, 4)

    @staticmethod
    def _load_radar(path: Path) -> Optional[np.ndarray]:
        """Load a nuScenes radar sweep (.pcd) via the devkit helper."""
        try:
            from nuscenes.utils.data_classes import RadarPointCloud
        except ImportError:
            return None
        pc = RadarPointCloud.from_file(str(path))
        return pc.points.T.astype(np.float32) # (M, 18) — first 3 cols are x,y,z


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from config import DEFAULT_DATA_ROOT

    if not DEFAULT_DATA_ROOT.exists():
        print(f"Data root not found at {DEFAULT_DATA_ROOT}; skipping live test.")
    else:
        loader = NuScenesLoader(DEFAULT_DATA_ROOT, max_frames=2)
        for i, bundle in enumerate(loader):
            print(f"[{i}] sample={bundle.sample_token} sync={bundle.sync_deltas_ms}")
