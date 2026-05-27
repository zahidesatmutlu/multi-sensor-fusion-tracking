from __future__ import annotations

import logging
import numpy as np
from typing import Tuple
from dataclasses import dataclass
from pyquaternion import Quaternion

from modules.data_loader import EgoPose, SensorCalibration
from config import (
    DEPTH_COLORMAP_MAX_M,
    DEPTH_COLORMAP_MIN_M,
    LIDAR_OVERLAY_POINT_RADIUS_PX,
    MAX_PROJECTION_DEPTH_M,
    MIN_PROJECTION_DEPTH_M,
)

logger = logging.getLogger(__name__)


@dataclass
class ProjectedPoints:
    """
    Result of a 3-D -> 2-D projection.

    Attributes:
        uv: (K, 2) pixel coordinates (float, sub-pixel allowed).
        depths: (K,) camera-frame z values (metres), strictly positive.
        mask: (N,) bool mask into the original point array.
    """

    uv: np.ndarray
    depths: np.ndarray
    mask: np.ndarray

def _quat_to_R(q: np.ndarray) -> np.ndarray:
    """Convert a (w, x, y, z) quaternion to a 3x3 rotation matrix."""
    return Quaternion(q).rotation_matrix

def _build_transform(translation: np.ndarray, rotation_q: np.ndarray) -> np.ndarray:
    """Build a 4x4 homogeneous transform from translation + quaternion."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = _quat_to_R(rotation_q)
    T[:3, 3] = translation
    return T

class LidarToCameraProjector:
    """
    Project sensor-frame 3-D points onto a camera image.

    Designed for nuScenes but generic to any sensor whose calibration is
    expressed as (translation, quaternion) in ego coordinates plus a global
    `ego_pose` per timestamp.
    """

    def __init__(self, image_size_hw: Tuple[int, int]) -> None:
        """Initialise the projector.

        Args:
            image_size_hw: (height, width) of the target camera image.
        """
        self._h, self._w = image_size_hw

    def project(
        self,
        points_sensor: np.ndarray,
        sensor_calib: SensorCalibration,
        sensor_ego_pose: EgoPose,
        camera_calib: SensorCalibration,
        camera_ego_pose: EgoPose,
    ) -> ProjectedPoints:
        """
        Project an (N, 3) point array from sensor to image.

        Args:
            points_sensor: (N, ≥3) array; only the first three columns are used.
            sensor_calib: Source sensor's calibration record.
            sensor_ego_pose: Ego pose at the source sensor's timestamp.
            camera_calib: Camera calibration (must contain `intrinsic`).
            camera_ego_pose: Ego pose at the camera timestamp.

        Returns:
            ProjectedPoints with in-image, in-depth points.
        """
        if camera_calib.intrinsic is None:
            raise ValueError("camera_calib.intrinsic is required for projection.")

        pts = np.asarray(points_sensor, dtype=np.float64)[:, :3]
        n = pts.shape[0]
        if n == 0:
            empty_uv = np.zeros((0, 2), dtype=np.float64)
            return ProjectedPoints(empty_uv, np.zeros(0), np.zeros(0, dtype=bool))

        # Chain of homogeneous transforms
        T_sensor_to_ego_s = _build_transform(sensor_calib.translation, sensor_calib.rotation)
        T_ego_s_to_global = _build_transform(sensor_ego_pose.translation, sensor_ego_pose.rotation)
        T_global_to_ego_c = np.linalg.inv(
            _build_transform(camera_ego_pose.translation, camera_ego_pose.rotation)
        )
        T_ego_c_to_cam = np.linalg.inv(
            _build_transform(camera_calib.translation, camera_calib.rotation)
        )

        T_total = T_ego_c_to_cam @ T_global_to_ego_c @ T_ego_s_to_global @ T_sensor_to_ego_s

        # Apply transform
        pts_hom = np.concatenate([pts, np.ones((n, 1))], axis=1)  # (N, 4)
        pts_cam = (T_total @ pts_hom.T).T[:, :3]  # (N, 3)

        depths = pts_cam[:, 2]
        depth_mask = (depths > MIN_PROJECTION_DEPTH_M) & (depths < MAX_PROJECTION_DEPTH_M)

        K = camera_calib.intrinsic
        pts_img_hom = (K @ pts_cam.T).T  # (N, 3)
        uv = pts_img_hom[:, :2] / pts_img_hom[:, 2:3]

        in_frame_mask = (
            (uv[:, 0] >= 0)
            & (uv[:, 0] < self._w)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < self._h)
        )
        final_mask = depth_mask & in_frame_mask

        return ProjectedPoints(uv=uv[final_mask], depths=depths[final_mask], mask=final_mask)

    @staticmethod
    def overlay_on_image(
        image_bgr: np.ndarray,
        projected: ProjectedPoints,
        point_radius: int = LIDAR_OVERLAY_POINT_RADIUS_PX,
        depth_min_m: float = DEPTH_COLORMAP_MIN_M,
        depth_max_m: float = DEPTH_COLORMAP_MAX_M,
    ) -> np.ndarray:
        """Draw projected points coloured by depth onto a copy of the image."""
        import cv2 

        canvas = image_bgr.copy()
        if projected.uv.shape[0] == 0:
            return canvas

        clipped = np.clip(projected.depths, depth_min_m, depth_max_m)
        normalised = (clipped - depth_min_m) / max(depth_max_m - depth_min_m, 1e-6)
        scaled = (normalised * 255).astype(np.uint8)
        colours = cv2.applyColorMap(scaled.reshape(-1, 1), cv2.COLORMAP_JET).reshape(-1, 3)

        for (u, v), bgr in zip(projected.uv.astype(int), colours):
            cv2.circle(canvas, (int(u), int(v)), point_radius, tuple(int(c) for c in bgr), -1)
        return canvas


if __name__ == "__main__":
    # Synthetic sanity check - projects a known point in front of the camera
    K = np.array([[1000, 0, 800], [0, 1000, 450], [0, 0, 1]], dtype=np.float64)
    cam_calib = SensorCalibration(
        translation=np.zeros(3),
        rotation=np.array([1.0, 0.0, 0.0, 0.0]),
        intrinsic=K,
    )
    sensor_calib = SensorCalibration(
        translation=np.zeros(3),
        rotation=np.array([1.0, 0.0, 0.0, 0.0]),
    )
    pose = EgoPose(translation=np.zeros(3), rotation=np.array([1.0, 0, 0, 0]), timestamp_us=0)
    proj = LidarToCameraProjector(image_size_hw=(900, 1600))
    pts = np.array([[0.0, 0.0, 5.0], [1.0, 0.5, 10.0], [0.0, 0.0, -3.0]])
    res = proj.project(pts, sensor_calib, pose, cam_calib, pose)
    print("uv:", res.uv)
    print("depths:", res.depths)
