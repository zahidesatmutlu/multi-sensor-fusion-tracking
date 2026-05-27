from __future__ import annotations

import logging
import numpy as np
from typing import List

from config import KALMAN_DEFAULT_DT_S, KALMAN_PARAMS


logger = logging.getLogger(__name__)


class ConstantVelocityKF:
    """A single object's CV Kalman filter."""

    def __init__(self, initial_xy: np.ndarray) -> None:
        """Initialise the filter at a known position with zero velocity.

        Args:
            initial_xy: (2,) initial position in metres.
        """
        self._x = np.array([initial_xy[0], initial_xy[1], 0.0, 0.0], dtype=np.float64)
        self._P = np.diag(
            [
                KALMAN_PARAMS.initial_pos_variance,
                KALMAN_PARAMS.initial_pos_variance,
                KALMAN_PARAMS.initial_vel_variance,
                KALMAN_PARAMS.initial_vel_variance,
            ]
        )
        self._H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float64)
        self._I = np.eye(4, dtype=np.float64)
        self._trace_history: List[float] = [float(np.trace(self._P))]

    def predict(self, dt: float = KALMAN_DEFAULT_DT_S) -> np.ndarray:
        """Advance the state by `dt` seconds; returns the predicted state."""
        F = self._F(dt)
        Q = self._Q(dt)
        self._x = F @ self._x
        self._P = F @ self._P @ F.T + Q
        self._trace_history.append(float(np.trace(self._P)))
        return self._x.copy()

    def update(self, measurement_xy: np.ndarray, source: str = "lidar") -> np.ndarray:
        """
        Correct the state given a position measurement.

        Args:
            measurement_xy: (2,) measured position in metres.
            source: 'lidar' or 'camera' — selects the measurement noise.

        Returns:
            Posterior state vector.
        """
        if source not in ("lidar", "camera"):
            raise ValueError(f"Unknown measurement source: {source}")
        R_scalar = (
            KALMAN_PARAMS.meas_noise_lidar_pos
            if source == "lidar"
            else KALMAN_PARAMS.meas_noise_camera_pos
        )
        R = np.eye(2, dtype=np.float64) * R_scalar

        z = np.asarray(measurement_xy, dtype=np.float64).reshape(2)
        y = z - self._H @ self._x
        S = self._H @ self._P @ self._H.T + R
        K = self._P @ self._H.T @ np.linalg.inv(S)
        self._x = self._x + K @ y
        self._P = (self._I - K @ self._H) @ self._P
        self._trace_history.append(float(np.trace(self._P)))
        return self._x.copy()

    @property
    def state(self) -> np.ndarray:
        return self._x.copy()

    @property
    def position(self) -> np.ndarray:
        return self._x[:2].copy()

    @property
    def velocity(self) -> np.ndarray:
        return self._x[2:].copy()

    @property
    def covariance(self) -> np.ndarray:
        return self._P.copy()

    def covariance_trace(self) -> float:
        """Trace of the covariance matrix — a scalar uncertainty proxy."""
        return float(np.trace(self._P))

    def trace_history(self) -> List[float]:
        return list(self._trace_history)

    @staticmethod
    def _F(dt: float) -> np.ndarray:
        return np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    @staticmethod
    def _Q(dt: float) -> np.ndarray:
        """Block-diagonal process noise — independent pos / vel terms."""
        q_pos = KALMAN_PARAMS.process_noise_pos * dt
        q_vel = KALMAN_PARAMS.process_noise_vel * dt
        return np.diag([q_pos, q_pos, q_vel, q_vel])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    kf = ConstantVelocityKF(initial_xy=np.array([0.0, 0.0]))
    print("init trace:", kf.covariance_trace())
    kf.predict(0.5)
    print("after predict:", kf.state, "trace:", kf.covariance_trace())
    kf.update(np.array([0.4, 0.1]), source="lidar")
    print("after lidar update:", kf.state, "trace:", kf.covariance_trace())
