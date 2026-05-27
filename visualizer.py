from __future__ import annotations

import logging
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from modules.fusion import FusedObject
from modules.tracker import TrackerEvent
from modules.risk_scorer import RiskAssessment, RiskLevel
from modules.projector import ProjectedPoints, LidarToCameraProjector
from config import (
    BBOX_THICKNESS_PX,
    FAILURE_CASES_DIR,
    FONT_SCALE,
    FONT_THICKNESS_PX,
    METRICS_PLOT_HEIGHT,
    METRICS_PLOT_WIDTH,
    RISK_COLORS,
    VISUALIZED_FRAMES_DIR,
)

logger = logging.getLogger(__name__)

def _risk_color(level: RiskLevel) -> Tuple[int, int, int]:
    if level == RiskLevel.HIGH:
        return RISK_COLORS.high
    if level == RiskLevel.MEDIUM:
        return RISK_COLORS.medium
    return RISK_COLORS.low


class FrameVisualizer:
    """Render one annotated frame and save it as PNG."""

    def __init__(self, output_dir: Path = VISUALIZED_FRAMES_DIR) -> None:
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)

    def draw(
        self,
        image_bgr: np.ndarray,
        fused_objects: Sequence[FusedObject],
        risks: Sequence[RiskAssessment],
        projected_lidar: Optional[ProjectedPoints],
        frame_index: int,
        save: bool = True,
    ) -> np.ndarray:
        """Draw all overlays on the frame; optionally save it."""
        import cv2

        canvas = image_bgr.copy()

        if projected_lidar is not None and projected_lidar.uv.shape[0] > 0:
            canvas = LidarToCameraProjector.overlay_on_image(canvas, projected_lidar)

        for fused, risk in zip(fused_objects, risks):
            det = fused.detection
            x1, y1, x2, y2 = (int(v) for v in det.bbox_xyxy)
            color = _risk_color(risk.level)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, BBOX_THICKNESS_PX)

            label_lines = [
                f"id={det.track_id if det.track_id is not None else '-'}"
                f" {det.class_name} {det.confidence:.2f}",
                f"d={'%.1fm' % fused.distance_m if fused.distance_m else 'n/a'}"
                f" risk={risk.score:.2f} [{risk.level.value}]",
                "CAMERA-ONLY" if fused.camera_only else "FUSED",
            ]
            self._draw_label(canvas, label_lines, (x1, max(y1 - 6, 16)), color)

        out_path = self._output_dir / f"frame_{frame_index:04d}.png"
        if save:
            cv2.imwrite(str(out_path), canvas)
            logger.debug("Wrote %s", out_path)
        return canvas

    @staticmethod
    def _draw_label(
        canvas: np.ndarray,
        lines: List[str],
        origin: Tuple[int, int],
        color: Tuple[int, int, int],
    ) -> None:
        import cv2

        x, y = origin
        for line in lines:
            (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, FONT_THICKNESS_PX)
            cv2.rectangle(canvas, (x, y - th - 4), (x + tw + 4, y + 2), color, -1)
            cv2.putText(
                canvas,
                line,
                (x + 2, y - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                FONT_SCALE,
                (0, 0, 0),
                FONT_THICKNESS_PX,
                cv2.LINE_AA,
            )
            y += th + 6

@dataclass
class FailureCase:
    """In-memory failure case record."""

    case_id: int
    frame_index: int
    event_type: str
    track_id: int
    details: dict
    snapshot_path: Path
    plot_html_path: Optional[Path] = None
    plot_png_path: Optional[Path] = None
    history: List[Tuple[int, float, Tuple[float, float, float, float]]] = field(
        default_factory=list
    )


class FailureCaseRecorder:
    """Snapshot frames + plotly analytics for tracker failure events."""

    def __init__(self, output_dir: Path = FAILURE_CASES_DIR) -> None:
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._cases: List[FailureCase] = []
        # Per-track history (frame_index, confidence, bbox) for plotting
        self._track_history: Dict[int, List[Tuple[int, float, Tuple[float, float, float, float]]]] = {}

    def observe(
        self,
        frame_index: int,
        fused_objects: Sequence[FusedObject],
    ) -> None:
        """Append per-track history each frame for later plotting."""
        for fused in fused_objects:
            tid = fused.track_id
            if tid is None:
                continue
            self._track_history.setdefault(tid, []).append(
                (frame_index, fused.detection.confidence, fused.detection.bbox_xyxy)
            )

    def maybe_capture(
        self,
        frame_index: int,
        image_bgr: np.ndarray,
        events: Sequence[TrackerEvent],
    ) -> List[FailureCase]:
        """Snapshot the frame for any tracker event from this frame_index."""
        import cv2

        captured: List[FailureCase] = []
        for ev in events:
            if ev.frame_index != frame_index:
                continue
            if ev.event not in ("lost", "id_switch"):
                continue
            case_id = len(self._cases) + 1
            snapshot_path = self._output_dir / f"case{case_id:02d}_frame{frame_index:04d}.png"
            cv2.imwrite(str(snapshot_path), image_bgr)
            history = self._track_history.get(ev.track_id, [])[-30:]
            case = FailureCase(
                case_id=case_id,
                frame_index=frame_index,
                event_type=ev.event,
                track_id=ev.track_id,
                details=ev.details,
                snapshot_path=snapshot_path,
                history=history,
            )
            self._make_plot(case)
            self._cases.append(case)
            captured.append(case)
            logger.info("Captured failure case #%d (%s, tid=%d)", case_id, ev.event, ev.track_id)
        return captured

    def cases(self) -> List[FailureCase]:
        return list(self._cases)

    def _make_plot(self, case: FailureCase) -> None:
        """Plotly figure: confidence-over-frames + bbox area trend."""
        try:
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots
        except ImportError:
            logger.warning("plotly not installed — skipping failure-case plot")
            return

        if not case.history:
            return
        frames = [h[0] for h in case.history]
        confs = [h[1] for h in case.history]
        areas = [
            max(h[2][2] - h[2][0], 0) * max(h[2][3] - h[2][1], 0) for h in case.history
        ]
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            subplot_titles=("Detection confidence", "BBox area (px²)"),
        )
        fig.add_trace(go.Scatter(x=frames, y=confs, mode="lines+markers", name="confidence"), row=1, col=1)
        fig.add_trace(go.Scatter(x=frames, y=areas, mode="lines+markers", name="bbox area"), row=2, col=1)
        fig.update_layout(
            title=f"Failure case #{case.case_id} — {case.event_type} on track {case.track_id}",
            width=METRICS_PLOT_WIDTH,
            height=METRICS_PLOT_HEIGHT,
            template="plotly_white",
            showlegend=False,
        )
        html_path = self._output_dir / f"case{case.case_id:02d}.html"
        png_path = self._output_dir / f"case{case.case_id:02d}.png"
        fig.write_html(str(html_path))
        try:
            fig.write_image(str(png_path))
            case.plot_png_path = png_path
        except Exception as exc:
            logger.warning("Plotly PNG export failed (kaleido?): %s", exc)
        case.plot_html_path = html_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("Visualizer module imports OK.")
