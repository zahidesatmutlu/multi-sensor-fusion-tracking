from __future__ import annotations

import time
import json
import logging
import numpy as np
from pathlib import Path
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional

from config import (
    METRICS_PLOT_HEIGHT,
    METRICS_PLOT_WIDTH,
    METRICS_REPORT_PATH,
    METRIC_STAGES,
    VISUALIZED_FRAMES_DIR,
)

logger = logging.getLogger(__name__)


def _get_rss_mb() -> float:
    try:
        import psutil

        return psutil.Process().memory_info().rss / (1024**2)
    except ImportError:
        return float("nan")

def _gpu_peak_mb() -> Optional[float]:
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.max_memory_allocated() / (1024**2)
    except ImportError:
        pass
    return None

def _summary_stats(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "mean": float(arr.mean()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "max": float(arr.max()),
    }

@dataclass
class PerformanceMonitor:
    """Accumulator for per-stage latencies and per-frame totals."""

    stages: Dict[str, List[float]] = field(default_factory=dict)
    per_frame_total_ms: List[float] = field(default_factory=list)
    per_frame_rss_mb: List[float] = field(default_factory=list)
    _t_frame_start: float = 0.0

    def __post_init__(self) -> None:
        for stage in METRIC_STAGES:
            self.stages.setdefault(stage, [])

    def frame_begin(self) -> None:
        self._t_frame_start = time.perf_counter()

    def frame_end(self) -> None:
        elapsed_ms = (time.perf_counter() - self._t_frame_start) * 1000.0
        self.per_frame_total_ms.append(elapsed_ms)
        self.per_frame_rss_mb.append(_get_rss_mb())

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        if name not in self.stages:
            self.stages[name] = []
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.stages[name].append((time.perf_counter() - t0) * 1000.0)

    # Output
    def dump(self, report_path: Path = METRICS_REPORT_PATH) -> Dict:
        """Write metrics_report.json and Plotly figures."""
        report: Dict = {
            "frames_processed": len(self.per_frame_total_ms),
            "total_pipeline_fps": self._fps(),
            "stages_ms": {k: _summary_stats(v) for k, v in self.stages.items()},
            "per_frame_total_ms": _summary_stats(self.per_frame_total_ms),
            "peak_rss_mb": float(max(self.per_frame_rss_mb)) if self.per_frame_rss_mb else 0.0,
            "gpu_peak_mb": _gpu_peak_mb(),
        }
        report_path = Path(report_path)
        report_path.write_text(json.dumps(report, indent=2))
        logger.info("Metrics report written to %s", report_path)
        self._write_plots()
        return report

    def _fps(self) -> float:
        if not self.per_frame_total_ms:
            return 0.0
        mean_ms = float(np.mean(self.per_frame_total_ms))
        return 1000.0 / mean_ms if mean_ms > 0 else 0.0

    def _write_plots(self) -> None:
        try:
            import plotly.graph_objects as go
        except ImportError:
            logger.warning("plotly not available - skipping metric plots")
            return

        out_dir = Path(VISUALIZED_FRAMES_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1) per-stage latency bar chart
        stage_names = [s for s in METRIC_STAGES if s in self.stages]
        stage_means = [float(np.mean(self.stages[s])) if self.stages[s] else 0.0 for s in stage_names]
        fig_lat = go.Figure(data=[go.Bar(x=stage_names, y=stage_means, marker_color="#3b82f6")])
        fig_lat.update_layout(
            title="Mean stage latency (ms/frame)",
            yaxis_title="ms",
            template="plotly_white",
            width=METRICS_PLOT_WIDTH,
            height=METRICS_PLOT_HEIGHT,
        )
        self._save_fig(fig_lat, out_dir / "metrics_latency")

        # 2) FPS-over-frames line plot
        if self.per_frame_total_ms:
            fps_series = [1000.0 / v if v > 0 else 0.0 for v in self.per_frame_total_ms]
            fig_fps = go.Figure(
                data=[
                    go.Scatter(
                        x=list(range(len(fps_series))),
                        y=fps_series,
                        mode="lines+markers",
                        line=dict(color="#10b981"),
                    )
                ]
            )
            fig_fps.update_layout(
                title="Pipeline FPS per frame",
                xaxis_title="frame index",
                yaxis_title="FPS",
                template="plotly_white",
                width=METRICS_PLOT_WIDTH,
                height=METRICS_PLOT_HEIGHT,
            )
            self._save_fig(fig_fps, out_dir / "metrics_fps")

        # 3) RAM line plot
        if self.per_frame_rss_mb:
            fig_mem = go.Figure(
                data=[
                    go.Scatter(
                        x=list(range(len(self.per_frame_rss_mb))),
                        y=self.per_frame_rss_mb,
                        mode="lines+markers",
                        line=dict(color="#ef4444"),
                    )
                ]
            )
            fig_mem.update_layout(
                title="Resident RAM (MB) per frame",
                xaxis_title="frame index",
                yaxis_title="RSS (MB)",
                template="plotly_white",
                width=METRICS_PLOT_WIDTH,
                height=METRICS_PLOT_HEIGHT,
            )
            self._save_fig(fig_mem, out_dir / "metrics_memory")

    @staticmethod
    def _save_fig(fig: "object", path_no_ext: Path) -> None:
        html_path = path_no_ext.with_suffix(".html")
        png_path = path_no_ext.with_suffix(".png")
        fig.write_html(str(html_path))  # type: ignore[attr-defined]
        try:
            fig.write_image(str(png_path))  # type: ignore[attr-defined]
        except Exception as exc:
            logger.warning("Plotly PNG export failed for %s: %s", path_no_ext.name, exc)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    mon = PerformanceMonitor()
    for _ in range(3):
        mon.frame_begin()
        with mon.stage("detection"):
            time.sleep(0.01)
        with mon.stage("fusion"):
            time.sleep(0.005)
        mon.frame_end()
    print(mon.dump(Path("/tmp/metrics_report_smoke.json")))
