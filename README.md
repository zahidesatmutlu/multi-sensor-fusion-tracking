# Multi-Sensor Fusion-Based Object Detection and Tracking System

Camera + LiDAR + radar object detection, tracking and fusion pipeline
built on the [nuScenes mini](https://www.nuscenes.org/nuscenes#download)
dataset.

![demo](assets/demo.gif)

The pipeline performs:

1. Multi-sensor sample ingestion with timestamp synchronisation.
2. 3-D -> 2-D projection of LiDAR / radar points into the camera frame.
3. Camera-frame object detection with **YOLOv8s**.
4. Online multi-object tracking with **ByteTrack**.
5. Detection <-> track association via the **Hungarian algorithm** with an
   IoU-based cost.
6. Constant-velocity **Kalman filter** smoothing per track.
7. **Risk scoring** with a tunable linear combination of distance, closing
   speed, camera confidence and LiDAR-match bonus.
8. Per-stage **performance metrics** (latency, FPS, RAM, GPU) with Plotly
   visualisations.

---

## 1. Setup

```bash
git clone https://github.com/zahidesatmutlu/multi-sensor-fusion-tracking.git
cd multi-sensor-fusion-tracking

uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

### Download nuScenes mini

Go to [nuscenes.org](https://www.nuscenes.org/nuscenes#download) and download the **v1.0-mini** archive (~4 GB). Then create the target directory and extract the archive:

```bash
mkdir -p data/nuscenes
tar -xzf ~/Downloads/v1.0-mini.tgz -C data/nuscenes/
```

The resulting directory tree should look like this:

```
data/nuscenes/
├── v1.0-mini/
├── samples/
├── sweeps/
└── maps/
```

---

## 2. Run the pipeline

```bash
python main.py --data_path ./data/nuscenes --max_frames 20
```

Optional arguments:

| Flag              | Default                 | Description                                  |
| ----------------- | ----------------------- | -------------------------------------------- |
| `--data_path`     | `./data/nuscenes`       | nuScenes dataset root directory.             |
| `--version`       | `v1.0-mini`             | Dataset version string.                      |
| `--max_frames`    | `20`                    | Maximum key-frames to process.               |
| `--scene_index`   | `None`                  | Restrict to a single scene index.            |
| `--log_level`     | `INFO`                  | Logging verbosity (`DEBUG`, `INFO`, …).      |

Outputs:

```
visualized_frames/
    frame_0000.png … frame_0019.png        # annotated camera frames
    metrics_latency.{html,png}             # mean stage latency
    metrics_fps.{html,png}                 # per-frame FPS
    metrics_memory.{html,png}              # RSS memory over time

failure_cases/
    case01_frame0007.png …                 # snapshots of tracker failures
    case01.{html,png}                      # per-case Plotly analytics

metrics_report.json                        # JSON summary of all timings
tracker_log.json                           # tracker event log
```

---

## 3. Configuration

All tunable parameters live in [`config.py`](config.py). Highlights:

| Group        | Parameter                          | Default                |
| ------------ | ---------------------------------- | ---------------------- |
| Dataset      | `CAMERA_CHANNEL`                   | `CAM_FRONT`            |
| Dataset      | `LIDAR_CHANNEL`                    | `LIDAR_TOP`            |
| Detection    | `YOLO_MODEL_NAME`                  | `yolov8n.pt`           |
| Detection    | `YOLO_CONFIDENCE_THRESHOLD`        | `0.30`                 |
| Tracking     | `TRACKER_CONFIG_NAME`              | `bytetrack.yaml`       |
| Projection   | `MIN/MAX_PROJECTION_DEPTH_M`       | `1.0` / `80.0`         |
| Fusion       | `ASSOCIATION_MAX_COST`             | `0.7` (1 − IoU)        |
| Fusion       | `MIN_LIDAR_POINTS_IN_BBOX`         | `3`                    |
| Risk weights | `w1, w2, w3, w4`                   | `0.40, 0.30, 0.20, 0.10` |
| Risk levels  | `RISK_HIGH/MEDIUM_THRESHOLD`       | `0.70` / `0.40`        |
| Kalman       | `process_noise_pos/vel`            | `1.0` / `4.0`          |
| Kalman       | `meas_noise_lidar/camera`          | `0.25` / `4.0`         |

---

## 4. Pipeline summary

The pipeline ingests one nuScenes *sample* at a time. Each sample provides
matching `sample_data` records for camera, LiDAR and radar. Because the
sensors run at different rates (CAM ≈ 12 Hz, LiDAR ≈ 20 Hz, RADAR ≈ 13 Hz),
the loader logs the inter-sensor timestamp deltas so that synchronisation
artifacts can be inspected after the fact.

LiDAR points are transported from sensor coordinates to image pixel
coordinates through the standard chained transform
`sensor -> ego_t_sensor -> global -> ego_t_cam -> cam -> image` using the
calibrated extrinsics and the camera intrinsic matrix `K`. Each YOLOv8
detection then accumulates a 3-D distance by taking the median of the
top-K closest LiDAR depths whose 2-D projections fall inside its bbox;
detections without enough in-bbox points are marked **camera-only**.

A constant-velocity Kalman filter smooths each track's distance and supplies
a velocity component that — together with the LiDAR depth — feeds the risk
formula. Risks are rendered onto every frame as a green / yellow / red
overlay and surfaced in the visualised outputs.

---

## 5. Sample outputs

After a successful run you should see:

* ≥ 10 annotated frames in `visualized_frames/`.
* 0 – 3 failure-case bundles in `failure_cases/` (one per detected
  `id_switch` / `lost-track` event).
* A populated `metrics_report.json`.
* Plotly figures (`metrics_latency.html`, `metrics_fps.html`,
  `metrics_memory.html`) — open them in a browser for interactive views.

---

## 6. Repository layout

```
multi-sensor-fusion-tracking/
├── .gitignore
├── .python-version
├── README.md
├── requirements.txt
├── main.py
├── config.py
├── visualizer.py
├── metrics.py
└── modules/
    ├── __init__.py
    ├── data_loader.py
    ├── projector.py
    ├── detector.py
    ├── kalman_filter.py
    ├── tracker.py
    ├── fusion.py
    └── risk_scorer.py
```

Each module has an `if __name__ == "__main__":` block for standalone
smoke-testing.

---

## 7. References

Open-source libraries:

* [nuscenes-devkit](https://github.com/nutonomy/nuscenes-devkit) — dataset
  parsing, calibration utilities.
* [Ultralytics](https://docs.ultralytics.com/) — YOLOv8 detector and
  built-in ByteTrack tracker.
* [SciPy](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html) —
  Hungarian algorithm implementation.
* [pyquaternion](https://kieranwynn.github.io/pyquaternion/) — quaternion
  algebra for extrinsic chaining.
* [Plotly](https://plotly.com/python/) — interactive metric and failure-case
  visualisation (PNG export via [`kaleido`](https://github.com/plotly/Kaleido)).

Academic references:

* H. Caesar, V. Bankiti, A. H. Lang, S. Vora, V. E. Liong, Q. Xu,
  A. Krishnan, Y. Pan, G. Baldan, O. Beijbom. *”nuScenes: A multimodal
  dataset for autonomous driving,”* CVPR 2020.
* Y. Zhang, P. Sun, Y. Jiang, D. Yu, F. Peng, Z. Wang, W. Zeng, X. Ye,
  C. Wang, W. Liu, X. Wang. *”ByteTrack: Multi-Object Tracking by
  Associating Every Detection Box,”* ECCV 2022.
* A. Bewley, Z. Ge, L. Ott, F. Ramos, B. Upcroft. *”Simple Online and
  Realtime Tracking (SORT),”* ICIP 2016.
* K. Bernardin, R. Stiefelhagen. *”Evaluating Multiple Object Tracking
  Performance: The CLEAR MOT Metrics,”* EURASIP JIVP 2008.
* S. Vora, A. H. Lang, B. Helou, O. Beijbom. *”PointPainting: Sequential
  Fusion for 3D Object Detection,”* CVPR 2020.
* G. Jocher, A. Chaurasia, J. Qiu. *Ultralytics YOLOv8*, 2023.
