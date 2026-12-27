# Core Source Modules Overview

This directory contains the curated core algorithm and evaluation modules from the **V2X-Efficient-4D-Auto-Surface (`B4-v4-strict`)** mainline, organized into four logical stages:

## 1. `backbone_t0_t2/` — Efficient Physical 4DGS Backbone (`T0 → T1 → T2`)
- `local_gaussian_model.py`: **T0 5-window per-Gaussian linear motion model** with temporal lifecycle and densification spawn gating (`7.17×` step speedup and `8.02×` peak VRAM reduction over HexPlane 4DGS).
- `rigid_experiment.py` & `actors.py`: **T1 multi-vehicle rigid `ActorBank`** binding vehicle Gaussians to tracked rigid-body trajectories in canonical reference coordinates.
- `physics.py`: **T2 `R6` three-layer physical constraints** (local LiDAR road plane estimation, road thickness regularization, above-road height bounds, and scale caps).
- `run_t2.py`: Staged training entry point for the `T2` physical 4DGS backbone on train-only inputs.

## 2. `auto_surface/` — Zero-Annotation Automated 3D Vehicle Shell (`U240-Q-int8`)
- `surface.py`, `segment.py`, `anchor.py`, `boundary.py`, `motion.py`, `snap.py`, `vote.py`: **Zero-annotation multi-frame visible vertical-face discovery** (`front / rear / left / right`), depth/occupancy screening, and contour-aligned pose snapping.
- `grid.py`, `render_grid.py`, `train_shell.py`, `train_bg.py`: Implicit regular-grid 3D surface parameterization (`U240`) and lightweight background adapter + vehicle shell fitting (`560 + 420` steps).
- `compact.py`: **Bit-exact implicit-grid `int8` compression** reducing per-vehicle storage from `56.46 MB` to `11.53 MB` (`4.90×` reduction with bit-exact 3D positions).

## 3. `shutter_gate_v4/` — Train-Only Asynchronous Shutter Calibration & Safe Compositing (`B4-v4-strict`)
- `flow0.py`: Pure CPU, **train-only contiguous-block background optical-flow estimator** (zero query-frame lookahead) used to measure per-stream shutter cadence (`1/3 : 2/3` bimodal vs. `0.50` unimodal).
- `phase.py`: **`P2-A+` & `U-Gate-strict` decision logic** — bimodal stream detector (`is_bimodal`), bilateral consensus check, boundary-limited unilateral confirmation (`flank_unstable` rejection), and zero-threshold uncertainty fallback to `T2`.
- `engine3.py`, `faces.py`, `rectify.py`, `camera4.py`, `clocks3.py`: **`P0` dynamic resolution rectification** and **`B1` pure-shell alpha compositing** (`alpha_shell > 0` surgical blending with strictly zero edits outside the shell footprint).

## 4. `evaluation/` — Unified Multi-Arm Benchmark & Statistical Analysis
- `crop_metrics.py`: Unified evaluation of vehicle-face `B-PSNR`, `B-MAE`, `B-F1` (eroded Canny edge matching), cropped `SSIM`, CPU AlexNet `LPIPS`, and exterior ring MAE (`12–36 px`).
- `tables.py`: Three-split full-denominator aggregation (vehicle-weighted and frame-weighted), paired two-sided sign tests, and leave-one-car-out sensitivity ranges.
- `adapt_sg.py`: Reproducible interface adapter for the external `Street Gaussians` 50k-step baseline.

> **Note**: These modules are extracted as a clean, readable reference codebase from our frozen experimental workspace. Dataset paths and environment variables (such as `V2X_MULTICAR_ROOT` and `TORCH_HOME`) should be configured for your local machine before running full-dataset pipelines.
