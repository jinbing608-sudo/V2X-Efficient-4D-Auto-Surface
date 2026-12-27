# V2X-Efficient-4D-Auto-Surface

**Efficient Vehicle-to-Everything (V2X) 4D Gaussian Splatting with Compact Automated Vehicle Shells and Train-Only Asynchronous Shutter Phase Gating**

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-ee4c2c.svg)](https://pytorch.org/)
[![3DGS / 4DGS](https://img.shields.io/badge/Topic-4D%20Gaussian%20Splatting-brightgreen.svg)]()
[![Datasets](https://img.shields.io/badge/Datasets-TUMTraf--V2X%20%7C%20V2X--Seq--SPD%20%7C%20V2X--Real-orange.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[English](README.md) | [简体中文](README_CN.md) | [Technical Report (CN)](docs/TECHNICAL_REPORT_CN.md) | [General Audience Overview (CN)](docs/PROJECT_OVERVIEW_GENERAL_CN.md)

---

## Overview

Reconstructing realistic, editable 4D digital twins of multi-agent driving intersections from cooperative **vehicle-side (Ego)** and **roadside (Infrastructure)** cameras and LiDAR faces three persistent bottlenecks in existing 4D Gaussian Splatting (4DGS) pipelines:

1. **Prohibitive Training Cost**: HexPlane-based 4DGS baselines (e.g., `V2X-Gaussians`) take >10 hours and >37 GiB VRAM per 10-second intersection sequence.
2. **Blurry Moving Vehicles**: Dynamic cars, buses, and trucks smear into ghosted blobs on unseen timestamps, losing readable license plates, logos, and structural edges.
3. **Cross-Dataset Sensor & Compositing Failure**: High-frequency vehicle shells that excel on one dataset often suffer severe sub-frame misalignment or erase wet-road reflections when transferred to new multi-sensor datasets.

This project addresses all three challenges end-to-end across **three public V2X benchmarks** (**TUMTraf-V2X**, **V2X-Seq-SPD**, and **V2X-Real**; **13 scenes**, **43+ physical vehicles**), culminating in a frozen, single-open **zero-touch blind evaluation (Phase 3)** and a **6-arm comparative benchmark** against `T2`, `v2`, `v3-final`, matched-budget `2D-SH3-int8`, and reproduced `Street Gaussians`.

### Headline Engineering & Research Highlights

| Pillar | Key Technical Contribution | Verified Quantitative Impact |
|---|---|---|
| **1. Efficient 4DGS Backbone (`T0 → T1 → T2`)** | Replace HexPlane MLP queries with **5-window per-Gaussian linear motion** + lifecycle/spawn gating (`T0`), multi-vehicle rigid `ActorBank` (`T1`), and `R6` 3-layer road/height/scale priors (`T2`). | **`7.17×` faster** step time (`774.29 → 107.96 ms`), **`8.02×` lower** peak VRAM (`37.15 → 4.63 GiB`); full 55k-step scene training in **~50–60 min** (Phase 3: `46.8–58.8 min`). |
| **2. Automated Compact 3D Shell (`U240-Q-int8`)** | Zero-manual-annotation visible face selection (`front/rear/left/right`) + contour-aligned multi-frame pose snapping + **implicit regular-grid symmetric `int8` compression**. | **`4.90×` compression** (`56.46 → 11.53 MB/vehicle`, **bit-exact** 3D geometry); TUMTraf unseen bus PSNR leaps `T0 17.07 → T2 21.65 → Auto-Surface 26.82 dB` (**`+5.17 dB`**, B-F1 `0.366 → 0.677`). |
| **3. Dataset-Level Asynchronous Shutter Discovery (`56/56`)** | Pure train-only background optical-flow cadence census reveals **100% (`56/56`)** of judgeable `V2X-Real` ego streams follow a hidden **`1/3 : 2/3` bimodal shutter rhythm** with phase flips (roadside stays unimodal `0.50`). | `P2-A+` cuts `R01195` corner misalignment **`10.2×`** (`2.971 → 0.290 px`) and recovers **`+2.60 dB`** on Val-6 without refitting a single shell. |
| **4. Surgical Compositing (`B1`) & Zero-Threshold Gate (`U-Gate-strict`)** | Pure-shell `alpha_shell > 0` compositing (`B1`) + zero-threshold fallback to `T2` on unresolved bimodal phases (`flip / flank_unstable / weak`). | `S01045` wet-road ring MAE **`+9.993 → -0.239`**; Val-6 outside-shell edits **`4.58M → 0 px`**; Phase 3 unseen phase-flip rescue **`4/4 (100%)`** (`+0.915 dB` avg vs `v3-final`). |
| **5. Zero-Touch Phase 3 Blind Test & 6-Arm Benchmark** | Strict 3-split isolation (`Dev-2` / `Val-6` / `Phase 3`), `0444` pre-commit locks before single-open CPU scoring, plus matched `2D-SH3-int8` and `Street Gaussians` controls. | **`v4-strict`** achieves **`19.5833 dB`** vehicle-weighted B-PSNR on Phase 3 (**`+0.1483 dB`** vs `T2`, **`+0.0760 dB`** vs `2D-SH3-int8`, **`+0.9967 dB`** vs `SG`); **`+0.5805 dB`** on written frames with **`4×` lower** misalignment rate (`57.1% → 14.3%`). |

---

## System Architecture

```mermaid
flowchart LR
    subgraph S1["Stage 1: Efficient Physical 4DGS Backbone (T0–T2)"]
        A1["5-Window Local Motion (T0)<br/>7.17× Speedup, 8.02× Less VRAM"] --> A2["Multi-Vehicle Rigid ActorBank (T1)<br/>+ R6 3-Layer Physical Priors (T2)"]
    end

    subgraph S2["Stage 2: Zero-Annotation Compact 3D Shell (U240-Q-int8)"]
        B1["Multi-Frame Visible Face Discovery<br/>+ Contour-Aligned Pose Snapping"] --> B2["Implicit Grid 3D Surface + int8 Quantization<br/>56.46 → 11.53 MB/car (4.90×, Bit-Exact 3D)"]
    end

    subgraph S3["Stage 3: Train-Only Shutter Phase & Safe Compositing (B4-v4-strict)"]
        C1["Train-Only Contiguous Optical Flow (P2-A+)<br/>Detects 1/3:2/3 Bimodal Shutter & Flips"] --> C2["Zero-Threshold Uncertainty Gate (U-Gate-strict)<br/>Fallback to T2 on flip / flank_unstable / weak"]
        C2 --> C3["Pure-Shell Alpha Compositing (B1)<br/>0 Pixel Edits Outside alpha_shell > 0"]
    end

    S1 --> S2 --> S3
```

<p align="center">
  <img src="assets/figures/fig01_efficiency_and_compression.png" width="92%" alt="Efficiency and compression breakthroughs"/>
  <br/>
  <em>Figure 1: Backbone training efficiency (7.17× step speedup, 8.02× VRAM reduction vs. HexPlane 4DGS) and 4.90× bit-exact implicit-grid vehicle shell compression.</em>
</p>

---

## Key Quantitative Results

### 1. Three-Split Strict Isolation Progression (Full Registered Denominator, Vehicle-Weighted)

To prevent development leakage, **Dev-2** (root-cause diagnosis), **Val-6** (method selection), and **Phase 3** (4 completely unseen scenes, pre-locked before a single CPU scoring pass) are never pooled. All metrics include every registered vehicle—including fallback and abstained queries—in the denominator.

| Split (Scenes / Cars / Queries / Valid B) | Method | Written Frames | B-PSNR ↑ (dB) | ΔB-PSNR vs T2 | ΔLPIPS ↓ | Fixed-Set ΔB-PSNR | Written-Set ΔB-PSNR |
|---|---|---:|---:|---:|---:|---:|---:|
| **Dev-2** (`8_0, 0037` · 11 / 424 / 215) | `T2` (Backbone) | 0 | 19.3533 | +0.0000 | +0.00000 | — | — |
| | `v4-strict` (Ours) | 39 | **19.7967** | **+0.4434** | **-0.02085** | +1.773 (N=40) | **+1.818** (N=39) |
| **Val-6** (`11_0..0072` · 23 / 658 / 342) | `T2` (Backbone) | 0 | 20.6379 | +0.0000 | +0.00000 | — | — |
| | `v2` (Unaligned Shell) | 56 | 20.5735 | -0.0643 | -0.01550 | +0.160 (N=56) | +0.160 (N=56) |
| | `v4-strict` (Ours) | 50 | **20.8060** | **+0.1681** | **-0.01427** | +0.934 (N=56) | **+1.046** (N=50) |
| **Phase 3 Blind** (`50_0, 30_1, 0023, 0084` · 8 / 210 / 110) | `T2` (Backbone) | 0 | 19.4350 | +0.0000 | +0.00000 | — | — |
| | `v2` (Unaligned Shell) | 35 | 19.4280 | -0.0070 | -0.01767 | -0.214 (N=35) | -0.198 (N=22) |
| | `v3-final` (Phase + B1) | 35 | 19.5693 | +0.1344 | **-0.02065** | +0.308 (N=35) | **+0.580** (N=22) |
| | **`v4-strict` (Ours)** | **22** | **19.5833** | **+0.1483** | -0.01535 | **+0.365** (N=35) | **+0.580** (N=22) |

### 2. Phase 3 Zero-Touch Blind Test: Six-Arm Comparative Benchmark

Local vehicle metrics are vehicle-weighted over all 8 unseen vehicles (110 valid B-face observations; 108 valid B-F1). Global PSNR is averaged over all 210 unique views. `2D-SH3-int8` shares identical training frames, background adapters, timing, support masks, gating, and byte budget (`11.53 MB/car` raw tensor parity within `742 B/car`) to isolate the 3D shell representation.

| Method | B-PSNR ↑ | B-MAE ↓ | B-F1 ↑ | SSIM ↑ | LPIPS ↓ | Global PSNR ↑ | Fixed-35 Misalignment Proxy ↓ | Written-22 Frame B-PSNR ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `T2` (Our Efficient Backbone) | 19.4350 | 18.4974 | 0.8702 | 0.5687 | 0.2907 | 24.9955 | 0 / 35 | 19.5683 |
| `v2` (Auto-Surface, Nominal Time) | 19.4280 | 18.6513 | 0.8791 | 0.5724 | 0.2730 | 24.9837 | 20 / 35 (57.1%) | 19.3703 |
| `v3-final` (`P0 + P2-A+ + B1`) | 19.5693 | 18.1712 | 0.8797 | **0.5836** | **0.2700** | 24.9976 | 12 / 35 (34.3%) | **20.1487** |
| `Street Gaussians` (50k Reproduced) | 18.5866 | 20.8266 | **0.9093** | 0.5530 | 0.2774 | 23.9353 | 22 / 35 (62.9%) | 19.1227 |
| `2D-SH3-int8` (Matched Budget & Gate) | 19.5073 | 18.3450 | 0.8746 | 0.5770 | 0.2829 | 24.9979 | 4 / 35 (11.4%) | 19.8269 |
| **`v4-strict` (Ours, Frozen)** | **19.5833** | **18.1096** | 0.8776 | 0.5834 | 0.2754 | **24.9991** | **5 / 35 (14.3%)** | **20.1487** |

- **Representation Advantage (3D Shell vs. Matched 2D Atlas)**: On the exact same 22 written frames and identical byte budget (`11.53 MB/car`), `v4-strict` outperforms `2D-SH3-int8` by **`+0.3218 dB`** frame-weighted (`+0.0760 dB` full-cohort vehicle-weighted; `5 wins / 2 ties / 1 loss`).
- **Backbone + Shell vs. Street Gaussians**: `v4-strict` leads reproduced `Street Gaussians` by **`+0.9967 dB`** vehicle-weighted B-PSNR and **`+1.0638 dB`** global PSNR while requiring ~`2.6×` less total training time across Phase 3 (`3.76 h` vs. `9.62 h`; note mixed 4080 SUPER / 4090 instances documented in [results/table4_efficiency_6scenes.csv](results/table4_efficiency_6scenes.csv)).
- **Complete CSV Tables**: All raw benchmark tables, per-vehicle breakdowns, paired sign tests, leave-one-car-out sensitivity ranges, and byte parity logs are published in [`results/`](results/).

---

## Visual Highlights

### 1. Dynamic Vehicle Detail Leap on TUMTraf-V2X (`+5.17 dB` over `T2`)
<p align="center">
  <img src="assets/figures/fig02_tumtraf_bus_leap.jpg" width="90%" alt="TUMTraf bus reconstruction leap"/>
  <br/>
  <em>Figure 2: Unseen-timestamp moving bus reconstruction on TUMTraf-V2X. Automated 3D shell recovers crisp signage (<code>X201</code>, <code>MVV</code>, <code>IVECO</code>) from blurry dynamic backbone output.</em>
</p>

### 2. Asynchronous Shutter Diagnosis (`56/56 = 100%` V2X-Real Ego Streams) & Pure-Shell `B1` Fix
<p align="center">
  <img src="assets/figures/fig03a_shutter_intuition.png" width="48%" alt="Shutter misalignment intuition"/>
  <img src="assets/figures/fig03b_cadence_census.png" width="48%" alt="56-stream cadence census"/>
  <br/>
  <em>Figure 3: (Left) Why nominal 0.50 interpolation penalizes sharp vehicle shells on bimodal 1/3:2/3 ego streams and our train-only 3-step fix. (Right) Train-only optical-flow cadence distribution across V2X-Real.</em>
</p>

<p align="center">
  <img src="assets/figures/fig04_wet_road_B1_fix.png" width="90%" alt="Wet road reflection preservation"/>
  <br/>
  <em>Figure 4: Rainy-road bus <code>S01045</code> (V2X-Seq-SPD). Pure-shell compositing (<code>B1</code>) eliminates the bright yellow reflection-erasure streak beneath the front wheel (exterior ring MAE <code>+9.993 → -0.239</code>).</em>
</p>

### 3. Phase 3 Zero-Touch Blind Test: Six-Arm Visual Comparisons (Unseen Intersections)
<p align="center">
  <img src="assets/figures/fig10_phase3_spd_six_col.png" width="92%" alt="Phase 3 SPD six-arm comparison"/>
  <br/>
  <em>Figure 5: Phase 3 unseen SPD intersections (6-arm comparison: GT, T2, Street Gaussians, v2, 2D-SH3-int8, v4-strict). Top: <code>S00687</code> roadside van (<code>+4.308 dB</code> on f137). Bottom: <code>S00698</code> ego-view bus rear (LPIPS improved <code>-0.0497</code>).</em>
</p>

<p align="center">
  <img src="assets/figures/fig11_phase3_real_six_col.png" width="92%" alt="Phase 3 V2X-Real six-arm comparison"/>
  <br/>
  <em>Figure 6: Phase 3 unseen V2X-Real intersections showing bus-front text recovery (<code>R01109</code>), compact surgical compositing (<code>R00887</code>), honest shadow-lighting failure (<code>R00892</code>), and <code>U-Gate-strict</code> automatic flip fallback (bottom row).</em>
</p>

<p align="center">
  <img src="assets/figures/fig12_efficiency_pareto.png" width="88%" alt="6-scene efficiency pareto"/>
  <br/>
  <em>Figure 7: Six-scene training time, resource usage, and reconstruction quality across Dev-2 and Phase 3 (see <code>results/table4_efficiency_6scenes.csv</code> for per-scene GPU hardware notes).</em>
</p>

---

## Honest Limitations & Scope Boundaries

We deliberately document the verified physical boundaries observed across our blind evaluation rather than cherry-picking results:

1. **Dynamic Shadow Relighting**: Static-albedo vehicle shells remain overly bright when a vehicle enters deep tree shadow (e.g., Phase 3 worst single frame `R00892 f52`: `-2.09 dB`), motivating future dynamic shadow/lighting modulation.
2. **Thin Static Foreground Occluders**: Thin lamp posts or wall corners passing in front of a vehicle cannot be reliably protected purely by post-hoc inference masks when the underlying 4DGS background has large multi-window drift; solving this requires training-time static/dynamic disentanglement.
3. **Conservative Gating & Uneven Gain Distribution**: On Phase 3, `v4-strict` gains are concentrated on SPD (`+0.3881 dB` across 3 cars) while V2X-Real averages `+0.0044 dB` across 5 cars (`R00892`'s tree-shadow loss largely offsets positive gains on `R00887` and `R01109`); `Street Gaussians` achieves higher edge `B-F1` (`0.9093`), and `N = 8` unseen blind vehicles is too small for formal population-level significance claims.

---

## Repository Structure

```text
V2X-Efficient-4D-Auto-Surface/
├── README.md                          # English project overview (this page)
├── README_CN.md                       # Chinese project overview
├── LICENSE                            # MIT License
├── assets/figures/                    # Curated visual comparisons & diagnostic plots
├── docs/
│   ├── TECHNICAL_REPORT_CN.md         # Complete technical report & 6-arm benchmark analysis
│   └── PROJECT_OVERVIEW_GENERAL_CN.md # Illustrated overview for general/cross-disciplinary readers
├── results/                           # Verified CSV tables (Dev-2 / Val-6 / Phase 3 / Efficiency / Parity)
└── src/
    ├── README.md                      # Detailed module index and pipeline mapping
    ├── backbone_t0_t2/                # 5-window local motion (T0), ActorBank (T1), R6 physics (T2)
    ├── auto_surface/                  # Zero-annotation visible face discovery & U240-Q-int8 compression
    ├── shutter_gate_v4/               # Train-only optical-flow shutter phase, B1 compositing & U-Gate-strict
    └── evaluation/                    # Unified metrics (B-PSNR/F1/SSIM/LPIPS/Ring), tables & SG adapter
```

> **Dataset & Weights Notice**: Per dataset licenses and repository hygiene, raw multi-sensor datasets (**TUMTraf-V2X**, **V2X-Seq-SPD**, **V2X-Real**) and trained multi-gigabyte Gaussian checkpoints are not bundled in this repository. Please obtain datasets directly from their official release pages.

---

## Acknowledgements

This work builds upon open-source 3D/4D Gaussian Splatting ecosystems including [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting), [V2X-Gaussians](https://github.com/abhishekjagtap1/V2X-Guassians), and [Street Gaussians](https://github.com/zju3dv/street_gaussians), evaluated on the public **TUMTraf-V2X**, **V2X-Seq-SPD**, and **V2X-Real** cooperative driving benchmarks.
