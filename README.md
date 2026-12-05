# RGB-Based 3D Reconstruction and Mesh Generation for Indoor Environments

### Confidence-Guided Hybrid RGB 3D Reconstruction Using COLMAP, VGGT, POCO, and Screened Poisson

[![CI](https://github.com/RituSrivastava123/Hybrid-3D-Reconstruction-COLMAP-VGGT/actions/workflows/ci.yml/badge.svg)](https://github.com/RituSrivastava123/Hybrid-3D-Reconstruction-COLMAP-VGGT/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.12-blue)
![HPC](https://img.shields.io/badge/HPC-CPU%20Inference-orange)
![Research](https://img.shields.io/badge/Research-3D%20Vision-purple)

---

## 1. Project Overview & Motivation

Reconstructing textured 3D surface meshes solely from multi-view RGB images requires balancing **geometric accuracy** against **surface completeness**. Classical Structure-from-Motion (SfM) pipelines such as **COLMAP** produce geometrically calibrated camera poses and reliable triangulated points on well-textured regions, yet leave sparse gaps across low-texture surfaces and under constrained view counts. Conversely, modern 3D vision foundation models such as **VGGT (Visual Geometry Grounded Transformer)** infer dense per-pixel 3D geometry in a single feed-forward pass, but their predictions live in an uncalibrated internal coordinate frame and may contain low-confidence noise, geometric drift, and alignment inconsistencies.

This undergraduate major project develops and evaluates a **confidence-guided hybrid 3D reconstruction framework** that unifies classical SfM (COLMAP) and neural dense prediction (VGGT) via camera-correspondence $\mathrm{Sim}(3)$ alignment, empirical confidence filtering, spatial gap-filling RGB fusion, Screened Poisson and POCO surface reconstruction experiments, point-supported surface refinement, and connected-component cleaning.

> **Benchmark Scope Clarification:** Although the broader research program targets indoor RGB 3D reconstruction, all empirical experiments in this repository are evaluated on the **Gerrard Hall architectural dataset** under CPU-only HPC inference. Accordingly, the completed results serve as a controlled **architectural reconstruction benchmark** rather than evidence of general indoor reconstruction performance.

---

## 2. Research Problem Statement & Objectives

### Problem Statement
Can confidence-guided spatial fusion of sparse COLMAP geometry and aligned dense VGGT neural predictions improve surface coverage and structural continuity while preserving RGB vertex colors and controllable CPU compute cost?

### Research Objectives
- Investigate classical SfM (COLMAP) and feed-forward neural 3D reconstruction (VGGT) under shared deterministic view manifests.
- Align VGGT camera frames and dense point maps into the COLMAP reference coordinate frame using closed-form Umeyama $\mathrm{Sim}(3)$ with RANSAC outlier rejection—strictly without using external ground-truth poses for alignment.
- Design confidence-aware adaptive point-cloud fusion (`Fusion V0` and `Fusion V1`) that respects raw unnormalized VGGT confidence distributions.
- Preserve calibrated and predicted RGB appearance from point clouds through surface meshing.
- Compare Screened Poisson and neural implicit POCO surface reconstruction across density and confidence ablations.
- Suppress floating Poisson artifacts using statistical outlier removal, point-supported surface refinement, and connected-component cleaning.
- Quantify computational scalability (runtime and memory) under CPU-only HPC execution across 5 to 100 images.
- Identify a justified quality-efficiency operating candidate (**CPU50 Hybrid D08**).

---

## 3. Proposed Hybrid Methodology & System Architecture

```mermaid
flowchart TD
    A[Input RGB Images & Deterministic Manifest] --> B[COLMAP Sparse Reconstruction]
    A --> C[VGGT Dense Neural Prediction]
    B --> D[Mutual Camera Sim3 Alignment - RANSAC Umeyama]
    C --> D
    D --> E[Alignment Validation Gate]
    E --> F[Empirical Confidence Filtering & Adaptive RGB Fusion V1]
    F --> G[Poisson & POCO Surface Experiments]
    F --> H[Statistical Outlier Removal]
    H --> I[Screened Poisson Surface Reconstruction]
    I --> J[Point-Supported Surface Refinement]
    J --> K[Connected-Component Cleaning]
    K --> L[Final RGB Mesh - CPU50 Hybrid D08]
    G --> M[Reference-Consistency Geometric Evaluation]
    L --> M
```

### Pipeline Stages
1. **Deterministic Acquisition (`src/data/`):** Lexicographically canonicalizes input RGB views and generates reproducible subset manifests (`100%`, `50%`, `25%` across seeds `42`, `123`, `2024`, plus 5–100 image scalability manifests).
2. **COLMAP Sparse SfM (`src/colmap/`):** Parses `cameras.bin`, `images.bin`, and `points3D.bin` and automates manifest-controlled sparse reconstruction.
3. **VGGT Dense Prediction & Export Adaptation (`src/vggt/`):** Validates OpenCV world-to-camera extrinsics, enforces manifest view order, preserves raw unnormalized confidence scores, and handles both `(S, 4, 4)` and HPC `(S, 3, 4)` / `depth_map` exports.
4. **Camera-Correspondence $\mathrm{Sim}(3)$ Alignment (`src/alignment/`):** Estimates 7-DoF $(s, R, t)$ via RANSAC + Umeyama on mutual optical centers and evaluates post-alignment Euclidean center residuals and $\mathrm{SO}(3)$ geodesic rotation errors.
5. **Confidence-Guided Adaptive RGB Fusion (`src/fusion/`):** Evaluates raw confidence quantiles (`p25`, `p50`, `p75`, `p90`), partitions VGGT points into spatial gaps ($d \ge d_{\text{gap}}$) versus overlap/support ($d < d_{\text{gap}}$) via a KD-tree, applies stricter support gating, and performs COLMAP-prioritized voxel deduplication while preserving RGB colors.
6. **Meshing & Surface Refinement (`src/meshing/`):** Runs statistical outlier removal (`nb_neighbors=20`, `std_ratio=1.5`), Screened Poisson meshing (`depth=8`, quantile `0.01` density trim), point-supported vertex pruning ($d \le 0.08$), and connected-component cleaning (`min_triangles=50`).
7. **Reference-Consistency Evaluation (`src/evaluation/`):** Uniformly samples meshes (`100,000` points, seed `42`) and computes directional and symmetric Chamfer L1, RMSE, Precision/Recall/F-score, surface support, input coverage, and held-out recall against COLMAP reference geometry.

---

## 4. Actual Reconstruction Gallery

**Selected Demonstration Model: Gerrard Hall | CPU50 Hybrid D08**  
*(Actual reconstructed RGB mesh: **67,101 vertices** and **132,201 triangles**; 6 connected components; largest component 99.56%)*

<p align="center">
  <img src="assets/reconstruction/front_view.png" width="85%" alt="CPU50 Hybrid D08 Front View">
</p>

<p align="center">
  <img src="assets/reconstruction/angled_view.png" width="48%" alt="CPU50 Hybrid D08 Angled View">
  <img src="assets/reconstruction/side_view.png" width="48%" alt="CPU50 Hybrid D08 Side View">
</p>

---

## 5. Mathematical Foundations

### Camera Extrinsic & Optical Center Convention
Both COLMAP and official VGGT use the OpenCV camera-from-world (world-to-camera, `w2c`) convention:
$$X_{\text{cam}} = R_{\text{w2c}} X_{\text{world}} + t_{\text{w2c}}, \qquad C_{\text{world}} = -R_{\text{w2c}}^\top t_{\text{w2c}}, \qquad R_{\text{c2w}} = R_{\text{w2c}}^\top$$

### Closed-Form Umeyama $\mathrm{Sim}(3)$ Alignment
Given $N \ge 3$ mutual camera optical center correspondences $(C_i^{\text{VGGT}}, C_i^{\text{COLMAP}})$, RANSAC + Umeyama estimates scale $s > 0$, proper rotation $R \in \mathrm{SO}(3)$ ($\det R = +1$), and translation $t \in \mathbb{R}^3$ minimizing:
$$\min_{s > 0,\, R \in \mathrm{SO}(3),\, t \in \mathbb{R}^3} \frac{1}{N} \sum_{i=1}^{N} \left\| C_i^{\text{COLMAP}} - \left(s R C_i^{\text{VGGT}} + t\right) \right\|_2^2$$

Orientation consistency is audited via the $\mathrm{SO}(3)$ geodesic angular error:
$$\theta_i = \arccos\!\left(\mathrm{clip}\!\left(\frac{\mathrm{tr}(R_{\text{COLMAP}, i}^{\text{c2w}} (R R_{\text{VGGT}, i}^{\text{c2w}})^\top) - 1}{2},\, -1,\, 1\right)\right)$$

### Confidence-Guided Adaptive Spatial Fusion (Fusion V1)
Raw VGGT confidences $c(p)$ are unbounded model scores rather than calibrated probabilities, so filtering uses an empirical percentile cutoff $\tau_{\text{base}} = Q_q(c)$. For each aligned VGGT point $p$ with nearest-neighbor distance $d(p) = \min_{q \in P_{\text{COLMAP}}} \|p - q\|_2$:
$$\text{admit}(p) = \begin{cases} c(p) \ge \tau_{\text{base}}, & \text{if } d(p) \ge d_{\text{gap}} \text{ (gap filling)} \\ c(p) \ge \alpha \, \tau_{\text{base}}, & \text{if } d(p) < d_{\text{gap}} \text{ (support reinforcement, } \alpha = 1.25\text{)} \end{cases}$$

### Reference-Consistency Geometric Metrics
Given $N_m$ uniformly sampled mesh surface points $M$ and $N_r$ reference points $R$:
$$\text{Chamfer L1}(M, R) = \frac{1}{|M|} \sum_{x \in M} \min_{y \in R} \|x - y\|_2 + \frac{1}{|R|} \sum_{y \in R} \min_{x \in M} \|y - x\|_2$$
$$\text{Precision}_\tau = \frac{1}{|M|}\sum_{x \in M} \mathbb{I}\!\left(\min_{y \in R}\|x - y\|_2 \le \tau\right), \quad \text{Recall}_\tau = \frac{1}{|R|}\sum_{y \in R} \mathbb{I}\!\left(\min_{x \in M}\|y - x\|_2 \le \tau\right), \quad F_{1,\tau} = \frac{2\,\text{Precision}_\tau\,\text{Recall}_\tau}{\text{Precision}_\tau + \text{Recall}_\tau}$$

---

## 6. Experimental Configuration & Completed Studies

### HPC Benchmark Setup
- **Benchmark Dataset:** Gerrard Hall architectural scene
- **Image-Count Configurations (7):** `5`, `10`, `20`, `30`, `50`, `75`, `100` views
- **VGGT Execution:** CPU-only (`CUDA` explicitly disabled), `float32`, resolution `518 x 518`, seed `42`
- **Largest Raw Prediction Run:** `26,832,400` raw 3D points (`100` images)
- **Completed Research Package:** `24` research tables (CSV & Markdown), `54` figures, and `137` SHA256-verified files (`outputs/final_research_v2/` locally)
- **Completed Ablations & Evaluations:**
  - Camera-correspondence $\mathrm{Sim}(3)$ alignment across image counts
  - Confidence percentile (`p25`, `p50`, `p75`, `p90`) and spatial stride (`1`, `2`, `4`) ablations
  - Screened Poisson vs. neural implicit POCO (`64`, `128`, `256` resolutions) comparison
  - Observation-track-restricted fusion & held-out reference coverage evaluation
  - Point-supported surface refinement (`d08`, `d12`, `d16`, `d20`) and connected-component cleaning

---

## 7. Key Results: CPU50 vs. CPU100, Scalability & Refinement

### Final Model Comparison (CPU50 Hybrid D08 vs. CPU100)

| Metric | CPU50 Hybrid D08 (Selected) | CPU100 |
|---|---:|---:|
| Input images | 50 | 100 |
| Vertices | **67,101** | 39,552 |
| Triangles | **132,201** | 76,903 |
| Connected components | **6** | 10 |
| Largest component | **99.56%** | — |
| Chamfer L1 (COLMAP units) | **0.140130** | 0.157382 |
| F-score @ 0.08 | **78.01%** | 72.18% |
| Surface support @ 0.08 | 99.899% | **99.923%** |
| Input coverage @ 0.08 | **97.86%** | 96.03% |
| Held-out recall @ 0.08 | **87.42%** | N/A *(0 unseen ref points)* |
| VGGT inference runtime (s) | **699.847** | 2,509.024 |
| Reported HPC memory (GiB) | **15.20** | 20.02 |

**Selection Rationale:** `CPU50 Hybrid D08` was selected over `CPU100` because it achieved better reference-consistency Chamfer L1 (`0.140130` vs. `0.157382`) and F-score (`78.01%` vs. `72.18%`), higher connectivity (`6` vs. `10` components), ~3.58x faster CPU inference (`699.847 s` vs. `2509.024 s`), and lower peak memory (`15.20 GiB` vs. `20.02 GiB`), while still leaving unseen reference points to evaluate held-out recall (`87.42%`).

### Visual Experimental Evidence

<p align="center">
  <img src="assets/figures/final_chamfer.png" width="48%" alt="Final Chamfer L1 Comparison">
  <img src="assets/figures/final_fscore.png" width="48%" alt="Final F-score Comparison">
</p>

<p align="center">
  <img src="assets/figures/final_runtime.png" width="48%" alt="CPU Runtime Comparison">
  <img src="assets/figures/final_memory.png" width="48%" alt="CPU Memory Comparison">
</p>

<p align="center">
  <img src="assets/figures/refinement_fscore_comparison.png" width="48%" alt="Refinement F-score Comparison">
  <img src="assets/figures/refinement_support_comparison.png" width="48%" alt="Refinement Surface Support Comparison">
</p>

<p align="center">
  <img src="assets/figures/runtime_scalability.png" width="48%" alt="Image-Count Runtime Scalability">
  <img src="assets/figures/observation_coverage.png" width="48%" alt="Observation Coverage Across Image Counts">
</p>

---

## 8. Installation & Setup

```bash
git clone https://github.com/RituSrivastava123/Hybrid-3D-Reconstruction-COLMAP-VGGT.git
cd Hybrid-3D-Reconstruction-COLMAP-VGGT

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / HPC:
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
pip install -e ".[research,demo,dev]"
```

For full Windows, Linux, and HPC instructions, official COLMAP/VGGT/POCO links, and dataset acquisition details, see [docs/reproducibility.md](docs/reproducibility.md).

---

## 9. Usage: Unified CLI, Interactive Demo & Reproducibility

### Unified CLI (`python -m src` or `hybrid3d`)

```bash
# Inspect CLI commands
python -m src --help

# 1. Generate deterministic image manifest
python -m src prepare-data --image-dir <IMAGES_DIR> --output-dir outputs/manifests --percentage 50 --seed 42

# 2. Inspect a COLMAP sparse binary model or run COLMAP SfM
python -m src colmap --inspect <COLMAP_SPARSE_DIR>

# 3. Validate a precomputed VGGT .npz/.pt export against a manifest
python -m src vggt --inspect <VGGT_EXPORT.npz> --manifest <MANIFEST.json>

# 4. Run Sim(3) camera alignment + diagnostic validation gate
python -m src align --colmap-dir <COLMAP_SPARSE_DIR> --vggt-export <VGGT_EXPORT.npz> --output-dir outputs/align

# 5. Run Fusion V0 + Confidence-Guided Adaptive Fusion V1
python -m src fuse --colmap-dir <COLMAP_SPARSE_DIR> --vggt-export <VGGT_EXPORT.npz> --output-dir outputs/fusion

# 6. Statistical outlier removal + Screened Poisson + point-supported refinement + component cleaning
python -m src mesh --input-ply outputs/fusion/fused_v1_confidence_guided.ply --output-dir outputs/mesh

# 7. Reference-consistency geometric evaluation
python -m src evaluate --target outputs/mesh/final_refined_mesh.ply --reference <COLMAP_SPARSE_DIR> --input-cloud outputs/fusion/fused_v1_confidence_guided.ply

# Or run the full precomputed-VGGT pipeline via YAML config:
python -m src run-pipeline --config configs/hybrid_cpu50.yaml
```

> **Note on Stage Dependencies:** `colmap` execution requires an external COLMAP binary; `vggt --run` requires the external `facebookresearch/vggt` package and `facebook/VGGT-1B` weights; POCO neural implicit meshing is executed externally via `valeoai/POCO`. Precomputed VGGT exports, alignment, Fusion V0/V1, Screened Poisson meshing, refinement, and evaluation execute end-to-end with the core Python environment.

### Lightweight Interactive Demonstration

Launch the Streamlit + Plotly 3D demonstration app:
```bash
streamlit run demo/app.py
# or:
python -m src demo
```

The demo interface explicitly separates **Precomputed Research Benchmark Results** (`CPU50 Hybrid D08` gallery, metrics, and local `outputs/final_demonstration/` meshes when present) from **Custom / Newly Generated `.ply` Reconstructions** and side-by-side original-vs-refined geometry inspection.

### Open3D Native Mesh Viewer

```bash
python -m src visualize outputs/final_demonstration/final_hybrid_rgb_mesh.ply
```

---

## 10. Testing & Continuous Integration

The test suite distinguishes **synthetic-fixture unit/CLI tests** (which run cleanly on any machine or GitHub Actions runner without datasets, weights, or GPUs) from **real-dataset validation tests** (`@pytest.mark.real_data`, requiring local untracked `data/gerrard-hall_small/`):

```bash
# Run synthetic unit, meshing, evaluation, config, and CLI tests (CI default):
python -m pytest -v -m "not real_data"

# Run full suite (executes real-data tests when data/gerrard-hall_small is present, skips gracefully otherwise):
python -m pytest -v
```

*(Historical baseline validation on the full local dataset passed 92/92 tests prior to modular extraction and synthetic CLI/meshing test expansion.)*

---

## 11. Repository Structure

```text
Hybrid-3D-Reconstruction-COLMAP-VGGT/
├── .github/workflows/ci.yml      # Cross-platform CI (Ubuntu + Windows, Python 3.10 & 3.12)
├── assets/
│   ├── figures/                  # 8 genuine experimental result figures
│   └── reconstruction/           # 3 genuine CPU50 Hybrid D08 mesh screenshots
├── configs/
│   ├── hybrid_cpu50.yaml         # CPU50 Hybrid D08 pipeline configuration
│   └── pilot.yaml                # Original pilot study configuration
├── demo/
│   └── app.py                    # Lightweight interactive Streamlit + Plotly 3D viewer
├── docs/
│   ├── reproducibility.md        # Windows/Linux/HPC setup & reproduction guide
│   └── vggt_conventions.md       # Mathematical & export conventions (w2c, Sim(3), HPC format)
├── scripts/                      # Original preserved experimental & consolidation scripts
├── src/
│   ├── alignment/                # Umeyama Sim(3), RANSAC matcher, validation gate
│   ├── colmap/                   # COLMAP binary reader & cross-platform runner
│   ├── data/                     # Deterministic ImageDataset & SubsetSampler
│   ├── evaluation/               # Reference-consistency geometric evaluation
│   ├── fusion/                   # PointCloud container, confidence analysis, Fusion V0/V1
│   ├── meshing/                  # Outlier filtering, Poisson meshing, refinement, RGB transfer
│   ├── vggt/                     # VGGTResult, .npz/.pt loader, export adapter
│   ├── cli.py                    # Unified CLI entrypoint
│   └── config.py                 # YAML configuration dataclasses & loader
├── tests/                        # Unit, synthetic-fixture, CLI, and real-data tests
├── CITATION.cff
├── CONTRIBUTING.md
├── CHANGELOG.md
├── pyproject.toml
├── requirements.txt
└── TEAMMATE_HANDOFF_GUIDE.md     # Archived Phase 7 handoff note
```

---

## 12. Scientific Limitations

To maintain strict scientific accuracy for academic review and evaluation:
- **No Independent Ground Truth:** COLMAP serves as a reference reconstruction, not independent metric LiDAR/laser ground truth.
- **Relative Coordinate Scale:** All distances and thresholds (`0.04`, `0.08`, `0.10`, `0.20`) are expressed in COLMAP coordinate units rather than calibrated metric meters.
- **Reference-Consistency vs. Absolute Accuracy:** Chamfer L1, F-score, surface support, and input coverage measure reference consistency and input fidelity rather than absolute geometric truth.
- **Uncalibrated Confidences:** VGGT confidence scores are raw model-internal scores, not calibrated probabilities.
- **Undefined CPU100 Held-Out Recall:** CPU100 uses all 100 views, leaving zero unseen reference points; held-out recall is `N/A` rather than zero.
- **Single Scene & Single Inference Run:** Experiments evaluate a single architectural benchmark scene (Gerrard Hall) with one VGGT CPU inference run per image-count configuration (`seed=42`).
- **Non-Watertight Output:** The final CPU50 Hybrid D08 demonstration mesh is not watertight and retains visible reconstruction imperfections where coverage or confidence is limited.
- **Empirical Hyperparameters:** Refinement thresholds and Poisson parameters were chosen empirically on the benchmark scene rather than via exhaustive cross-scene tuning.

---

## 13. References & Acknowledgements

- **COLMAP:** Schönberger, J. L., & Frahm, J.-M. (2016). *Structure-from-Motion Revisited*. CVPR. [colmap.github.io](https://colmap.github.io/)
- **VGGT:** Wang, J., Chen, M., Karaev, N., Vedaldi, A., Rupprecht, C., & Novotny, D. (2025). *VGGT: Visual Geometry Grounded Transformer*. arXiv:2503.11651. [facebookresearch/vggt](https://github.com/facebookresearch/vggt)
- **POCO:** Boulch, A., & Marlet, R. (2022). *POCO: Point Convolution for Surface Reconstruction*. CVPR. [valeoai/POCO](https://github.com/valeoai/POCO)
- **Umeyama Alignment:** Umeyama, S. (1991). *Least-squares estimation of transformation parameters between two point patterns*. IEEE TPAMI.
- **Screened Poisson Surface Reconstruction:** Kazhdan, M., & Hoppe, H. (2013). *Screened Poisson Surface Reconstruction*. ACM TOG.
- **Open3D:** Zhou, Q.-Y., Park, J., & Koltun, V. (2018). *Open3D: A Modern Library for 3D Data Processing*.

### Licensing Note
No standalone `LICENSE` file has been added yet pending author and institutional confirmation of ownership and third-party model/dataset compatibility (COLMAP, VGGT, POCO, Gerrard Hall).

---

## 14. Future Research Directions

*(Proposed enhancements beyond the completed Gerrard Hall benchmark)*
- Evaluate the full hybrid pipeline across multi-room **indoor benchmark datasets** (e.g., ScanNet++, Replica) with independent laser-scanned metric ground truth.
- Automate **uncertainty calibration** for VGGT raw confidence logits across indoor illumination and texture regimes.
- Integrate **GPU-accelerated POCO** and **learning-based surface refinement** directly into the unified CLI workflow.
- Extend **multi-seed statistical variance analysis** across image-count configurations.
