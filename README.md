

## Research Demonstration

![Tests](https://img.shields.io/badge/Tests-92%20Passed-brightgreen)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![HPC](https://img.shields.io/badge/HPC-CPU%20Inference-orange)
![Research](https://img.shields.io/badge/Research-3D%20Vision-purple)

### Final RGB Reconstruction

**Gerrard Hall | CPU50 Hybrid D08**

<p align="center">
  <img src="assets/reconstruction/front_view.png" width="85%">
</p>

<p align="center">
  <img src="assets/reconstruction/angled_view.png" width="48%">
  <img src="assets/reconstruction/side_view.png" width="48%">
</p>

Actual reconstructed RGB mesh containing 67,101 vertices
and 132,201 triangles.

### Research Highlights

| Metric | Result |
|---|---:|
| Automated tests | 92/92 passed |
| HPC inference configurations | 7 |
| Largest raw prediction experiment | 26.83 million points |
| Research tables | 24 |
| Research figures | 54 |
| Final reference-consistency F-score | 78.01% |
| Surface support | 99.90% |
| Input coverage | 97.86% |

### Reconstruction Pipeline

```mermaid
flowchart TD
    A[Input RGB Images] --> B[COLMAP Sparse Reconstruction]
    A --> C[VGGT Dense Prediction]
    B --> D[Sim3 Camera Alignment]
    C --> D
    D --> E[Confidence-Aware RGB Fusion]
    E --> F[Poisson and POCO Experiments]
    E --> G[Statistical Outlier Removal]
    G --> H[Poisson Surface Reconstruction]
    H --> I[Point-Supported Refinement]
    I --> J[Connected Component Cleaning]
    J --> K[Final RGB Mesh]
    F --> L[Geometric Evaluation]
    K --> L
```

### Final Model Comparison

<p align="center">
  <img src="assets/figures/final_chamfer.png" width="48%">
  <img src="assets/figures/final_fscore.png" width="48%">
</p>

### Computational Performance

<p align="center">
  <img src="assets/figures/final_runtime.png" width="48%">
  <img src="assets/figures/final_memory.png" width="48%">
</p>

### Surface Refinement

<p align="center">
  <img src="assets/figures/refinement_fscore_comparison.png" width="48%">
  <img src="assets/figures/refinement_support_comparison.png" width="48%">
</p>

### Image-Count Scalability

<p align="center">
  <img src="assets/figures/runtime_scalability.png" width="48%">
  <img src="assets/figures/observation_coverage.png" width="48%">
</p>

### Research Interpretation

The CPU50 configuration was selected among the two final
refined candidates based on reference consistency,
surface connectivity and computational cost.

COLMAP is used as a reference reconstruction rather than
independent geometric ground truth. The final mesh is
not watertight and retains visible reconstruction
imperfections.

---

# Major Project: RGB-Based 3D Reconstruction and Mesh Generation for Indoor Environments

## Project Overview

This undergraduate major project investigates confidence-guided hybrid 3D reconstruction by combining classical Structure-from-Motion (COLMAP) with a vision foundation model (Visual Geometry Grounded Transformer, VGGT).

The proposed pipeline integrates camera alignment, confidence-aware adaptive point-cloud fusion, RGB preservation, surface reconstruction and geometric refinement.

The experimental evaluation uses the Gerrard Hall architectural dataset across seven image-count configurations: 5, 10, 20, 30, 50, 75 and 100 images.

## Research Objectives

- Investigate classical and neural 3D reconstruction.
- Align VGGT predictions with COLMAP coordinates using Sim(3).
- Develop confidence-guided adaptive point-cloud fusion.
- Preserve RGB information throughout reconstruction.
- Compare Poisson and POCO surface reconstruction.
- Investigate confidence thresholds and point-cloud density.
- Improve surface quality through point-supported refinement.
- Evaluate computational scalability under CPU-only inference.
- Identify a suitable reconstruction-quality and computational-cost trade-off.

## System Architecture

Input RGB Images
    |
    +-- COLMAP Sparse Reconstruction
    |
    +-- VGGT Dense Neural Prediction
            |
    Camera Correspondence and Sim(3) Alignment
            |
    Confidence-Guided Adaptive RGB Fusion
            |
    Poisson / POCO Surface Reconstruction
            |
    Statistical Outlier Removal
            |
    Point-Supported Surface Refinement
            |
    Connected-Component Cleaning
            |
    Final RGB Mesh and Geometric Evaluation

## Implemented Components

- COLMAP binary parsing and sparse reconstruction.
- Deterministic image selection and manifest generation.
- VGGT precomputed prediction loading and export validation.
- World-to-camera convention handling.
- Umeyama and RANSAC-based Sim(3) alignment.
- Camera position and rotation validation.
- Confidence-aware adaptive fusion.
- RGB-integrated point-cloud reconstruction.
- Confidence percentile and density ablation.
- Poisson and POCO surface reconstruction.
- Observation-track-restricted geometric evaluation.
- Held-out reference coverage evaluation.
- Statistical outlier removal.
- Point-supported surface refinement.
- Connected-component cleaning.
- Final reconstruction model selection.

## Experimental Configuration

Dataset: Gerrard Hall

VGGT inference configurations:

- 5 images
- 10 images
- 20 images
- 30 images
- 50 images
- 75 images
- 100 images

Inference settings:

- Device: CPU
- Precision: float32
- Resolution: 518 x 518
- Random seed: 42
- GPU disabled during CPU benchmarks

The largest experiment generated 26,832,400 raw 3D point predictions from 100 input images.

## Selected Demonstration Model

CPU50 Hybrid D08

The selected model combines COLMAP and VGGT geometry through confidence-guided adaptive fusion, followed by statistical outlier removal, Poisson reconstruction, point-supported refinement and connected-component cleaning.

| Metric | Result |
|---|---:|
| Input images | 50 |
| Vertices | 67,101 |
| Triangles | 132,201 |
| Connected components | 6 |
| Largest component | 99.56% |
| Chamfer L1 | 0.140130 |
| F-score at 0.08 | 78.01% |
| Surface support at 0.08 | 99.90% |
| Input coverage at 0.08 | 97.86% |
| Held-out recall at 0.08 | 87.42% |
| VGGT inference runtime | 699.847 seconds |
| Reported HPC memory | 15.20 GiB |

## Final Model Comparison

| Metric | CPU50 | CPU100 |
|---|---:|---:|
| Vertices | 67,101 | 39,552 |
| Triangles | 132,201 | 76,903 |
| Connected components | 6 | 10 |
| Chamfer L1 | 0.140130 | 0.157382 |
| F-score at 0.08 | 78.01% | 72.18% |
| Surface support | 99.899% | 99.923% |
| Input coverage | 97.86% | 96.03% |
| Held-out recall | 87.42% | N/A |
| Inference runtime (seconds) | 699.847 | 2509.024 |
| Reported memory (GiB) | 15.20 | 20.02 |

CPU50 was selected among the two final refined candidates because it provides better measured reference consistency, greater surface connectivity and lower computational cost.

CPU100 remains an alternative experimental candidate and provides complete COLMAP observation coverage.

## Final Research Evidence

The versioned final research package is available locally at:

`outputs/final_research_v2/`

It contains:

- 24 research tables in CSV and Markdown formats.
- 54 research figures.
- Experimental protocols and metadata.
- Both final RGB reconstruction candidates.
- HPC reproducibility records.
- Model selection documentation.
- SHA256 checksum manifest.

All 137 listed files passed integrity verification during package generation.

The historical research package is preserved at:

`outputs/final_research/`

## Important Project Locations

| Location | Purpose |
|---|---|
| src/data/ | Dataset and image manifest handling |
| src/colmap/ | COLMAP reconstruction interfaces |
| src/vggt/ | VGGT loading and export interfaces |
| src/fusion/ | Confidence-aware point-cloud fusion |
| scripts/ | Reconstruction and evaluation experiments |
| docs/ | Mathematical and technical documentation |
| notebooks/ | Historical Colab inference workflow |
| outputs/final_demonstration/ | Selected CPU50 model |
| outputs/final_demonstration_cpu100/ | Alternative CPU100 model |
| outputs/final_model_selection/ | Final model comparison |
| outputs/final_research_v2/ | Consolidated research evidence |

Large experimental outputs may be stored separately from the Git repository.

## Quick Navigation

- [VGGT Mathematical Conventions](docs/vggt_conventions.md)
- [Teammate Handoff Guide](TEAMMATE_HANDOFF_GUIDE.md)
- [Historical Colab Notebook](notebooks/run_vggt_gerrard_hall_30_colab.ipynb)

## Run the Final Demonstration

From the project root in Windows PowerShell:

```powershell
@'
import open3d as o3d

mesh = o3d.io.read_triangle_mesh(
    "outputs/final_demonstration/final_hybrid_rgb_mesh.ply"
)

assert len(mesh.triangles) > 0

mesh.compute_vertex_normals()

o3d.visualization.draw_geometries(
    [mesh],
    window_name="Final Hybrid 3D Reconstruction - Gerrard Hall",
    width=1400,
    height=900,
    mesh_show_back_face=True
)
'@ | python -
```

## Testing

Run the unit and integration test suite:

```powershell
python -m pytest -v
```

Final test validation: **92/92 tests passed in 23.41 seconds**, with zero failures and zero collection errors.

The pytest.ini configuration restricts test discovery to the active tests directory, excluding historical backups and generated outputs.

## Evaluation Limitations

- COLMAP is a reference reconstruction, not independent geometric ground truth.
- Distances are expressed in COLMAP coordinate units.
- VGGT confidence scores are not calibrated probabilities.
- Surface support and input coverage are input-relative metrics.
- Held-out reference coverage is not independent ground-truth evaluation.
- CPU100 held-out recall is undefined because no unseen reference points remain.
- CPU100 restricted-fusion equivalence was not separately tested.
- Experiments were conducted on a single architectural scene.
- Scalability measurements use one inference run per configuration.
- Refinement parameters were selected empirically.
- The final reconstruction is not watertight.
- Visible reconstruction imperfections remain.
- CPU50 is the selected demonstration candidate, not a universally optimal image count.
- The consolidated evidence package does not include every raw dataset file or the full model checkpoint.

## Project Status

Core reconstruction implementation and the planned experimental evaluation are complete for the current research scope.

Final demonstration model: CPU50 Hybrid D08.
