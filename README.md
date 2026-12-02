# Major Project: RGB-Based 3D Reconstruction and Mesh Generation for Indoor Environments

Undergraduate Major Project investigating confidence-guided spatial fusion between classical Structure-from-Motion / Multi-View Stereo (COLMAP) and vision foundation models (Visual Geometry Grounded Transformer - VGGT) for surface mesh reconstruction (Screened Poisson / POCO) across varying image density regimes (100%, 50%, 25%).

---

## Quick Navigation

- **Teammate Handoff & GPU Inference Guide:** [TEAMMATE_HANDOFF_GUIDE.md](TEAMMATE_HANDOFF_GUIDE.md)
- **VGGT Mathematical Conventions:** [docs/vggt_conventions.md](docs/vggt_conventions.md)
- **Colab GPU Inference Notebook:** [notebooks/run_vggt_gerrard_hall_30_colab.ipynb](notebooks/run_vggt_gerrard_hall_30_colab.ipynb)
- **Packaged Input Images for Colab:** [outputs/vggt_gerrard_hall_30/gerrard_hall_30_images.zip](outputs/vggt_gerrard_hall_30/gerrard_hall_30_images.zip)
- **Image Sequence Manifest:** [outputs/vggt_gerrard_hall_30/manifest.json](outputs/vggt_gerrard_hall_30/manifest.json)

---

## Current Status (Tasks 1 – 8 Complete, 80/80 Tests Passing)

- **COLMAP Parser & Sparse Runner:** Implemented and validated on 30-image prototype reconstruction.
- **Deterministic Subsampling:** Manifest-driven view selection (100%, 50%, 25% views; seeds 42, 123, 2024).
- **VGGT Precomputed Loader & Export Adapter:** Strict view validation, zero-copy PyTorch/NumPy bridge, OpenCV w2c convention compliance.
- **Sim(3) Camera Alignment:** 7-DoF Umeyama + RANSAC on mutual camera optical centers $C = -R^\top t$.
- **Alignment Validation Gate (Task 6A/7):** Automated diagnostic reporting of inliers, RMSE/median residuals, and geodesic rotation error (`scripts/evaluate_real_vggt_alignment.py`).
- **Point Cloud Fusion V0 & V1 (Task 8):** Spatial union, voxel deduplication, and confidence-guided adaptive gap-filling (`src/fusion/`, `scripts/run_fusion_prototype.py`).
- **Current Milestone (Task 9):** Surface mesh reconstruction using Screened Poisson meshing on fused point clouds.

To run the unit test suite:
```powershell
pytest -v
```
