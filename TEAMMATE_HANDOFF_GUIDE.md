# Major Project: Teammate Handoff & Progress Guide (Historical Phase 7 Archive)

> **Historical Note:** This document is preserved from **Task 7 (prototype 30-image GPU inference handoff)** during mid-project development when 66 unit tests were active. For the completed project documentation, full 7-configuration HPC CPU benchmark results, and current CLI usage, see [README.md](README.md) and [docs/reproducibility.md](docs/reproducibility.md).

**Project Title:** RGB-Based 3D Reconstruction and Mesh Generation for Indoor Environments  
**Archived Phase:** Task 7 — VGGT GPU Inference & Real Sim(3) Camera Alignment  
**Archived Test Suite Status:** 66 / 66 Unit Tests Passing at Phase 7  

---

## 1. Executive Summary & Project Goal

This research project develops a hybrid 3D reconstruction and surface meshing pipeline that bridges **classical Structure-from-Motion / Multi-View Stereo (COLMAP)** with **deep foundation models (Visual Geometry Grounded Transformer - VGGT)**.

### The Research Question
Can confidence-guided spatial fusion of sparse/dense COLMAP point clouds and VGGT neural point predictions yield more complete, watertight, and accurate indoor 3D surface meshes (via Screened Poisson or POCO meshing), especially under challenging sparse-view regimes (100%, 50%, 25% views)?

### How the Pipeline Works
```
Images (Manifest-Ordered)
  ├──> [COLMAP SfM] ──────> Sparse Point Cloud + Cameras (OpenCV w2c)
  │                                   │
  └──> [VGGT Transformer] ──> Point Map + Confidences + Cameras (OpenCV w2c)
                                      │
                                      ▼
                      Mutual Camera Sim(3) Alignment
                         (RANSAC Umeyama on Centers)
                                      │
                                      ▼
                      Alignment Validation Gate (Task 6A)
                                      │
                                      ▼
                      [Next: Confidence Fusion & Meshing]
```

---

## 2. What Has Been Completed So Far (Tasks 1 – 6B)

All upstream components have been implemented, tested, and validated with **66 passing unit tests**:

| Task | Module / File | Description & Verification Status |
| :--- | :--- | :--- |
| **Task 1** | `src/colmap/bin_reader.py`<br>`tests/test_colmap_reader.py` | **COLMAP Binary Reader:** Reads `cameras.bin`, `images.bin`, and `points3D.bin`. Verified on prototype dataset: 23 registered images, 10,044 3D points, mean reprojection error 1.0577 px. (5 tests) |
| **Task 2** | `src/data/dataset.py`<br>`src/data/sampler.py`<br>`tests/test_sampler.py` | **Deterministic Dataset & Subsampler:** Generates immutable `ImageManifest` for 100%, 50%, 25% subsets with seeds 42, 123, 2024. Guarantees both COLMAP and VGGT receive identical image sets in identical order. (11 tests) |
| **Task 3** | `src/colmap/colmap_runner.py`<br>`tests/test_colmap_runner.py` | **COLMAP Sparse Runner Wrapper:** Automates local execution of COLMAP 4.1.1 executable (`colmap.exe`) using manifest-specified views. Successfully reconstructed sparse model at `outputs/colmap_prototype_100pct/`. (7 tests) |
| **Task 4** | `src/vggt/base.py`<br>`src/vggt/loader.py`<br>`tests/test_vggt_loader.py` | **VGGT Interface & Precomputed Loader:** Standardized `VGGTResult` dataclass. Zero-copy buffer bridge resolves PyTorch 1.13 / NumPy 2.2 compatibility. Preserves raw, unnormalized confidence scores. (12 tests) |
| **Task 5** | `src/alignment/sim3.py`<br>`src/alignment/matcher.py`<br>`tests/test_sim3.py` | **Camera-Correspondence Sim(3) Alignment:** Closed-form Umeyama algorithm + RANSAC outlier filtering. Aligns VGGT coordinate frame to COLMAP using mutual camera optical centers $C = -R^\top t$. Ground-truth poses are strictly avoided for alignment. (15 tests) |
| **Task 6A** | `src/alignment/validator.py`<br>`tests/test_alignment_validator.py` | **Alignment Validation Gate:** Evaluates recovered Sim(3) transformation. Computes shared view count, inlier ratio, pre/post RMSE and median center residuals, $\mathrm{SO}(3)$ geodesic rotation errors, scale, and diagnostics. (6 tests) |
| **Task 6B** | `src/vggt/adapter.py`<br>`tests/test_vggt_adapter.py` | **VGGT Inference/Export Adapter:** Bridges official `facebookresearch/vggt` outputs into `VGGTResult`. Validates SO(3) rotation matrices, finiteness, and strict manifest view ordering. (10 tests) |

---

## 3. The Immediate Task: Task 7 (VGGT GPU Inference)

### Why This Needs GPU Inference
The local laptop development machine has an Intel i5 CPU and no CUDA GPU. VGGT (`facebook/VGGT-1B`) is a vision transformer requiring PyTorch with CUDA acceleration (typically 12–16 GB VRAM on a free Google Colab T4 or A100 GPU).

### What You (Teammate) Need to Do
Run inference on the **exact 30 images** of the Gerrard Hall prototype dataset using the provided Google Colab notebook, and export the resulting predictions package (`.npz`).

---

## 4. The Exact Files You Need

All required input files are ready in the repository:

1. **Colab Notebook:**  
   `notebooks/run_vggt_gerrard_hall_30_colab.ipynb`  
   *(Turnkey, self-contained notebook to run in Google Colab).*
2. **Packaged Images:**  
   `outputs/vggt_gerrard_hall_30/gerrard_hall_30_images.zip`  
   *(Contains the 30 prototype images, 248.4 MB).*
3. **Dataset Manifest:**  
   `outputs/vggt_gerrard_hall_30/manifest.json`  
   *(Defines the exact filename list and sequential order).*
4. **Alternative Standalone GPU Script (if using a Linux / NVIDIA workstation instead of Colab):**  
   `scripts/run_vggt_colab.py`
5. **Conventions Reference:**  
   `docs/vggt_conventions.md`  
   *(Details the OpenCV world-to-camera convention and coordinate frames).*

---

## 5. Step-by-Step Instructions to Run on Google Colab

### Step 1: Open Google Colab
1. Go to [Google Colab](https://colab.research.google.com/).
2. Click **Upload** and upload `notebooks/run_vggt_gerrard_hall_30_colab.ipynb`.

### Step 2: Select a GPU Runtime
1. In Colab menu, go to: **Runtime** -> **Change runtime type**.
2. Select **T4 GPU** (or A100 / V100 if you have Colab Pro).
3. Click **Save**.

### Step 3: Run the Cells in Sequence
The notebook has 6 clearly labeled cells:
1. **Step 1 (Check GPU):** Runs `nvidia-smi` and checks PyTorch CUDA availability.
2. **Step 2 (Install VGGT):** Installs official `facebookresearch/vggt` from GitHub:
   ```bash
   pip install git+https://github.com/facebookresearch/vggt.git
   ```
3. **Step 3 (Upload Inputs):** Prompts you to upload:
   - `gerrard_hall_30_images.zip`
   - `manifest.json`  
   *(These are in `outputs/vggt_gerrard_hall_30/` in the project repo).*
4. **Step 4 (Run VGGT-1B):** Loads `facebook/VGGT-1B`, batches the 30 images strictly in manifest sequence, and executes forward inference. (Takes ~15–40 seconds on T4 GPU).
5. **Step 5 (Export Package):** Saves the predicted camera matrices, 3D point cloud, raw confidences, depth maps, and metadata.
6. **Step 6 (Download Artifacts):** Colab will automatically download two files to your computer:
   - `vggt_output_gerrard_hall_30.npz` (~15–30 MB)
   - `vggt_inference_metadata.json` (< 5 KB)

---

## 6. What to Deliver Back & Next Steps

### Files to Hand Over:
1. `vggt_output_gerrard_hall_30.npz`
2. `vggt_inference_metadata.json`

### Where They Go in the Repository:
Place both files into the repository-relative directory:
`outputs/vggt_gerrard_hall_30/`

### What Happens Next Automatically:
Once the files are in place, run the local evaluation script from the repository root:
```powershell
$env:PYTHONPATH = "."
python scripts/evaluate_real_vggt_alignment.py
```
This script will:
1. Ingest your VGGT output through `VGGTExportAdapter`.
2. Match the 23 mutual cameras between COLMAP and VGGT.
3. Compute the optimal Sim(3) rotation, scale, and translation via RANSAC Umeyama.
4. Run the Task 6A Alignment Validation Gate and output:
   - Residual errors (RMSE, median, max)
   - Rotation geodesic angular error
   - Alignment validation pass/fail report (`validation_report.json` and `summary.txt`).

After this validation passes, we move directly to **Task 8: Confidence-Guided Spatial Point Cloud Fusion & Surface Meshing (Screened Poisson / POCO)**!
