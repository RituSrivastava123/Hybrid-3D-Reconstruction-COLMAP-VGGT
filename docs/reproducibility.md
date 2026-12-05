# Environment Setup & Reproducibility Guide

This guide covers setting up the repository across **Windows**, **Linux**, and **HPC CPU/GPU clusters**, obtaining external dependencies and datasets from official sources, and reproducing the pipeline stages.

---

## 1. Python Environment Setup

### Core Environment (Windows / Linux / HPC)

```bash
git clone https://github.com/RituSrivastava123/Hybrid-3D-Reconstruction-COLMAP-VGGT.git
cd Hybrid-3D-Reconstruction-COLMAP-VGGT

# Create and activate a virtual environment (Python >= 3.10, tested on 3.12)
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / HPC:
source .venv/bin/activate

# Install core + research + demo dependencies
pip install --upgrade pip
pip install -r requirements.txt
pip install -e ".[research,demo,dev]"
```

On headless Linux / HPC nodes, Open3D may require system libraries (`libgl1`, `libgomp1`).

Verify installation without needing any external dataset or GPU:
```bash
python -m pytest -v -m "not real_data"
python -m src --help
```

---

## 2. External Tools, Datasets, and Checkpoints

Large datasets, pretrained neural weights, and raw `.npz`/`.ply` outputs are intentionally excluded via `.gitignore`. Obtain external components from their official distributions:

| Component | Purpose | Official Source |
|---|---|---|
| **COLMAP** | Sparse SfM (and optional dense MVS reference) | [colmap.github.io](https://colmap.github.io/install.html) |
| **VGGT** | Dense neural 3D point maps, cameras, raw confidences | [facebookresearch/vggt](https://github.com/facebookresearch/vggt) (`pip install git+https://github.com/facebookresearch/vggt.git`) |
| **VGGT-1B Weights** | Pretrained checkpoint (`facebook/VGGT-1B`) | [Hugging Face: facebook/VGGT-1B](https://huggingface.co/facebook/VGGT-1B) |
| **POCO** | Secondary neural implicit meshing comparison | [valeoai/POCO](https://github.com/valeoai/POCO) |
| **Gerrard Hall Dataset** | Architectural benchmark scene (100 images + sparse model) | [COLMAP Sample Datasets](https://demuc.de/colmap/) |
| **ScanNet++** *(target indoor domain)* | Future general indoor validation | [ScanNet++ Official Portal](https://kaldir.vc.in.tum.de/scannetpp/) |

### Configuring COLMAP Path

The runner resolves COLMAP automatically in the following order:
1. Explicit `--colmap-bin <path>` CLI argument
2. `COLMAP_EXECUTABLE` environment variable
3. `colmap` on system `PATH`
4. Legacy Windows fallback `C:\COLMAP\bin\colmap.exe`

```bash
# Linux / HPC example:
export COLMAP_EXECUTABLE=$(which colmap)
```

---

## 3. CPU-Only vs. GPU Execution Workflows

| Stage | CPU-Only (Laptop / HPC CPU) | NVIDIA GPU / Colab |
|---|---|---|
| Manifest preparation (`prepare-data`) | Supported | Supported |
| COLMAP sparse SfM (`colmap`) | Supported (`--use-gpu` off) | Supported (`--use-gpu` on) |
| VGGT neural inference (`vggt --run`) | Supported on high-RAM HPC (`float32`, 518x518, seed 42; e.g., 15.20 GiB for 50 views, 20.02 GiB for 100 views) | Recommended for interactive speed (`scripts/run_vggt_colab.py` or `notebooks/run_vggt_gerrard_hall_30_colab.ipynb`) |
| Precomputed VGGT validation (`vggt --inspect`) | Supported | Supported |
| Sim(3) alignment & Fusion V0/V1 (`align`, `fuse`) | Supported | Supported |
| Screened Poisson meshing & refinement (`mesh`) | Supported (Open3D CPU) | Supported |
| POCO implicit meshing | Not included natively in CPU package; run via `valeoai/POCO` GPU environment | Supported via external POCO repo |

---

## 4. Running via Unified CLI (`hybrid3d` / `python -m src`)

### Step-by-Step Modular Execution
```bash
# 1. Generate deterministic image manifests
python -m src prepare-data --image-dir data/gerrard-hall/images --output-dir outputs/manifests --percentage 50 --seed 42

# 2. Inspect existing COLMAP sparse model (or run COLMAP from manifest)
python -m src colmap --inspect data/gerrard-hall/sparse_bin

# 3. Validate precomputed VGGT export against manifest
python -m src vggt --inspect outputs/vggt_cpu_experiments/test_scenes/gerrard_hall_50_real/vggt_output_real.npz --manifest outputs/vggt_cpu_experiments/test_scenes/gerrard_hall_50_real/manifest.json

# 4. Run Sim(3) camera alignment + validation gate
python -m src align --colmap-dir data/gerrard-hall/sparse_bin --vggt-export <vggt.npz> --output-dir outputs/align_cpu50

# 5. Run confidence-guided adaptive RGB fusion
python -m src fuse --colmap-dir data/gerrard-hall/sparse_bin --vggt-export <vggt.npz> --output-dir outputs/fusion_cpu50 --voxel-size 0.04 --confidence-percentile 75 --gap-threshold 0.08 --stride 4

# 6. Outlier removal, Screened Poisson meshing, point-supported refinement, component cleaning
python -m src mesh --input-ply outputs/fusion_cpu50/fused_v1_confidence_guided.ply --output-dir outputs/mesh_cpu50 --depth 8 --support-threshold 0.08 --min-component-triangles 50

# 7. Reference-consistency geometric evaluation
python -m src evaluate --target outputs/mesh_cpu50/final_refined_mesh.ply --reference data/gerrard-hall/sparse_bin --input-cloud outputs/fusion_cpu50/fused_v1_confidence_guided.ply --output-json outputs/mesh_cpu50/eval.json
```

### Single-Command Pipeline with YAML Config
Edit paths in `configs/hybrid_cpu50.yaml` (or pass overrides) and run:
```bash
python -m src run-pipeline --config configs/hybrid_cpu50.yaml
```

---

## 5. Reproducing Historical Experimental Scripts

All original experimental scripts in `scripts/` are preserved verbatim for exact reproducibility of the 24 tables and 54 figures once local `data/` and HPC `outputs/` are in place:

1. **VGGT CPU alignment & scalability:** `scripts/evaluate_vggt_image_count_alignment.py`, `scripts/evaluate_vggt_cpu_scalability.py`, `scripts/extend_cpu100_alignment.py`, `scripts/extend_cpu100_scalability.py`
2. **Adaptive RGB fusion & ablations:** `scripts/run_confidence_ablation.py`, `scripts/evaluate_density_ablation.py`, `scripts/evaluate_vggt_image_count_geometry.py`, `scripts/evaluate_restricted_input_fusion.py`
3. **Poisson & POCO surface meshing:** `scripts/run_poisson_real.py`, `scripts/run_image_count_poisson.py`, `scripts/evaluate_poco_three_density.py`, `scripts/colorize_poco_meshes.py`
4. **Point-supported refinement & final candidate selection:** `scripts/run_final_hybrid_refinement.py`, `scripts/run_final_hybrid_refinement_cpu100.py`, `scripts/prepare_final_demonstration.py`, `scripts/prepare_cpu100_final_candidate.py`
5. **Research consolidation:** `scripts/consolidate_final_research.py`, `scripts/consolidate_final_research_v2.py`
