# VGGT Interface & Output Conventions (Developer Reference)

## 1. Official Architecture & Source
- **Official Paper:** *"VGGT: Visual Geometry Grounded Transformer"* (Meta FAIR, arXiv:2503.11651)
- **Official Repository:** `facebookresearch/vggt` (`https://github.com/facebookresearch/vggt`)
- **Model Checkpoints:** e.g., `facebook/VGGT-1B` on Hugging Face.

---

## 2. Official Camera Extrinsic Convention (Verified)

In the official VGGT implementation, camera poses are decoded via:
```python
extrinsic, intrinsic = pose_encoding_to_extri_intri(...)
```
and explicitly documented in the official demo as:
> *"following OpenCV convention (camera from world)"*

Therefore:
1. **Raw Extrinsics ($[R_{\text{w2c}} \mid t_{\text{w2c}}]$):**
   $$X_{\text{cam}} = R_{\text{w2c}} X_{\text{world}} + t_{\text{w2c}}$$
2. **Camera Optical Center ($C_{\text{world}}$):**
   $$C_{\text{world}} = -R_{\text{w2c}}^\top t_{\text{w2c}}$$
3. **Camera Orientation in World Frame ($R_{\text{c2w}}$):**
   $$R_{\text{c2w}} = R_{\text{w2c}}^\top$$
4. **COLMAP Parallel:**
   COLMAP natively follows the exact same camera-from-world (world-to-camera) convention ($X_{\text{cam}} = R X_{\text{world}} + t$, $C = -R^\top t$).

---

## 3. Historical Adapter Output Format

During forward inference, VGGT processes an ordered image sequence of length $S$ (where images are resized to spatial resolution $H \times W$):

| Key | Tensor Shape | Data Type | Physical Meaning |
| :--- | :--- | :--- | :--- |
| `pred_cameras` | `(S, 4, 4)` | `float64` / `float32` | Extrinsic camera transformation matrices $[R_{\text{w2c}} \mid t_{\text{w2c}}]$ following OpenCV camera-from-world convention. |
| `world_points` | `(S, H, W, 3)` | `float64` / `float32` | 3D coordinate map $[X, Y, Z]$ predicted for every pixel of every input image in VGGT world space. |
| `world_points_conf`| `(S, H, W)` | `float64` / `float32` | Raw, unnormalized per-pixel model confidence score corresponding to each 3D point. |
| `depth` (optional)| `(S, H, W)` | `float64` / `float32` | Predicted dense depth maps for each view. |

---

## 4. Coordinate & Camera Conventions
- **Origin & Gauge:** VGGT predicts geometry in an internal feed-forward coordinate frame rooted in the first view or canonical sequence anchor.
- **Camera Frame Convention:** Standard pinhole vision convention (+X right, +Y down, +Z along viewing optical axis).
- **Transformation Status:** All VGGT outputs are preserved strictly in their native coordinate frame. ScanNet++ ground-truth poses are **never** used for reconstruction alignment.

---

## 5. Confidence Conventions
- **Unbounded Nature:** Raw confidence scores (`world_points_conf`) represent model-internal confidence scores. They are **not** normalized to the $[0, 1]$ interval and vary across scenes and lighting conditions.
- **Strict Policy:** The offline loader (`src/vggt/loader.py`) preserves raw floating-point confidence values verbatim. It does not apply naive normalization, hardcoded thresholds, or artificial truncation.

---

## 6. Execution Decoupling: Local CPU vs. Remote GPU

### A. Local Machine (CPU-Only)
- Local Windows laptop runs on CPU without CUDA.
- **Supported locally:**
  * Dataset subsampling & manifest generation (`src/data`)
  * COLMAP binary parsing & validation (`src/colmap`)
  * Loading and validating precomputed VGGT `.npz` and `.pt` outputs (`src/vggt/loader.py`)
  * Downstream camera-correspondence $\mathrm{Sim}(3)$ alignment, fusion, meshing, and evaluation.

### B. Historical Remote GPU / Google Colab Workflow
- **GPU-oriented execution paths:**
  * Running feed-forward neural inference with `VGGT.from_pretrained("facebook/VGGT-1B")` (`src/vggt/base.py:run_vggt_inference`).
  * Dense COLMAP PatchMatch MVS stereo fusion.
  * Secondary POCO neural implicit meshing.
- **Workflow:** Run VGGT inference on the GPU using the exact image manifests produced by `SubsetSampler`, save outputs as `.npz` / `.pt`, and ingest locally via `adapt_vggt_export`.

---

## 7. Serialized Export Package & Pipeline Adapter (Task 6B)

The adapter (`src/vggt/adapter.py:VGGTExportAdapter`) bridges GPU-generated inference exports into the downstream CPU pipeline:

```
Official VGGT Output (.npz / .pt on Colab / GPU cluster)
        ↓
VGGTExportAdapter.adapt_file(..., manifest=manifest)
        ↓
Standardized VGGTResult
        ↓
Camera Matcher / Sim(3) Alignment / Task 6A Validator
```

### Expected Serialized Export Format & Keys
A serialized export (`.npz` or `.pt`) must contain:

| Key | Type | Description |
| :--- | :--- | :--- |
| `pred_cameras` | `np.ndarray` / `torch.Tensor` `(S, 4, 4)` | OpenCV w2c extrinsics $[R_{\text{w2c}} \mid t_{\text{w2c}}]$ where $C = -R^\top t$ and $\det(R) = +1$. |
| `world_points` | `np.ndarray` / `torch.Tensor` `(S, H, W, 3)` | Dense 3D points in native VGGT world coordinates. |
| `world_points_conf` | `np.ndarray` / `torch.Tensor` `(S, H, W)` | Raw unnormalized model confidence scores. |
| `image_filenames` | `List[str]` / `np.ndarray` `(S,)` | Basenames of input views strictly matching the `ImageManifest`. |
| `intrinsics` *(optional)* | `np.ndarray` / `torch.Tensor` `(S, 3, 3)` | Camera intrinsic matrices. |
| `depth_maps` *(optional)* | `np.ndarray` / `torch.Tensor` `(S, H, W)` | Predicted dense metric depth maps. |
| `depth_conf` *(optional)* | `np.ndarray` / `torch.Tensor` `(S, H, W)` | Depth confidence maps. |

### Strict Manifest Ordering Enforcement
- The adapter strictly validates that the VGGT view sequence matches the experiment's `ImageManifest` (`100%`, `50%`, `25%` across seeds `42`, `123`, `2024`).
- Missing images, unexpected images, view count mismatches, or out-of-order sequences trigger explicit `ValueError` exceptions.

### Colab / Remote GPU Export Script Pattern
```python
# On Google Colab / Remote GPU:
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from src.vggt.adapter import create_vggt_export_package

model = VGGT.from_pretrained("facebook/VGGT-1B").eval().cuda()
# Load images strictly in the order specified by the experiment ImageManifest:
images = load_and_preprocess_images(ordered_manifest_paths).cuda()

with torch.no_grad():
    predictions = model(images)

create_vggt_export_package(
    pred_cameras=predictions["pred_cameras"][0].cpu().numpy(),
    world_points=predictions["world_points"][0].cpu().numpy(),
    world_points_conf=predictions["world_points_conf"][0].cpu().numpy(),
    image_filenames=manifest.selected_image_filenames,
    output_path="vggt_output_100pct_seed42.npz",
    depth_maps=predictions.get("depth", [None])[0],
)
```

### Methodological Boundary Notice

The initial implementation was validated using synthetic
and mock VGGT fixtures to establish mathematical correctness
and interface compatibility.

Subsequent experiments used real VGGT predictions from the
Gerrard Hall dataset.

Completed empirical experiments include:

- Real VGGT inference across 5, 10, 20, 30, 50, 75 and 100 images.
- CPU-only inference using float32 precision.
- Manifest-verified image ordering.
- Sim(3) camera alignment with COLMAP.
- Confidence-guided adaptive point-cloud fusion.
- RGB integration and geometric evaluation.
- Observation-track-restricted fusion.
- Poisson and POCO surface reconstruction.
- Statistical outlier removal.
- Point-supported surface refinement.
- Connected-component cleaning.

The final CPU50 hybrid demonstration mesh contains
67,101 vertices and 132,201 triangles.

Final measured results:

- Chamfer L1 distance: 0.140129555
- F-score at 0.08: 0.780141
- Surface support at 0.08: 0.998990
- Input coverage at 0.08: 0.978648
- Held-out recall at 0.08: 0.874157

### Evaluation Limitations

- COLMAP is a reference reconstruction, not independent ground truth.
- Distances are expressed in COLMAP coordinate units.
- VGGT confidence scores are not calibrated probabilities.
- Surface support does not represent absolute reconstruction accuracy.
- Experiments are based on one architectural scene.
- Final refinement parameters were selected empirically.
- The final mesh is not watertight.
- CPU100 inference, local prediction validation, alignment, fusion, surface reconstruction and final candidate evaluation are complete.
- Historical GPU export examples above are illustrative and are not
  the exact CPU benchmark implementation.


---

## 8. Verified HPC CPU Benchmark

The completed experiments used CPU-only VGGT inference
with float32 precision, resolution 518 x 518 and seed 42.

GPU availability was explicitly disabled during these
benchmark runs.

Seven image configurations were evaluated:

5, 10, 20, 30, 50, 75 and 100 images.

### Actual CPU Benchmark Export Format

The CPU benchmark export differs from the historical
homogeneous-matrix adapter format described above.

| Field | Shape | Data type |
|---|---|---|
| pred_cameras | (S, 3, 4) | float32 |
| world_points | (S, 518, 518, 3) | float32 |
| world_points_conf | (S, 518, 518) | float32 |
| image_filenames | (S,) | Unicode strings |
| intrinsics | (S, 3, 3) | float32 |
| depth_map | (S, 518, 518, 1) | float32 |
| depth_conf | (S, 518, 518) | float32 |
| rgb | (S, 518, 518, 3) | uint8 |
| original_coords | (S, 6) | float32 |
| camera_convention | Scalar | Unicode string |
| inference_resolution | Scalar | int64 |
| seed | Scalar | int64 |

Camera convention: w2c.

The historical adapter format uses homogeneous 4 x 4
camera matrices. The actual CPU benchmark exports use
3 x 4 world-to-camera extrinsic matrices.

These formats must not be treated as identical without
the appropriate representation conversion.

The historical GPU example is illustrative and is not
the exact executed CPU benchmark implementation.

### CPU100 Validation

- Input images: 100.
- Raw predictions: 26,832,400.
- Manifest ordering: verified.
- Finite geometric predictions: verified.
- Camera extrinsic dimensions: verified.
- Camera intrinsic dimensions: verified.
- RGB dimensions and data type: verified.
- NPZ SHA256 integrity: verified.
- Inference runtime: 2509.024 seconds.
- Reported HPC memory: 20.024567 GiB.

### Final Model Selection

CPU50 Hybrid D08 was selected among the two final
component-cleaned candidates.

| Metric | CPU50 | CPU100 |
|---|---:|---:|
| Chamfer L1 | 0.140130 | 0.157382 |
| F-score at 0.08 | 0.780141 | 0.721769 |
| Surface support | 0.998990 | 0.999230 |
| Input coverage | 0.978648 | 0.960272 |
| Held-out recall | 0.874157 | N/A |

CPU100 has zero unseen reference points, so held-out
recall is undefined rather than zero.

The CPU50 selection is specific to the compared
candidates and the Gerrard Hall dataset.

### Final Research Package

The consolidated research evidence is stored at:

outputs/final_research_v2/

The package contains 24 research tables, 54 figures,
both final reconstruction candidates and 137 verified
file entries.

The original research package is preserved separately.
