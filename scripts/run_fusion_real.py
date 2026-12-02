import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.alignment.sim3 import Sim3Transform
from src.data.sampler import ImageManifest
from src.fusion.pipeline import run_fusion_pipeline

real_dir = ROOT / "outputs/vggt_gerrard_hall_30_real"
output_dir = ROOT / "outputs/fusion_real_stride4"

alignment = json.loads(
    (real_dir / "alignment_result.json").read_text()
)

params = alignment["transform"]

transform = Sim3Transform(
    scale=params["scale"],
    rotation=np.asarray(params["rotation"]),
    translation=np.asarray(params["translation"]),
)

manifest = ImageManifest.from_json(
    real_dir / "manifest.json"
)

assert np.isfinite(transform.homogeneous_matrix).all()
assert np.allclose(
    transform.rotation.T @ transform.rotation,
    np.eye(3),
    atol=1e-6
)
assert np.isclose(np.linalg.det(transform.rotation), 1.0)

config = {
    "experiment": "real_gerrard_hall_stride4_pilot",
    "voxel_size": 0.04,
    "confidence_percentile": 25.0,
    "spatial_gap_threshold": 0.08,
    "vggt_subsample_stride": 4,
    "estimate_normals": True,
    "alignment": params,
}

print("===== REAL FUSION EXPERIMENT =====", flush=True)
print("Scale:", transform.scale, flush=True)
print("Spatial stride: 4", flush=True)
print("Voxel size: 0.04", flush=True)
print("Confidence percentile: 25", flush=True)
print("Gap threshold: 0.08", flush=True)

output_dir.mkdir(parents=True, exist_ok=False)

(output_dir / "experiment_config.json").write_text(
    json.dumps(config, indent=2)
)

start = time.perf_counter()

v0, v1, artifacts = run_fusion_pipeline(
    colmap_source=ROOT / "outputs/colmap_prototype_100pct/sparse/0",
    vggt_source=real_dir / "vggt_output_real.npz",
    output_dir=output_dir,
    manifest=manifest,
    sim3_transform=transform,
    voxel_size=0.04,
    confidence_percentile=25.0,
    spatial_gap_threshold=0.08,
    estimate_normals=True,
    vggt_subsample_stride=4,
)

elapsed = time.perf_counter() - start

print("Fusion V0 points:", v0.num_points)
print("Fusion V1 points:", v1.num_points)
print("Runtime seconds:", elapsed)
print("Output directory:", output_dir)
print("REAL FUSION EXPERIMENT: COMPLETED")
