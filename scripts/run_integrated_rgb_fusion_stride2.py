import json
from pathlib import Path
import sys

repo_root = Path(__file__).resolve().parent.parent

if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))


import numpy as np

from src.vggt.adapter import VGGTExportAdapter
from src.data.sampler import ImageManifest
from src.alignment.sim3 import Sim3Transform
from src.colmap.bin_reader import read_colmap_reconstruction
from src.fusion.point_cloud import PointCloud
from src.fusion.fusion_v0 import fuse_point_clouds_v0
from src.fusion.fusion_v1 import fuse_point_clouds_v1

ROOT = Path(__file__).resolve().parent.parent

source = ROOT / "outputs/vggt_gerrard_hall_30_real"
out = ROOT / "outputs/fusion_rgb_integrated_stride2"

assert not out.exists(), "Output directory already exists"

print("===== HIGHER DENSITY RGB FUSION STRIDE 2 =====")

manifest = ImageManifest.from_json(
    source / "manifest.json"
)

result = VGGTExportAdapter.adapt_file(
    source / "vggt_output_real.npz",
    manifest=manifest
)

vggt = PointCloud.from_vggt(
    result,
    subsample_stride=2
)

assert vggt.has_colors
assert vggt.num_points == 2012430

recon = read_colmap_reconstruction(
    ROOT / "outputs/colmap_prototype_100pct/sparse/0"
)

colmap = PointCloud.from_colmap(recon)

assert colmap.has_colors
assert colmap.num_points == 10028

a = json.loads(
    (source / "alignment_result.json").read_text()
)["transform"]

transform = Sim3Transform(
    scale=a["scale"],
    rotation=np.asarray(a["rotation"]),
    translation=np.asarray(a["translation"])
)

aligned = vggt.transform(transform)

np.testing.assert_array_equal(
    aligned.colors, vggt.colors
)

print("COLMAP RGB:", colmap.has_colors)
print("VGGT RGB:", vggt.has_colors)
print("Sim3 RGB preservation: PASSED")

print("\nRunning Fusion V0...", flush=True)

v0, report0 = fuse_point_clouds_v0(
    colmap_pcd=colmap,
    vggt_pcd=vggt,
    transform=transform,
    voxel_size=0.04,
    priority="colmap"
)

print("\nRunning Fusion V1 P75...", flush=True)

v1, report1 = fuse_point_clouds_v1(
    colmap_pcd=colmap,
    vggt_pcd=vggt,
    transform=transform,
    voxel_size=0.04,
    confidence_percentile=75.0,
    spatial_gap_threshold=0.08,
    strategy="adaptive_gap_fill"
)

assert v0.num_points > 0
assert v1.num_points > 0

clouds = {
    "baseline_colmap_rgb": colmap,
    "baseline_vggt_rgb": aligned,
    "fusion_v0_rgb": v0,
    "fusion_v1_p75_rgb": v1
}

out.mkdir(parents=True, exist_ok=False)

summary = []

for name, cloud in clouds.items():

    assert cloud.has_colors
    assert np.isfinite(cloud.colors).all()
    assert cloud.colors.min() >= 0
    assert cloud.colors.max() <= 1

    cloud.save_ply(out / f"{name}.ply")

    item = {
        "method": name,
        "points": cloud.num_points,
        "has_rgb": bool(cloud.has_colors),
        "rgb_min": float(cloud.colors.min()),
        "rgb_max": float(cloud.colors.max())
    }

    summary.append(item)

    print(
        name,
        "| Points:", cloud.num_points,
        "| RGB: PASSED"
    )

report0.save_json(out / "fusion_v0_report.json")
report1.save_json(out / "fusion_v1_p75_report.json")

(out / "rgb_fusion_summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\nAUTOMATIC RGB FUSION: COMPLETED")
print("Saved:", out)
