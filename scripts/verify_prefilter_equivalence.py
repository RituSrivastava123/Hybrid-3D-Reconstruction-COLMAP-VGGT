import sys
import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.alignment.sim3 import Sim3Transform
from src.fusion.point_cloud import PointCloud
from src.fusion.fusion_v1 import fuse_point_clouds_v1

source = ROOT / "outputs/vggt_gerrard_hall_30_real"
out = ROOT / "outputs/prefilter_equivalence_stride4"

assert not out.exists(), "Output directory already exists"

start = perf_counter()

print("===== FULL DENSITY P75 RGB FUSION =====")

with np.load(
    source / "vggt_output_real.npz",
    allow_pickle=False
) as data:

    conf = data["world_points_conf"][:, ::4, ::4].reshape(-1)
    xyz = data["world_points"][:, ::4, ::4, :].reshape(-1, 3)

    valid = (
        np.isfinite(conf)
        & np.isfinite(xyz).all(axis=1)
    )

    total_valid = int(valid.sum())

    cutoff = float(
        np.percentile(
            conf[valid].astype(np.float64), 75
        )
    )

    mask = valid & (conf >= cutoff)

    points = xyz[mask].astype(np.float64)

    selected_conf = conf[mask].astype(np.float64)

    del xyz

    rgb = data["rgb"][:, ::4, ::4, :].reshape(-1, 3)

    colors = rgb[mask].astype(np.float64) / 255.0

    del rgb, conf, mask, valid

gc.collect()

print("Valid full-density points:", total_valid)
print("Global P75 cutoff:", cutoff)
print("Preselected points:", len(points))

assert len(points) == len(colors) == len(selected_conf)
assert np.isfinite(points).all()

vggt = PointCloud(
    points=points,
    colors=colors,
    confidences=selected_conf,
    source_ids=np.ones(len(points), dtype=np.int32)
)

del points, colors, selected_conf
gc.collect()

baseline = o3d.io.read_point_cloud(
    str(
        ROOT / "outputs/fusion_rgb_integrated_stride4/"
        "baseline_colmap_rgb.ply"
    )
)

assert len(baseline.points) == 10028
assert baseline.has_colors()

colmap = PointCloud(
    points=np.asarray(baseline.points).copy(),
    colors=np.asarray(baseline.colors).copy(),
    confidences=np.full(len(baseline.points), 10.0),
    source_ids=np.zeros(
        len(baseline.points), dtype=np.int32
    )
)

a = json.loads(
    (source / "alignment_result.json").read_text()
)["transform"]

transform = Sim3Transform(
    scale=a["scale"],
    rotation=np.asarray(a["rotation"]),
    translation=np.asarray(a["translation"])
)

print("Running full-density adaptive fusion...", flush=True)

fused, report = fuse_point_clouds_v1(
    colmap_pcd=colmap,
    vggt_pcd=vggt,
    transform=transform,
    voxel_size=0.04,
    confidence_threshold=cutoff,
    confidence_percentile=None,
    spatial_gap_threshold=0.08,
    strategy="adaptive_gap_fill",
    support_confidence_multiplier=1.25
)

assert fused.num_points > 0
assert fused.has_colors
assert np.isfinite(fused.points).all()
assert np.isfinite(fused.colors).all()

out.mkdir(parents=True, exist_ok=False)

fused.save_ply(
    out / "fusion_v1_p75_rgb.ply"
)

report.save_json(
    out / "fusion_v1_p75_report.json"
)

summary = {
    "stride": 4,
    "total_valid_vggt_points": total_valid,
    "global_p75_cutoff": cutoff,
    "preselected_vggt_points": vggt.num_points,
    "final_fused_points": fused.num_points,
    "voxel_size": 0.04,
    "spatial_gap_threshold": 0.08,
    "support_confidence_multiplier": 1.25,
    "has_rgb": bool(fused.has_colors),
    "runtime_seconds": perf_counter() - start,
    "prefiltering": True
}

(out / "full_density_summary.json").write_text(
    json.dumps(summary, indent=2)
)

for key, value in summary.items():
    print(key, ":", value)

print("\nFULL DENSITY P75 RGB FUSION: COMPLETED")
print("Saved:", out)
