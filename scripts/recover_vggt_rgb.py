import json
from pathlib import Path

import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parent.parent

source = ROOT / "outputs/vggt_gerrard_hall_30_real"

baseline = (
    ROOT / "outputs/fusion_real_stride4/"
    "baseline_vggt_aligned.ply"
)

out = ROOT / "outputs/rgb_reconstruction_stride4"

assert not out.exists(), "Output directory already exists"

STRIDE = 4

print("===== RGB POINT CLOUD RECOVERY =====")

with np.load(
    source / "vggt_output_real.npz",
    allow_pickle=False
) as data:

    xyz = data["world_points"]
    rgb = data["rgb"]
    conf = data["world_points_conf"]

    assert xyz.shape == rgb.shape
    assert conf.shape == xyz.shape[:3]
    assert rgb.dtype == np.uint8

    points = xyz[:, ::STRIDE, ::STRIDE, :].reshape(
        -1, 3
    ).astype(np.float64)

    colors = rgb[:, ::STRIDE, ::STRIDE, :].reshape(
        -1, 3
    ).astype(np.float64) / 255.0

    confidence = conf[:, ::STRIDE, ::STRIDE].reshape(
        -1
    ).astype(np.float64)

valid = (
    np.isfinite(points).all(axis=1)
    & np.isfinite(confidence)
)

points = points[valid]
colors = colors[valid]
confidence = confidence[valid]

assert len(points) == 507000
assert len(points) == len(colors) == len(confidence)

print("Sampled points:", len(points))
print("Sampled RGB:", colors.shape)

alignment = json.loads(
    (source / "alignment_result.json").read_text()
)["transform"]

scale = float(alignment["scale"])

rotation = np.asarray(
    alignment["rotation"], dtype=np.float64
)

translation = np.asarray(
    alignment["translation"], dtype=np.float64
)

aligned = scale * (points @ rotation.T) + translation

assert np.isfinite(aligned).all()

print("Sim3 scale:", scale)

reference = o3d.io.read_point_cloud(str(baseline))
reference_points = np.asarray(reference.points)

assert aligned.shape == reference_points.shape

errors = np.linalg.norm(
    aligned - reference_points, axis=1
)

rmse = float(np.sqrt(np.mean(errors ** 2)))
max_error = float(errors.max())

print("Alignment verification RMSE:", rmse)
print("Maximum coordinate difference:", max_error)

assert max_error < 1e-4, (
    "Coordinate mismatch: stop RGB recovery"
)

print("XYZ CORRESPONDENCE: VERIFIED")

out.mkdir(parents=True, exist_ok=False)

def save_cloud(name, mask):

    cloud = o3d.geometry.PointCloud()

    cloud.points = o3d.utility.Vector3dVector(
        aligned[mask]
    )

    cloud.colors = o3d.utility.Vector3dVector(
        colors[mask]
    )

    path = out / f"{name}.ply"

    assert o3d.io.write_point_cloud(
        str(path), cloud
    )

    print(
        name,
        "| Points:", len(cloud.points),
        "| RGB:", cloud.has_colors()
    )

save_cloud(
    "vggt_aligned_rgb_all",
    np.ones(len(aligned), dtype=bool)
)

thresholds = {}

for percentile in [50, 75, 90]:

    cutoff = float(
        np.percentile(confidence, percentile)
    )

    mask = confidence >= cutoff

    save_cloud(
        f"vggt_aligned_rgb_p{percentile}",
        mask
    )

    thresholds[f"p{percentile}"] = {
        "cutoff": cutoff,
        "points": int(mask.sum())
    }

np.savez_compressed(
    out / "aligned_rgb_attributes.npz",
    points=aligned,
    rgb=colors,
    confidence=confidence
)

report = {
    "total_points": len(aligned),
    "stride": STRIDE,
    "scale": scale,
    "coordinate_rmse": rmse,
    "max_coordinate_difference": max_error,
    "rgb_min": float(colors.min()),
    "rgb_max": float(colors.max()),
    "thresholds": thresholds,
    "coordinate_validation": "passed"
}

(out / "rgb_recovery_report.json").write_text(
    json.dumps(report, indent=2)
)

print("\nRGB POINT CLOUD RECOVERY: COMPLETED")
print("Saved:", out)
