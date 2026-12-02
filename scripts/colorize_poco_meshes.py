import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent

rgb_source = ROOT / "outputs/rgb_reconstruction_stride4"
mesh_source = ROOT / "outputs/mesh_cleaning_p75_stride4"
out = ROOT / "outputs/colored_meshes_stride4"

assert not out.exists(), "Output directory already exists"

K = 5
MAX_DISTANCE = 0.15

with np.load(
    rgb_source / "aligned_rgb_attributes.npz",
    allow_pickle=False
) as data:

    points = data["points"]
    colors = data["rgb"]
    confidence = data["confidence"]

assert points.shape == colors.shape
assert len(points) == len(confidence)
assert np.isfinite(points).all()
assert np.isfinite(colors).all()
assert np.isfinite(confidence).all()
assert colors.min() >= 0
assert colors.max() <= 1

cutoff = float(np.percentile(confidence, 75))

mask = confidence >= cutoff

points = points[mask]
colors = colors[mask]
confidence = confidence[mask]

tree = cKDTree(points)

print("===== MESH RGB COLOR TRANSFER =====")
print("Color source points:", len(points))
print("Confidence cutoff:", cutoff)
print("Neighbors:", K)
print("Maximum distance:", MAX_DISTANCE)

out.mkdir(parents=True, exist_ok=False)

results = []

for method in ["original", "c01", "lcc"]:

    path = mesh_source / f"p75_poco_{method}.ply"

    assert path.is_file()

    mesh = o3d.io.read_triangle_mesh(str(path))

    vertices = np.asarray(mesh.vertices).copy()
    triangles = np.asarray(mesh.triangles).copy()

    assert len(vertices) > 0
    assert len(triangles) > 0

    distances, indices = tree.query(
        vertices, k=K, workers=2
    )

    valid = distances <= MAX_DISTANCE

    weights = np.where(
        valid,
        confidence[indices] /
        np.maximum(distances, 1e-6),
        0.0
    )

    weight_sum = weights.sum(axis=1)

    supported = weight_sum > 0

    vertex_colors = np.full(
        (len(vertices), 3),
        0.65,
        dtype=np.float64
    )

    vertex_colors[supported] = (
        (
            colors[indices[supported]]
            * weights[supported, :, None]
        ).sum(axis=1)
        / weight_sum[supported, None]
    )

    vertex_colors = np.clip(
        vertex_colors, 0.0, 1.0
    )

    mesh.vertex_colors = (
        o3d.utility.Vector3dVector(vertex_colors)
    )

    mesh.compute_vertex_normals()

    assert mesh.has_vertex_colors()

    assert np.array_equal(
        vertices, np.asarray(mesh.vertices)
    )

    assert np.array_equal(
        triangles, np.asarray(mesh.triangles)
    )

    output_path = out / f"p75_poco_{method}_rgb.ply"

    assert o3d.io.write_triangle_mesh(
        str(output_path), mesh
    )

    result = {
        "method": method,
        "vertices": len(vertices),
        "triangles": len(triangles),
        "colored_vertices": int(supported.sum()),
        "unsupported_vertices": int((~supported).sum()),
        "color_coverage_pct": float(
            100 * supported.mean()
        ),
        "mean_nearest_distance": float(
            distances[:, 0].mean()
        ),
        "p95_nearest_distance": float(
            np.percentile(distances[:, 0], 95)
        ),
        "geometry_unchanged": True
    }

    results.append(result)

    print(f"\n===== {method.upper()} =====")

    for key, value in result.items():
        print(key, ":", value)

    print("Saved:", output_path.name)

report = {
    "source": "aligned VGGT P75 RGB",
    "confidence_cutoff": cutoff,
    "neighbors": K,
    "maximum_distance": MAX_DISTANCE,
    "distance_units": "COLMAP coordinate units",
    "color_method": "confidence_distance_weighted_knn",
    "unsupported_color": [0.65, 0.65, 0.65],
    "results": results
}

(out / "color_transfer_report.json").write_text(
    json.dumps(report, indent=2)
)

print("\nMESH RGB COLOR TRANSFER: COMPLETED")
print("Saved:", out)
