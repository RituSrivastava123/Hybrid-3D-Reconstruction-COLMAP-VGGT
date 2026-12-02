import json
import csv
from pathlib import Path

import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parent.parent

source = (
    ROOT / "outputs/poco_meshes_stride4/"
    "fusion_v1_p75_poco_res256.ply"
)

out = ROOT / "outputs/mesh_cleaning_p75_stride4"

assert source.is_file()
assert not out.exists(), "Output directory already exists"

mesh = o3d.io.read_triangle_mesh(str(source))

assert len(mesh.vertices) > 0
assert len(mesh.triangles) > 0

labels, counts, areas = mesh.cluster_connected_triangles()

labels = np.asarray(labels)
counts = np.asarray(counts)
areas = np.asarray(areas)

total_area = float(areas.sum())

assert total_area > 0

out.mkdir(parents=True, exist_ok=False)

experiments = {
    "original": np.ones(len(counts), dtype=bool),
    "c01": areas >= total_area * 0.001,
    "c05": areas >= total_area * 0.005,
    "c10": areas >= total_area * 0.01,
    "lcc": np.arange(len(counts)) == areas.argmax()
}

results = []

print("===== CONTROLLED MESH CLEANING =====")
print("Original vertices:", len(mesh.vertices))
print("Original triangles:", len(mesh.triangles))
print("Original components:", len(counts))
print("Original surface area:", total_area)

for name, keep in experiments.items():

    cleaned = o3d.geometry.TriangleMesh(mesh)

    remove_mask = ~keep[labels]

    cleaned.remove_triangles_by_mask(remove_mask)
    cleaned.remove_unreferenced_vertices()
    cleaned.compute_vertex_normals()

    assert len(cleaned.triangles) > 0

    _, new_counts, new_areas = (
        cleaned.cluster_connected_triangles()
    )

    new_counts = np.asarray(new_counts)
    new_areas = np.asarray(new_areas)

    path = out / f"p75_poco_{name}.ply"

    assert o3d.io.write_triangle_mesh(
        str(path), cleaned
    )

    result = {
        "experiment": name,
        "vertices": len(cleaned.vertices),
        "triangles": len(cleaned.triangles),
        "connected_components": len(new_counts),
        "largest_component_percentage": float(
            100 * new_counts.max() /
            len(cleaned.triangles)
        ),
        "surface_area": float(
            cleaned.get_surface_area()
        ),
        "surface_area_retained_pct": float(
            100 * cleaned.get_surface_area() /
            total_area
        ),
        "triangles_removed_pct": float(
            100 * (
                1 - len(cleaned.triangles) /
                len(mesh.triangles)
            )
        )
    }

    results.append(result)

    print(f"\n===== {name.upper()} =====")

    for key, value in result.items():
        print(key, ":", value)

with (out / "cleaning_summary.json").open("w") as f:
    json.dump(results, f, indent=2)

with (out / "cleaning_summary.csv").open(
    "w", newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)

print("\nMESH CLEANING EXPERIMENT: COMPLETED")
print("Saved:", out)
