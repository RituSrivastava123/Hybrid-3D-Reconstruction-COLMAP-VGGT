import json
from pathlib import Path
from time import perf_counter

import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parent.parent

source = (
    ROOT / "outputs/fusion_rgb_full_density_p75/"
    "fusion_v1_p75_rgb.ply"
)

out = ROOT / "outputs/poisson_meshes_stride1"

assert source.is_file()
assert not out.exists(), "Output directory already exists"

start = perf_counter()

cloud = o3d.io.read_point_cloud(str(source))

assert len(cloud.points) == 40957
assert cloud.has_colors()
assert np.isfinite(np.asarray(cloud.points)).all()

print("===== FULL-DENSITY P75 POISSON =====")
print("Input points:", len(cloud.points))
print("RGB:", cloud.has_colors())

print("Estimating normals...", flush=True)

cloud.estimate_normals(
    search_param=o3d.geometry.KDTreeSearchParamHybrid(
        radius=0.1,
        max_nn=30
    )
)

cloud.orient_normals_consistent_tangent_plane(30)

normal_runtime = perf_counter() - start

print("Running Poisson reconstruction...", flush=True)

mesh_start = perf_counter()

mesh, densities = (
    o3d.geometry.TriangleMesh
    .create_from_point_cloud_poisson(
        cloud,
        depth=8
    )
)

densities = np.asarray(densities)

raw_vertices = len(mesh.vertices)
raw_triangles = len(mesh.triangles)

density_cutoff = float(
    np.quantile(densities, 0.01)
)

mesh.remove_vertices_by_mask(
    densities < density_cutoff
)

mesh.remove_unreferenced_vertices()
mesh.compute_vertex_normals()

assert len(mesh.vertices) > 0
assert len(mesh.triangles) > 0
assert np.isfinite(np.asarray(mesh.vertices)).all()

labels, counts, areas = (
    mesh.cluster_connected_triangles()
)

counts = np.asarray(counts)

mesh_runtime = perf_counter() - mesh_start

out.mkdir(parents=True, exist_ok=False)

path = out / "fusion_v1_p75_poisson.ply"

assert o3d.io.write_triangle_mesh(
    str(path), mesh
)

report = {
    "stride": 1,
    "method": "fusion_v1_p75",
    "input_points": len(cloud.points),
    "poisson_depth": 8,
    "normal_radius": 0.1,
    "normal_max_nn": 30,
    "normal_orientation_k": 30,
    "density_trim_quantile": 0.01,
    "density_cutoff": density_cutoff,
    "raw_vertices": raw_vertices,
    "raw_triangles": raw_triangles,
    "final_vertices": len(mesh.vertices),
    "final_triangles": len(mesh.triangles),
    "surface_area": float(mesh.get_surface_area()),
    "connected_components": len(counts),
    "largest_component_percentage": float(
        100 * counts.max() / len(mesh.triangles)
    ),
    "has_vertex_colors": bool(
        mesh.has_vertex_colors()
    ),
    "normal_runtime_seconds": normal_runtime,
    "mesh_runtime_seconds": mesh_runtime,
    "total_runtime_seconds": perf_counter() - start
}

(out / "fusion_v1_p75_report.json").write_text(
    json.dumps(report, indent=2)
)

for key, value in report.items():
    print(key, ":", value)

print("\nFULL-DENSITY POISSON RECONSTRUCTION: COMPLETED")
print("Saved:", path)
