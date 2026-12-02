import json
import time
from pathlib import Path

import numpy as np
import open3d as o3d

ROOT = Path(__file__).resolve().parent.parent

pilot = ROOT / "outputs/fusion_real_stride4"
ablation = ROOT / "outputs/confidence_ablation_stride4"
out = ROOT / "outputs/poisson_meshes_stride4"

files = {
    "colmap": pilot / "baseline_colmap.ply",
    "vggt": pilot / "baseline_vggt_aligned.ply",
    "fusion_v0": pilot / "fused_v0_spatial_union.ply",
    "fusion_v1_p25": ablation / "fusion_v1_p25.ply",
    "fusion_v1_p50": ablation / "fusion_v1_p50.ply",
    "fusion_v1_p75": ablation / "fusion_v1_p75.ply",
    "fusion_v1_p90": ablation / "fusion_v1_p90.ply",
}

out.mkdir(parents=True, exist_ok=False)

results = []

for name, path in files.items():

    print(f"\n===== POISSON: {name} =====", flush=True)

    pcd = o3d.io.read_point_cloud(str(path))
    points = np.asarray(pcd.points)

    if len(points) < 30:
        raise ValueError(f"Insufficient points: {name}")

    if not np.isfinite(points).all():
        raise ValueError(f"Invalid points: {name}")

    print("Input points:", len(points), flush=True)

    start = time.perf_counter()

    print("Estimating normals...", flush=True)

    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=0.10,
            max_nn=30
        )
    )

    pcd.orient_normals_consistent_tangent_plane(30)
    pcd.normalize_normals()

    normals = np.asarray(pcd.normals)

    if not np.isfinite(normals).all():
        raise ValueError(f"Invalid normals: {name}")

    normal_time = time.perf_counter() - start

    print("Running Poisson reconstruction...", flush=True)

    mesh_start = time.perf_counter()

    mesh, densities = (
        o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
            pcd,
            depth=8,
            scale=1.1,
            linear_fit=False,
            n_threads=4
        )
    )

    raw_vertices = len(mesh.vertices)
    raw_triangles = len(mesh.triangles)

    densities = np.asarray(densities)
    density_cutoff = float(np.quantile(densities, 0.01))

    mesh.remove_vertices_by_mask(
        densities < density_cutoff
    )

    mesh = mesh.crop(
        pcd.get_axis_aligned_bounding_box()
    )

    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()

    mesh_time = time.perf_counter() - mesh_start

    if len(mesh.triangles) == 0:
        raise ValueError(f"Empty mesh: {name}")

    mesh_path = out / f"{name}_poisson.ply"

    if not o3d.io.write_triangle_mesh(
        str(mesh_path), mesh
    ):
        raise RuntimeError(f"Mesh export failed: {name}")

    result = {
        "method": name,
        "input_points": len(points),
        "poisson_depth": 8,
        "normal_radius": 0.10,
        "normal_max_nn": 30,
        "normal_orientation_k": 30,
        "density_trim_quantile": 0.01,
        "density_cutoff": density_cutoff,
        "raw_vertices": raw_vertices,
        "raw_triangles": raw_triangles,
        "final_vertices": len(mesh.vertices),
        "final_triangles": len(mesh.triangles),
        "surface_area": float(mesh.get_surface_area()),
        "watertight": bool(mesh.is_watertight()),
        "normal_runtime_seconds": normal_time,
        "mesh_runtime_seconds": mesh_time,
        "total_runtime_seconds": time.perf_counter() - start,
    }

    results.append(result)

    (out / f"{name}_report.json").write_text(
        json.dumps(result, indent=2)
    )

    print("Final vertices:", result["final_vertices"])
    print("Final triangles:", result["final_triangles"])
    print("Watertight:", result["watertight"])
    print("Runtime:", result["total_runtime_seconds"])
    print("Saved:", mesh_path)

(out / "poisson_summary.json").write_text(
    json.dumps(results, indent=2)
)

print("\nPOISSON RECONSTRUCTION: COMPLETED")
