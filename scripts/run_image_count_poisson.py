
"""Comparative Poisson surface reconstruction across image counts."""

import gc
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import open3d as o3d


ROOT = Path(__file__).resolve().parent.parent

RESTRICTED = ROOT / "outputs/restricted_input_fusion"

GEOMETRY = ROOT / "outputs/vggt_image_count_geometry"

OUTPUT = ROOT / "outputs/image_count_poisson"

COUNTS = [30, 50, 75]

DEPTH = 8
NORMAL_RADIUS = 0.1
NORMAL_MAX_NN = 30
ORIENTATION_K = 30
TRIM_QUANTILE = 0.01
THREADS = 4


def reconstruct(n, method, path):

    start = perf_counter()

    assert path.is_file()

    folder = OUTPUT / f"cpu{n}" / method
    folder.mkdir(parents=True, exist_ok=False)

    cloud = o3d.io.read_point_cloud(str(path))

    assert len(cloud.points) > ORIENTATION_K
    assert cloud.has_colors()

    assert np.isfinite(
        np.asarray(cloud.points)
    ).all()

    print(
        "Input points:",
        len(cloud.points),
        flush=True
    )

    normal_start = perf_counter()

    cloud.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=NORMAL_RADIUS,
            max_nn=NORMAL_MAX_NN
        )
    )

    cloud.orient_normals_consistent_tangent_plane(
        ORIENTATION_K
    )

    assert cloud.has_normals()

    normals = np.asarray(cloud.normals)

    assert np.isfinite(normals).all()

    normal_runtime = perf_counter() - normal_start

    print(
        "Normals completed",
        flush=True
    )

    mesh_start = perf_counter()

    mesh, densities = (
        o3d.geometry.TriangleMesh
        .create_from_point_cloud_poisson(
            cloud,
            depth=DEPTH,
            n_threads=THREADS
        )
    )

    raw_vertices = len(mesh.vertices)
    raw_triangles = len(mesh.triangles)

    densities = np.asarray(densities)

    assert len(densities) == raw_vertices
    assert np.isfinite(densities).all()

    cutoff = float(
        np.quantile(densities, TRIM_QUANTILE)
    )

    mesh.remove_vertices_by_mask(
        densities < cutoff
    )

    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()

    mesh.compute_vertex_normals()

    assert len(mesh.vertices) > 0
    assert len(mesh.triangles) > 0

    assert np.isfinite(
        np.asarray(mesh.vertices)
    ).all()

    assert mesh.has_vertex_colors()

    assert np.isfinite(
        np.asarray(mesh.vertex_colors)
    ).all()

    _, counts, _ = (
        mesh.cluster_connected_triangles()
    )

    counts = np.asarray(counts)

    mesh_runtime = perf_counter() - mesh_start

    output_path = folder / "poisson_rgb.ply"

    assert o3d.io.write_triangle_mesh(
        str(output_path),
        mesh
    )

    report = {
        "image_count": n,
        "method": method,
        "input_points": len(cloud.points),
        "poisson_depth": DEPTH,
        "normal_radius": NORMAL_RADIUS,
        "normal_max_nn": NORMAL_MAX_NN,
        "normal_orientation_k": ORIENTATION_K,
        "density_trim_quantile": TRIM_QUANTILE,
        "density_cutoff": cutoff,
        "raw_vertices": raw_vertices,
        "raw_triangles": raw_triangles,
        "final_vertices": len(mesh.vertices),
        "final_triangles": len(mesh.triangles),
        "surface_area": float(
            mesh.get_surface_area()
        ),
        "connected_components": len(counts),
        "largest_component_percentage": float(
            100 * counts.max() / len(mesh.triangles)
        ),
        "has_vertex_colors": bool(
            mesh.has_vertex_colors()
        ),
        "normal_runtime_seconds": normal_runtime,
        "mesh_runtime_seconds": mesh_runtime,
        "total_runtime_seconds": perf_counter() - start,
        "threads": THREADS,
        "mesh_path": str(
            output_path.relative_to(ROOT)
        ),
    }

    (folder / "mesh_report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    print("Vertices:", report["final_vertices"])
    print("Triangles:", report["final_triangles"])
    print("Components:", report["connected_components"])
    print("RGB:", report["has_vertex_colors"])
    print("Runtime:", report["total_runtime_seconds"])

    del mesh, cloud, densities
    gc.collect()

    return report


def main():

    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

    OUTPUT.mkdir(parents=True)

    rows = []

    for n in COUNTS:

        inputs = {
            "Restricted_COLMAP":
                RESTRICTED / f"cpu{n}"
                / "restricted_colmap_rgb.ply",

            "VGGT_only":
                GEOMETRY / f"cpu{n}"
                / "vggt_only_p75_rgb.ply",

            "Restricted_Hybrid":
                RESTRICTED / f"cpu{n}"
                / "restricted_hybrid_rgb.ply",
        }

        for method, path in inputs.items():

            print(
                f"\n===== CPU{n} {method} =====",
                flush=True
            )

            report = reconstruct(
                n, method, path
            )

            rows.append(report)

            pd.DataFrame(rows).to_csv(
                OUTPUT / "poisson_mesh_metrics.csv",
                index=False
            )

            print(
                "MESH COMPLETED",
                flush=True
            )

    assert len(rows) == 9

    df = pd.DataFrame(rows)

    print("\n===== FINAL MESH RESULTS =====")

    print(df[[
        "image_count",
        "method",
        "input_points",
        "final_vertices",
        "final_triangles",
        "connected_components",
        "largest_component_percentage",
    ]].to_string(index=False))

    print("\nIMAGE COUNT POISSON: COMPLETED")
    print("Saved:", OUTPUT)


if __name__ == "__main__":
    main()
