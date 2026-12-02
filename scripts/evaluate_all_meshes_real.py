import csv
import json
import time
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent

pilot = ROOT / "outputs/fusion_real_stride4"
ablation = ROOT / "outputs/confidence_ablation_stride4"
poisson = ROOT / "outputs/poisson_meshes_stride4"
poco = ROOT / "outputs/poco_meshes_stride4"

out = ROOT / "outputs/complete_mesh_evaluation_stride4"

inputs = {
    "colmap": pilot / "baseline_colmap.ply",
    "vggt": pilot / "baseline_vggt_aligned.ply",
    "fusion_v0": pilot / "fused_v0_spatial_union.ply",
    "fusion_v1_p25": ablation / "fusion_v1_p25.ply",
    "fusion_v1_p50": ablation / "fusion_v1_p50.ply",
    "fusion_v1_p75": ablation / "fusion_v1_p75.ply",
    "fusion_v1_p90": ablation / "fusion_v1_p90.ply"
}

SAMPLES = 100000
SEED = 42
THRESHOLDS = [0.04, 0.08, 0.10, 0.20]

geometry_results = []
topology_results = []

def load_points(path):
    assert path.is_file(), f"Missing: {path}"

    cloud = o3d.io.read_point_cloud(str(path))
    points = np.asarray(cloud.points).copy()

    assert len(points) > 0
    assert np.isfinite(points).all()

    return points

references = {
    name: load_points(path)
    for name, path in inputs.items()
}

reference_trees = {
    name: cKDTree(points)
    for name, points in references.items()
}

for method in inputs:

    for algorithm in ["Poisson", "POCO"]:

        start = time.perf_counter()

        if algorithm == "Poisson":
            path = poisson / f"{method}_poisson.ply"
        else:
            path = poco / f"{method}_poco_res256.ply"

        assert path.is_file(), f"Missing: {path}"

        print(f"\n===== {method} | {algorithm} =====", flush=True)

        mesh = o3d.io.read_triangle_mesh(str(path))

        vertices = np.asarray(mesh.vertices)
        triangles = np.asarray(mesh.triangles)

        assert len(vertices) > 0
        assert len(triangles) > 0
        assert np.isfinite(vertices).all()

        labels, counts, areas = mesh.cluster_connected_triangles()
        counts = np.asarray(counts)
        areas = np.asarray(areas)

        topology = {
            "method": method,
            "algorithm": algorithm,
            "input_points": len(references[method]),
            "vertices": len(vertices),
            "triangles": len(triangles),
            "connected_components": len(counts),
            "largest_component_triangles": int(counts.max()),
            "largest_component_percentage": float(
                100 * counts.max() / len(triangles)
            ),
            "largest_component_area_percentage": float(
                100 * areas.max() / areas.sum()
            ),
            "surface_area": float(mesh.get_surface_area()),
            "watertight": bool(mesh.is_watertight()),
            "edge_manifold_allow_boundary": bool(
                mesh.is_edge_manifold(
                    allow_boundary_edges=True
                )
            ),
            "vertex_manifold": bool(mesh.is_vertex_manifold()),
            "bbox_min": mesh.get_min_bound().tolist(),
            "bbox_max": mesh.get_max_bound().tolist()
        }

        topology_results.append(topology)

        o3d.utility.random.seed(SEED)

        sampled = mesh.sample_points_uniformly(
            number_of_points=SAMPLES
        )

        points = np.asarray(sampled.points)

        assert np.isfinite(points).all()

        mesh_tree = cKDTree(points)

        ref_configs = {
            "COLMAP": "colmap",
            "Fusion_P75": "fusion_v1_p75",
            "Own_Input": method
        }

        for ref_name, ref_key in ref_configs.items():

            ref = references[ref_key]
            ref_tree = reference_trees[ref_key]

            forward, _ = ref_tree.query(
                points, k=1, workers=2
            )

            backward, _ = mesh_tree.query(
                ref, k=1, workers=2
            )

            result = {
                "method": method,
                "algorithm": algorithm,
                "reference": ref_name,
                "reference_source": ref_key,
                "sampled_points": len(points),
                "reference_points": len(ref),
                "mesh_to_reference_mean": float(forward.mean()),
                "reference_to_mesh_mean": float(backward.mean()),
                "rmse": float(np.sqrt(np.mean(forward**2))),
                "reverse_rmse": float(
                    np.sqrt(np.mean(backward**2))
                ),
                "chamfer_l1": float(
                    forward.mean() + backward.mean()
                ),
                "forward_p95": float(np.percentile(forward, 95)),
                "backward_p95": float(np.percentile(backward, 95))
            }

            for threshold in THRESHOLDS:

                precision = float(
                    np.mean(forward <= threshold)
                )

                recall = float(
                    np.mean(backward <= threshold)
                )

                fscore = (
                    2 * precision * recall /
                    (precision + recall)
                    if precision + recall > 0 else 0.0
                )

                tag = str(threshold).replace(".", "_")

                result[f"precision_{tag}"] = precision
                result[f"recall_{tag}"] = recall
                result[f"fscore_{tag}"] = fscore

            geometry_results.append(result)

            print(
                f"{ref_name:12s} | "
                f"Chamfer: {result['chamfer_l1']:.6f} | "
                f"RMSE: {result['rmse']:.6f} | "
                f"F-score@0.08: {result['fscore_0_08']:.4f}",
                flush=True
            )

        print("Vertices:", topology["vertices"])
        print("Triangles:", topology["triangles"])
        print("Components:", topology["connected_components"])
        print("Largest component %:",
              round(topology["largest_component_percentage"], 2))
        print("Watertight:", topology["watertight"])
        print("Evaluation time:",
              round(time.perf_counter() - start, 2), "seconds")

assert len(topology_results) == 14
assert len(geometry_results) == 42

out.mkdir(parents=True, exist_ok=False)

for name, results in [
    ("geometry_metrics", geometry_results),
    ("topology_metrics", topology_results)
]:

    with (out / f"{name}.json").open("w") as f:
        json.dump(results, f, indent=2)

    with (out / f"{name}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(results[0].keys())
        )
        writer.writeheader()
        writer.writerows(results)

metadata = {
    "mesh_count": 14,
    "geometry_comparisons": 42,
    "samples_per_mesh": SAMPLES,
    "random_seed": SEED,
    "thresholds": THRESHOLDS,
    "sampling": "uniform_surface_sampling",
    "distance_units": "COLMAP coordinate units",
    "independent_ground_truth": False,
    "evaluation_type": "reference_consistency_proxy",
    "vggt_stride": 4,
    "poisson_depth": 8,
    "poco_resolution": 256
}

(out / "evaluation_config.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\n===== COMPLETE MESH EVALUATION: PASSED =====")
print("Meshes evaluated:", len(topology_results))
print("Geometric comparisons:", len(geometry_results))
print("Results saved:", out)
