import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import open3d as o
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent

out = ROOT / "outputs/poco_three_density_evaluation"

assert not out.exists(), "Output directory already exists"

colmap_path = (
    ROOT / "outputs/fusion_real_stride4/"
    "baseline_colmap.ply"
)

cloud_paths = {
    4: ROOT / "outputs/fusion_rgb_integrated_stride4/fusion_v1_p75_rgb.ply",
    2: ROOT / "outputs/fusion_rgb_integrated_stride2/fusion_v1_p75_rgb.ply",
    1: ROOT / "outputs/fusion_rgb_full_density_p75/fusion_v1_p75_rgb.ply"
}

expected_points = {
    4: 31782,
    2: 37630,
    1: 40957
}

variants = [
    "original",
    "d08",
    "d12",
    "d16",
    "d20"
]

thresholds = [0.04, 0.08, 0.10, 0.20]

def load_points(path):

    assert path.is_file(), path

    cloud = o.io.read_point_cloud(str(path))

    points = np.asarray(cloud.points).copy()

    assert len(points) > 0
    assert np.isfinite(points).all()

    return points


colmap = load_points(colmap_path)

assert len(colmap) == 10028

colmap_tree = cKDTree(colmap)

results = []

print("===== THREE-DENSITY POCO EVALUATION =====")

for stride in [4, 2, 1]:

    fused = load_points(cloud_paths[stride])

    assert len(fused) == expected_points[stride]

    references = {
        "COLMAP": (colmap, colmap_tree),
        "Fusion_P75": (fused, cKDTree(fused))
    }

    for method in variants:

        start = perf_counter()

        if stride == 4:

            path = (
                ROOT /
                "outputs/comparative_surface_refinement_stride4"
                / f"poco_{method}.ply"
            )

        else:

            path = (
                ROOT /
                "outputs/poco_higher_density_refinement"
                / f"poco_stride{stride}_{method}.ply"
            )

        assert path.is_file(), path

        mesh = o.io.read_triangle_mesh(str(path))

        vertices = np.asarray(mesh.vertices)

        assert len(vertices) > 0
        assert len(mesh.triangles) > 0
        assert np.isfinite(vertices).all()

        _, counts, _ = (
            mesh.cluster_connected_triangles()
        )

        o.utility.random.seed(42)

        sampled = mesh.sample_points_uniformly(
            number_of_points=100000
        )

        points = np.asarray(sampled.points)

        assert np.isfinite(points).all()

        tree = cKDTree(points)

        print(
            f"\n===== STRIDE {stride} | "
            f"{method.upper()} ====="
        )

        for name, (ref, ref_tree) in references.items():

            forward, _ = ref_tree.query(
                points, k=1, workers=2
            )

            backward, _ = tree.query(
                ref, k=1, workers=2
            )

            result = {
                "algorithm": "poco",
                "stride": stride,
                "method": method,
                "reference": name,
                "reference_points": len(ref),
                "input_points": len(fused),
                "vertices": len(vertices),
                "triangles": len(mesh.triangles),
                "connected_components": len(counts),
                "largest_component_pct": float(
                    100 * max(counts) /
                    len(mesh.triangles)
                ),
                "surface_area": float(
                    mesh.get_surface_area()
                ),
                "chamfer_l1": float(
                    forward.mean() + backward.mean()
                ),
                "rmse": float(
                    np.sqrt(np.mean(forward ** 2))
                ),
                "reverse_rmse": float(
                    np.sqrt(np.mean(backward ** 2))
                ),
                "median_distance": float(
                    np.median(forward)
                ),
                "p95_distance": float(
                    np.percentile(forward, 95)
                )
            }

            for threshold in thresholds:

                precision = float(
                    np.mean(forward <= threshold)
                )

                recall = float(
                    np.mean(backward <= threshold)
                )

                fscore = (
                    2 * precision * recall /
                    (precision + recall)
                    if precision + recall > 0
                    else 0.0
                )

                tag = str(threshold).replace(".", "_")

                result[f"precision_{tag}"] = precision
                result[f"recall_{tag}"] = recall
                result[f"fscore_{tag}"] = fscore

            results.append(result)

            print(
                name,
                "| Chamfer:", round(result["chamfer_l1"], 6),
                "| RMSE:", round(result["rmse"], 6),
                "| Precision:", round(result["precision_0_08"], 4),
                "| Recall:", round(result["recall_0_08"], 4),
                "| F-score:", round(result["fscore_0_08"], 4)
            )

        print(
            "Evaluation seconds:",
            round(perf_counter() - start, 2)
        )

assert len(results) == 30

out.mkdir(parents=True, exist_ok=False)

with (out / "geometry_metrics.csv").open(
    "w", newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)

(out / "geometry_metrics.json").write_text(
    json.dumps(results, indent=2)
)

metadata = {
    "dataset": "Gerrard Hall",
    "algorithm": "POCO",
    "resolution": 256,
    "strides": [4, 2, 1],
    "variants": variants,
    "samples_per_mesh": 100000,
    "seed": 42,
    "thresholds": thresholds,
    "comparisons": len(results),
    "independent_ground_truth": False,
    "distance_units": "COLMAP coordinate units",
    "evaluation_type": "reference_consistency_proxy",
    "fusion_reference": "density-specific P75 input cloud",
    "cpu_allocation": {
        "stride4": 8,
        "stride2": 2,
        "stride1": 2
    }
}

(out / "evaluation_config.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\nTHREE-DENSITY POCO EVALUATION: COMPLETED")
print("Mesh variants:", len(results) // 2)
print("Comparisons:", len(results))
print("Saved:", out)
