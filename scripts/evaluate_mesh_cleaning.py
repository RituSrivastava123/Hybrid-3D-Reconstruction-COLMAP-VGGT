import csv
import json
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent

source = ROOT / "outputs/mesh_cleaning_p75_stride4"
out = ROOT / "outputs/post_cleaning_evaluation_stride4"

assert not out.exists(), "Output directory already exists"

references = {
    "COLMAP": ROOT / "outputs/fusion_real_stride4/baseline_colmap.ply",
    "Fusion_P75": ROOT / "outputs/confidence_ablation_stride4/fusion_v1_p75.ply"
}

ref_data = {}

for name, path in references.items():
    cloud = o3d.io.read_point_cloud(str(path))
    points = np.asarray(cloud.points).copy()

    assert len(points) > 0
    assert np.isfinite(points).all()

    ref_data[name] = (points, cKDTree(points))

results = []

for method in ["original", "c01", "c05", "c10", "lcc"]:

    path = source / f"p75_poco_{method}.ply"

    assert path.is_file()

    mesh = o3d.io.read_triangle_mesh(str(path))

    assert len(mesh.triangles) > 0
    assert np.isfinite(np.asarray(mesh.vertices)).all()

    o3d.utility.random.seed(42)

    sampled = mesh.sample_points_uniformly(
        number_of_points=100000
    )

    points = np.asarray(sampled.points)
    tree = cKDTree(points)

    print(f"\n===== {method.upper()} =====")

    for name, (ref, ref_tree) in ref_data.items():

        forward, _ = ref_tree.query(
            points, k=1, workers=2
        )

        backward, _ = tree.query(
            ref, k=1, workers=2
        )

        result = {
            "method": method,
            "reference": name,
            "vertices": len(mesh.vertices),
            "triangles": len(mesh.triangles),
            "surface_area": float(mesh.get_surface_area()),
            "chamfer_l1": float(
                forward.mean() + backward.mean()
            ),
            "rmse": float(
                np.sqrt(np.mean(forward ** 2))
            ),
            "reverse_rmse": float(
                np.sqrt(np.mean(backward ** 2))
            )
        }

        for threshold in [0.04, 0.08, 0.10, 0.20]:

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

        results.append(result)

        print(
            name,
            "| Chamfer:", round(result["chamfer_l1"], 6),
            "| RMSE:", round(result["rmse"], 6),
            "| Precision:", round(result["precision_0_08"], 4),
            "| Recall:", round(result["recall_0_08"], 4),
            "| F-score:", round(result["fscore_0_08"], 4)
        )

assert len(results) == 10

out.mkdir(parents=True, exist_ok=False)

with (out / "cleaning_metrics.json").open("w") as f:
    json.dump(results, f, indent=2)

with (out / "cleaning_metrics.csv").open(
    "w", newline=""
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(results[0].keys())
    )
    writer.writeheader()
    writer.writerows(results)

metadata = {
    "samples_per_mesh": 100000,
    "seed": 42,
    "thresholds": [0.04, 0.08, 0.10, 0.20],
    "independent_ground_truth": False,
    "units": "COLMAP coordinate units",
    "evaluation_type": "reference_consistency_proxy"
}

(out / "evaluation_config.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\nPOST-CLEANING EVALUATION: COMPLETED")
print("Comparisons:", len(results))
print("Saved:", out)
