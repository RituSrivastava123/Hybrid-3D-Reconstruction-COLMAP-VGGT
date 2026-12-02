import json
import csv
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent

files = {
    "Poisson_P75": ROOT / "outputs/poisson_meshes_stride4/fusion_v1_p75_poisson.ply",
    "POCO_R64": ROOT / "outputs/poco_meshes_stride4/fusion_v1_p75_poco_res64.ply",
    "POCO_R128": ROOT / "outputs/poco_meshes_stride4/fusion_v1_p75_poco_res128.ply",
    "POCO_R256": ROOT / "outputs/poco_meshes_stride4/fusion_v1_p75_poco_res256.ply"
}

references = {
    "COLMAP": ROOT / "outputs/fusion_real_stride4/baseline_colmap.ply",
    "Fusion_P75": ROOT / "outputs/confidence_ablation_stride4/fusion_v1_p75.ply"
}

out = ROOT / "outputs/mesh_geometric_evaluation"
out.mkdir(parents=True, exist_ok=False)

results = []
sample_count = 100000
thresholds = [0.04, 0.08, 0.10, 0.20]

for method, path in files.items():

    mesh = o3d.io.read_triangle_mesh(str(path))

    assert len(mesh.vertices) > 0
    assert len(mesh.triangles) > 0
    assert np.isfinite(np.asarray(mesh.vertices)).all()

    o3d.utility.random.seed(42)

    sampled = mesh.sample_points_uniformly(
        number_of_points=sample_count
    )

    points = np.asarray(sampled.points)
    assert np.isfinite(points).all()

    mesh_tree = cKDTree(points)

    for ref_name, ref_path in references.items():

        reference = o3d.io.read_point_cloud(str(ref_path))
        ref = np.asarray(reference.points)

        assert len(ref) > 0
        assert np.isfinite(ref).all()

        ref_tree = cKDTree(ref)

        forward, _ = ref_tree.query(
            points, k=1, workers=2
        )

        backward, _ = mesh_tree.query(
            ref, k=1, workers=2
        )

        result = {
            "method": method,
            "reference": ref_name,
            "vertices": len(mesh.vertices),
            "triangles": len(mesh.triangles),
            "sampled_points": len(points),
            "reference_points": len(ref),
            "mesh_to_reference_mean": float(forward.mean()),
            "reference_to_mesh_mean": float(backward.mean()),
            "rmse": float(np.sqrt(np.mean(forward**2))),
            "chamfer_l1": float(
                forward.mean() + backward.mean()
            )
        }

        for threshold in thresholds:

            precision = float(np.mean(forward <= threshold))
            recall = float(np.mean(backward <= threshold))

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

        print(f"\n===== {method} vs {ref_name} =====")
        print("Chamfer L1:", result["chamfer_l1"])
        print("RMSE:", result["rmse"])
        print("Precision @ 0.08:", result["precision_0_08"])
        print("Recall @ 0.08:", result["recall_0_08"])
        print("F-score @ 0.08:", result["fscore_0_08"])

with (out / "mesh_metrics.json").open("w") as f:
    json.dump(results, f, indent=2)

with (out / "mesh_metrics.csv").open("w", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=list(results[0].keys())
    )
    writer.writeheader()
    writer.writerows(results)

metadata = {
    "surface_samples_per_mesh": sample_count,
    "sampling_method": "uniform_surface_sampling",
    "random_seed": 42,
    "thresholds": thresholds,
    "units": "COLMAP coordinate units",
    "independent_ground_truth": False,
    "evaluation_type": "reference_consistency_proxy"
}

(out / "evaluation_config.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\nMESH GEOMETRIC EVALUATION: COMPLETED")
print("Saved:", out)
