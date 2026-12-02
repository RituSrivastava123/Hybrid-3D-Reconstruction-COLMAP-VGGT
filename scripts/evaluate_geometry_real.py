import json
import csv
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent

pilot = ROOT / "outputs/fusion_real_stride4"
ablation = ROOT / "outputs/confidence_ablation_stride4"
out = ROOT / "outputs/geometric_evaluation_stride4"

files = {
    "COLMAP": pilot / "baseline_colmap.ply",
    "VGGT": pilot / "baseline_vggt_aligned.ply",
    "Fusion_V0": pilot / "fused_v0_spatial_union.ply",
    "Fusion_V1_P25": ablation / "fusion_v1_p25.ply",
    "Fusion_V1_P50": ablation / "fusion_v1_p50.ply",
    "Fusion_V1_P75": ablation / "fusion_v1_p75.ply",
    "Fusion_V1_P90": ablation / "fusion_v1_p90.ply",
}

def load_points(path):
    if not path.is_file():
        raise FileNotFoundError(path)

    cloud = o3d.io.read_point_cloud(str(path))
    points = np.asarray(cloud.points).copy()

    if len(points) == 0:
        raise ValueError(f"Empty point cloud: {path}")

    if not np.isfinite(points).all():
        raise ValueError(f"Non-finite points: {path}")

    return points

reference = load_points(files["COLMAP"])
reference_tree = cKDTree(reference)

thresholds = [0.04, 0.08, 0.10, 0.20]

results = []

print("===== GEOMETRIC EVALUATION =====")
print("Reference: COLMAP sparse reconstruction")
print("Reference points:", len(reference))
print("Units: COLMAP coordinate units")
print("Independent ground truth: NOT AVAILABLE")

for name, path in files.items():

    points = load_points(path)
    tree = cKDTree(points)

    d_forward, _ = reference_tree.query(
        points, k=1, workers=2
    )

    d_backward, _ = tree.query(
        reference, k=1, workers=2
    )

    result = {
        "method": name,
        "num_points": len(points),
        "reference_points": len(reference),
        "point_to_reference_mean": float(
            np.mean(d_forward)
        ),
        "point_to_reference_rmse": float(
            np.sqrt(np.mean(d_forward ** 2))
        ),
        "point_to_reference_median": float(
            np.median(d_forward)
        ),
        "point_to_reference_p95": float(
            np.percentile(d_forward, 95)
        ),
        "reference_to_point_mean": float(
            np.mean(d_backward)
        ),
        "chamfer_l1_sum": float(
            np.mean(d_forward) + np.mean(d_backward)
        ),
    }

    for threshold in thresholds:

        precision = float(
            np.mean(d_forward <= threshold)
        )

        recall = float(
            np.mean(d_backward <= threshold)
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

    print(f"\n===== {name} =====")
    print("Points:", len(points))
    print("Chamfer L1:", result["chamfer_l1_sum"])
    print("RMSE:", result["point_to_reference_rmse"])
    print("Precision @ 0.08:", result["precision_0_08"])
    print("Recall @ 0.08:", result["recall_0_08"])
    print("F-score @ 0.08:", result["fscore_0_08"])

out.mkdir(parents=True, exist_ok=False)

with (out / "geometric_metrics.json").open("w") as f:
    json.dump(results, f, indent=2)

with (out / "geometric_metrics.csv").open(
    "w", newline=""
) as f:
    writer = csv.DictWriter(
        f, fieldnames=list(results[0].keys())
    )
    writer.writeheader()
    writer.writerows(results)

metadata = {
    "reference": "COLMAP sparse reconstruction",
    "independent_ground_truth": False,
    "distance_units": "COLMAP coordinate units",
    "thresholds": thresholds,
    "spatial_stride": 4,
    "chamfer_definition": "sum of directional mean Euclidean distances",
    "evaluation_type": "reference consistency proxy",
}

(out / "evaluation_config.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\nGEOMETRIC EVALUATION: COMPLETED")
print("Results saved to:", out)
