import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent

out = ROOT / "outputs/density_ablation_evaluation"

assert not out.exists(), "Output directory already exists"

reference_path = (
    ROOT / "outputs/fusion_real_stride4/"
    "baseline_colmap.ply"
)

reference = np.asarray(
    o3d.io.read_point_cloud(str(reference_path)).points
).copy()

assert len(reference) == 10028

reference_tree = cKDTree(reference)

results = []

print("===== DENSITY ABLATION EVALUATION =====")

for stride in [4, 2]:

    folder = (
        ROOT / f"outputs/fusion_rgb_integrated_stride{stride}"
    )

    for method in [
        "baseline_vggt_rgb",
        "fusion_v0_rgb",
        "fusion_v1_p75_rgb"
    ]:

        start = perf_counter()

        path = folder / f"{method}.ply"

        assert path.is_file()

        cloud = o3d.io.read_point_cloud(str(path))

        points = np.asarray(cloud.points).copy()

        assert len(points) > 0
        assert np.isfinite(points).all()
        assert cloud.has_colors()

        tree = cKDTree(points)

        forward, _ = reference_tree.query(
            points, k=1, workers=2
        )

        backward, _ = tree.query(
            reference, k=1, workers=2
        )

        result = {
            "stride": stride,
            "method": method,
            "points": len(points),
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

        result["evaluation_seconds"] = (
            perf_counter() - start
        )

        results.append(result)

        print(f"\n===== STRIDE {stride} | {method} =====")

        print("Points:", len(points))
        print("Chamfer:", result["chamfer_l1"])
        print("RMSE:", result["rmse"])
        print("Precision:", result["precision_0_08"])
        print("Recall:", result["recall_0_08"])
        print("F-score:", result["fscore_0_08"])
        print("Evaluation seconds:",
              result["evaluation_seconds"])

        del cloud, points, tree, forward, backward

assert len(results) == 6

out.mkdir(parents=True, exist_ok=False)

with (out / "density_metrics.csv").open(
    "w", newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)

(out / "density_metrics.json").write_text(
    json.dumps(results, indent=2)
)

metadata = {
    "strides": [4, 2],
    "reference": "COLMAP sparse reconstruction",
    "reference_points": len(reference),
    "voxel_size": 0.04,
    "confidence_percentile": 75,
    "spatial_gap_threshold": 0.08,
    "independent_ground_truth": False,
    "distance_units": "COLMAP coordinate units"
}

(out / "evaluation_config.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\nDENSITY ABLATION EVALUATION: COMPLETED")
print("Comparisons:", len(results))
print("Saved:", out)
