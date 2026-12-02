import json
import csv
from pathlib import Path

import numpy as np
import open3d as o
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent

out = ROOT / "outputs/full_density_evaluation"

assert not out.exists()

reference = np.asarray(
    o.io.read_point_cloud(
        str(ROOT / "outputs/fusion_real_stride4/baseline_colmap.ply")
    ).points
).copy()

assert len(reference) == 10028

ref_tree = cKDTree(reference)

files = {
    "stride4": ROOT / "outputs/fusion_rgb_integrated_stride4/fusion_v1_p75_rgb.ply",
    "stride2": ROOT / "outputs/fusion_rgb_integrated_stride2/fusion_v1_p75_rgb.ply",
    "stride1": ROOT / "outputs/fusion_rgb_full_density_p75/fusion_v1_p75_rgb.ply"
}

results = []

for name, path in files.items():

    assert path.is_file()

    cloud = o.io.read_point_cloud(str(path))
    points = np.asarray(cloud.points).copy()

    assert len(points) > 0
    assert np.isfinite(points).all()
    assert cloud.has_colors()

    tree = cKDTree(points)

    forward, _ = ref_tree.query(
        points, k=1, workers=2
    )

    backward, _ = tree.query(
        reference, k=1, workers=2
    )

    result = {
        "method": name,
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

    results.append(result)

    print(f"\n===== {name.upper()} =====")

    for key, value in result.items():
        print(key, ":", value)

out.mkdir(parents=True, exist_ok=False)

with (out / "density_comparison.csv").open(
    "w", newline=""
) as f:

    writer = csv.DictWriter(
        f, fieldnames=list(results[0].keys())
    )

    writer.writeheader()
    writer.writerows(results)

report = {
    "reference": "COLMAP sparse reconstruction",
    "independent_ground_truth": False,
    "distance_units": "COLMAP coordinate units",
    "full_density_prefiltering": True,
    "results": results
}

(out / "density_comparison.json").write_text(
    json.dumps(report, indent=2)
)

print("\nFULL DENSITY EVALUATION: COMPLETED")
print("Saved:", out)
