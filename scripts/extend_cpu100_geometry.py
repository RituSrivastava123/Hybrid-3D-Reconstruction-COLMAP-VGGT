
"""Extend image-count geometric evaluation to CPU100."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate_vggt_image_count_geometry as base

ROOT = Path(__file__).resolve().parent.parent

PREVIOUS = ROOT / "outputs/vggt_image_count_geometry"

OUTPUT = ROOT / "outputs/vggt_image_count_geometry_100"

ALIGNMENT = (
    ROOT / "outputs/vggt_image_count_alignment_100"
    / "cpu100/alignment_result.json"
)

COUNTS = [5, 10, 20, 30, 50, 75, 100]

assert not OUTPUT.exists(), OUTPUT
assert ALIGNMENT.is_file()

assert base.STRIDE == 4
assert base.PERCENTILE == 75
assert base.VOXEL == 0.04
assert base.GAP == 0.08
assert base.SUPPORT == 1.25

previous = pd.read_csv(
    PREVIOUS / "image_count_geometry_metrics.csv"
)

assert len(previous) == 12

assert sorted(
    previous["image_count"].unique()
) == COUNTS[:-1]

# Reuse the existing transformation class.
original_loader = base.load_transform

transform_class = type(original_loader(75))

data = json.loads(
    ALIGNMENT.read_text(encoding="utf-8-sig")
)

t = data["transform"]

scale = float(t["scale"])
rotation = np.asarray(t["rotation"])
translation = np.asarray(t["translation"])

assert np.isfinite(scale)
assert scale > 0
assert rotation.shape == (3, 3)
assert translation.shape == (3,)
assert np.isfinite(rotation).all()
assert np.isfinite(translation).all()

assert np.allclose(
    rotation @ rotation.T,
    np.eye(3),
    atol=1e-5
)

assert np.isclose(
    np.linalg.det(rotation),
    1.0,
    atol=1e-5
)

transform = transform_class(
    scale=scale,
    rotation=rotation,
    translation=translation
)


def load_extended_transform(n):

    if n == 100:
        return transform

    return original_loader(n)


base.load_transform = load_extended_transform

base.OUTPUT = OUTPUT
base.COUNTS = COUNTS

colmap = base.load_reference()

assert colmap.num_points == 43188
assert colmap.has_colors

ref_tree = base.cKDTree(colmap.points)

OUTPUT.mkdir(parents=True)

base.save_cloud(
    colmap,
    OUTPUT / "baseline_colmap_full_rgb.ply"
)

protocol = json.loads(
    (PREVIOUS / "experiment_protocol.json")
    .read_text(encoding="utf-8-sig")
)

protocol.update({
    "image_counts": COUNTS,
    "extension_image_count": 100,
    "previous_results_reused": True,
    "previous_results_directory": str(
        PREVIOUS.relative_to(ROOT)
    ),
    "cpu100_alignment": str(
        ALIGNMENT.relative_to(ROOT)
    ),
    "independent_ground_truth": False
})

(OUTPUT / "experiment_protocol.json").write_text(
    json.dumps(protocol, indent=2),
    encoding="utf-8"
)

print("===== CPU100 GEOMETRIC EVALUATION =====")

rows = base.run_experiment(
    100,
    colmap,
    ref_tree
)

assert len(rows) == 2

current = pd.DataFrame(rows)

assert set(current.columns) == set(previous.columns)

assert set(current["method"]) == {
    "VGGT_only", "Hybrid"
}

assert (current["image_count"] == 100).all()

assert (current["raw_points"] == 26832400).all()

assert (current["sampled_points"] == 1690000).all()

df = pd.concat(
    [previous, current],
    ignore_index=True
)

assert len(df) == 14

df.to_csv(
    OUTPUT / "image_count_geometry_metrics.csv",
    index=False
)

plots = [
    (
        "chamfer_l1",
        "Chamfer L1 (COLMAP units)",
        "chamfer_comparison.png"
    ),
    (
        "rmse",
        "Forward RMSE (COLMAP units)",
        "rmse_comparison.png"
    ),
    (
        "fscore_0_08",
        "F-score at 0.08 COLMAP units",
        "fscore_comparison.png"
    ),
    (
        "points",
        "Final point count",
        "point_count_comparison.png"
    ),
    (
        "precision_0_08",
        "Precision at 0.08 COLMAP units",
        "precision_comparison.png"
    ),
    (
        "recall_0_08",
        "Recall at 0.08 COLMAP units",
        "recall_comparison.png"
    )
]

for args in plots:
    base.plot_comparison(df, *args)

print("\n===== CPU100 RESULTS =====")

print(current[[
    "image_count",
    "method",
    "points",
    "chamfer_l1",
    "rmse",
    "precision_0_08",
    "recall_0_08",
    "fscore_0_08"
]].to_string(index=False))

print("\n===== ALL SEVEN CONFIGURATIONS =====")

print(df[[
    "image_count",
    "method",
    "points",
    "chamfer_l1",
    "fscore_0_08"
]].to_string(index=False))

print("\nCPU100 GEOMETRY: COMPLETED")
print("TOTAL GEOMETRIC EVALUATION RECORDS:", len(df))
print("Saved:", OUTPUT)
