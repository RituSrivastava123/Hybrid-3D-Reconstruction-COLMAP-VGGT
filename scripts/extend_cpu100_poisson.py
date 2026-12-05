
"""Extend comparative Poisson reconstruction to CPU100."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import open3d as o3d

import run_image_count_poisson as base

ROOT = Path(__file__).resolve().parent.parent

PREVIOUS = ROOT / "outputs/image_count_poisson"

GEOMETRY = ROOT / "outputs/vggt_image_count_geometry_100"

OUTPUT = ROOT / "outputs/image_count_poisson_100"

assert not OUTPUT.exists(), OUTPUT

# Preserve original reconstruction parameters.

assert base.DEPTH == 8
assert base.NORMAL_RADIUS == 0.1
assert base.NORMAL_MAX_NN == 30
assert base.ORIENTATION_K == 30
assert base.TRIM_QUANTILE == 0.01
assert base.THREADS == 4

previous = pd.read_csv(
    PREVIOUS / "poisson_mesh_metrics.csv"
)

assert len(previous) == 9

assert sorted(
    previous["image_count"].unique()
) == [30, 50, 75]

# Verify observation coverage.

coverage = pd.read_csv(
    ROOT / "outputs/vggt_observation_coverage_100/"
    "observation_coverage_metrics.csv"
)

row = coverage[
    coverage["image_count"] == 100
]

assert len(row) == 1

assert int(row.iloc[0]["unseen_points"]) == 0
assert int(row.iloc[0]["single_view_points"]) == 0
assert int(row.iloc[0]["multi_view_points"]) == 43188

# CPU100 restricted COLMAP equals the full reference
# in terms of observation-track membership.

inputs = {
    "Restricted_COLMAP": (
        GEOMETRY / "baseline_colmap_full_rgb.ply"
    ),

    "VGGT_only": (
        GEOMETRY / "cpu100/vggt_only_p75_rgb.ply"
    ),

    "Restricted_Hybrid": (
        GEOMETRY / "cpu100/hybrid_p75_rgb.ply"
    )
}

expected_counts = {
    "Restricted_COLMAP": 43188,
    "VGGT_only": 33781,
    "Restricted_Hybrid": 40022
}

print("===== CPU100 INPUT VALIDATION =====")

for method, path in inputs.items():

    assert path.is_file(), path

    cloud = o3d.io.read_point_cloud(str(path))

    assert len(cloud.points) == expected_counts[method]
    assert cloud.has_colors()

    assert np.isfinite(
        np.asarray(cloud.points)
    ).all()

    assert np.isfinite(
        np.asarray(cloud.colors)
    ).all()

    print(
        method,
        "| Points:", len(cloud.points),
        "| VERIFIED"
    )

    del cloud

base.OUTPUT = OUTPUT

OUTPUT.mkdir(parents=True)

protocol = {
    "image_count": 100,
    "poisson_depth": base.DEPTH,
    "normal_radius": base.NORMAL_RADIUS,
    "normal_max_nn": base.NORMAL_MAX_NN,
    "normal_orientation_k": base.ORIENTATION_K,
    "density_trim_quantile": base.TRIM_QUANTILE,
    "threads": base.THREADS,
    "outlier_removal": False,
    "heldout_points": 0,
    "heldout_applicable": False,
    "independent_ground_truth": False,
    "distance_units": "COLMAP coordinate units",
    "previous_results_reused": True,
    "restricted_reference_membership_equals_full": True,
    "inputs": {
        name: str(path.relative_to(ROOT))
        for name, path in inputs.items()
    }
}

(OUTPUT / "experiment_protocol.json").write_text(
    json.dumps(protocol, indent=2),
    encoding="utf-8"
)

rows = []

for method, path in inputs.items():

    print(
        f"\n===== CPU100 {method} =====",
        flush=True
    )

    report = base.reconstruct(
        100,
        method,
        path
    )

    assert report["input_points"] == expected_counts[method]
    assert report["final_vertices"] > 0
    assert report["final_triangles"] > 0
    assert report["has_vertex_colors"]

    rows.append(report)

    print("CPU100 MESH COMPLETED", flush=True)

assert len(rows) == 3

current = pd.DataFrame(rows)

assert set(current.columns) == set(previous.columns)

current.to_csv(
    OUTPUT / "cpu100_poisson_metrics.csv",
    index=False
)

combined = pd.concat(
    [previous, current],
    ignore_index=True
)

assert len(combined) == 12

combined.to_csv(
    OUTPUT / "poisson_mesh_metrics.csv",
    index=False
)

columns = [
    "image_count",
    "method",
    "input_points",
    "final_vertices",
    "final_triangles",
    "connected_components",
    "largest_component_percentage"
]

print("\n===== CPU100 MESH RESULTS =====")

print(
    current[columns].to_string(index=False)
)

print("\n===== COMBINED MESH RESULTS =====")

print(
    combined[columns].to_string(index=False)
)

print("\nCPU100 POISSON RECONSTRUCTION: COMPLETED")
print("Total mesh records:", len(combined))
print("Saved:", OUTPUT)
