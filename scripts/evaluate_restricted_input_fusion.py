
"""Observation-track-restricted COLMAP-VGGT fusion evaluation."""

import gc
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import open3d as o3d

from scipy.spatial import cKDTree

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.colmap.bin_reader import read_colmap_reconstruction
from src.fusion.point_cloud import PointCloud
from src.fusion.fusion_v1 import fuse_point_clouds_v1

from evaluate_vggt_image_count_geometry import (
    load_vggt,
    load_transform,
    evaluate_geometry,
    save_cloud,
)


SOURCE = ROOT / "outputs/vggt_cpu_experiments/test_scenes"

PREVIOUS = ROOT / "outputs/vggt_image_count_geometry"

OUTPUT = ROOT / "outputs/restricted_input_fusion"

COUNTS = [5, 10, 20, 30, 50, 75]

VOXEL = 0.04
GAP = 0.08
SUPPORT = 1.25

METHODS = [
    "Restricted_COLMAP",
    "VGGT_only",
    "Restricted_Hybrid",
]


def load_manifest(n):
    scene = (
        "gerrard_hall_50_real"
        if n == 50
        else f"gerrard_hall_cpu{n}"
    )

    manifest = json.loads(
        (SOURCE / scene / "manifest.json").read_text(
            encoding="utf-8-sig"
        )
    )

    names = manifest["selected_image_filenames"]

    assert len(names) == n
    assert len(set(names)) == n

    return names


def make_colmap(points, colors):
    return PointCloud(
        points=points,
        colors=colors,
        confidences=np.full(len(points), 10.0),
        source_ids=np.zeros(
            len(points), dtype=np.int32
        )
    )


def voxelize_colmap(cloud):
    """Match the fixed-origin voxel grid used by Fusion V1."""

    points = cloud.points
    colors = cloud.colors

    coords = np.floor(
        points / VOXEL
    ).astype(np.int64)

    _, inverse = np.unique(
        coords,
        axis=0,
        return_inverse=True
    )

    counts = np.bincount(inverse)

    xyz = np.column_stack([
        np.bincount(
            inverse,
            weights=points[:, j]
        ) / counts
        for j in range(3)
    ])

    rgb = np.column_stack([
        np.bincount(
            inverse,
            weights=colors[:, j]
        ) / counts
        for j in range(3)
    ])

    return make_colmap(xyz, rgb)


def run_experiment(
    n,
    points,
    colors,
    tracks,
    name_to_id
):
    start = perf_counter()

    folder = OUTPUT / f"cpu{n}"
    folder.mkdir(parents=True, exist_ok=False)

    names = load_manifest(n)

    selected_ids = {
        name_to_id[name]
        for name in names
    }

    observations = np.asarray([
        len(track & selected_ids)
        for track in tracks
    ])

    multi_mask = observations >= 2
    single_mask = observations == 1
    unseen_mask = observations == 0

    assert (
        multi_mask.sum()
        + single_mask.sum()
        + unseen_mask.sum()
        == len(points)
    )

    restricted = make_colmap(
        points[multi_mask],
        colors[multi_mask]
    )

    heldout = points[unseen_mask]

    assert restricted.num_points > 0
    assert len(heldout) > 0

    restricted_voxel = voxelize_colmap(
        restricted
    )

    save_cloud(
        restricted_voxel,
        folder / "restricted_colmap_rgb.ply"
    )

    save_cloud(
        make_colmap(
            heldout,
            colors[unseen_mask]
        ),
        folder / "heldout_reference_rgb.ply"
    )

    vggt, metadata = load_vggt(n)
    transform = load_transform(n)

    # Reuse the previously verified VGGT-only cloud.
    vg_only = PointCloud.load_ply(
        PREVIOUS / f"cpu{n}"
        / "vggt_only_p75_rgb.ply"
    )

    fused, report = fuse_point_clouds_v1(
        colmap_pcd=restricted,
        vggt_pcd=vggt,
        transform=transform,
        voxel_size=VOXEL,
        confidence_threshold=metadata["p75_cutoff"],
        confidence_percentile=None,
        spatial_gap_threshold=GAP,
        strategy="adaptive_gap_fill",
        support_confidence_multiplier=SUPPORT
    )

    assert fused.num_points > 0
    assert fused.has_colors
    assert np.isfinite(fused.points).all()
    assert np.isfinite(fused.colors).all()

    assert (
        report.colmap_retained_in_voxels
        == restricted_voxel.num_points
    )

    save_cloud(
        fused,
        folder / "restricted_hybrid_rgb.ply"
    )

    report.save_json(
        folder / "fusion_report.json"
    )

    source_ids = np.asarray(fused.source_ids)

    assert len(source_ids) == fused.num_points
    assert np.isin(source_ids, [0, 1]).all()

    np.save(
        folder / "hybrid_source_ids.npy",
        source_ids
    )

    neural_points = fused.points[source_ids == 1]

    references = {
        "Full_COLMAP": points,
        "Heldout_COLMAP": heldout,
    }

    clouds = {
        "Restricted_COLMAP": restricted_voxel.points,
        "VGGT_only": vg_only.points,
        "Restricted_Hybrid": fused.points,
    }

    rows = []

    for ref_name, ref_points in references.items():

        ref_tree = cKDTree(ref_points)

        for method, cloud_points in clouds.items():

            metrics = evaluate_geometry(
                cloud_points,
                ref_points,
                ref_tree
            )

            rows.append({
                "image_count": n,
                "method": method,
                "reference": ref_name,
                "reference_points": len(ref_points),
                "restricted_input_points":
                    restricted.num_points,
                "single_view_points":
                    int(single_mask.sum()),
                "heldout_points": len(heldout),
                "p75_cutoff": metadata["p75_cutoff"],
                **metrics
            })

    # Held-out coverage specifically supplied by neural points.
    baseline_tree = cKDTree(
        restricted_voxel.points
    )

    baseline_dist, _ = baseline_tree.query(
        heldout,
        workers=2
    )

    hybrid_tree = cKDTree(fused.points)

    hybrid_dist, _ = hybrid_tree.query(
        heldout,
        workers=2
    )

    if len(neural_points):
        neural_tree = cKDTree(neural_points)

        neural_dist, _ = neural_tree.query(
            heldout,
            workers=2
        )
    else:
        neural_dist = np.full(
            len(heldout), np.inf
        )

    coverage_rows = []

    for threshold in [0.04, 0.08, 0.10, 0.20]:

        baseline_hit = baseline_dist <= threshold
        hybrid_hit = hybrid_dist <= threshold
        neural_hit = neural_dist <= threshold

        newly_covered = (
            ~baseline_hit & neural_hit
        )

        coverage_rows.append({
            "image_count": n,
            "threshold": threshold,
            "heldout_points": len(heldout),
            "baseline_recall":
                float(baseline_hit.mean()),
            "hybrid_recall":
                float(hybrid_hit.mean()),
            "neural_recall":
                float(neural_hit.mean()),
            "newly_covered_points":
                int(newly_covered.sum()),
            "newly_covered_fraction":
                float(newly_covered.mean()),
        })

    summary = {
        "image_count": n,
        "multi_view_input_points":
            restricted.num_points,
        "single_view_points":
            int(single_mask.sum()),
        "heldout_points": len(heldout),
        "restricted_colmap_voxels":
            restricted_voxel.num_points,
        "hybrid_points": fused.num_points,
        "neural_points": len(neural_points),
        "neural_fraction":
            len(neural_points) / fused.num_points,
        "runtime_seconds":
            perf_counter() - start,
    }

    (folder / "summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8"
    )

    pd.DataFrame(rows).to_csv(
        folder / "geometry_metrics.csv",
        index=False
    )

    pd.DataFrame(coverage_rows).to_csv(
        folder / "heldout_coverage.csv",
        index=False
    )

    print("Restricted COLMAP:", restricted.num_points)
    print("Held-out reference:", len(heldout))
    print("Hybrid points:", fused.num_points)
    print("Neural contribution:", len(neural_points))

    for row in coverage_rows:
        if row["threshold"] == 0.08:
            print(
                "Baseline held-out recall:",
                row["baseline_recall"]
            )
            print(
                "Hybrid held-out recall:",
                row["hybrid_recall"]
            )
            print(
                "Newly covered points:",
                row["newly_covered_points"]
            )

    del vggt, fused
    gc.collect()

    return rows, coverage_rows, summary


def plot_comparison(df, metric, ylabel, filename):
    fig, ax = plt.subplots(figsize=(9, 5))

    for method in METHODS:

        subset = df[
            df["method"] == method
        ].sort_values("image_count")

        ax.plot(
            subset["image_count"],
            subset[metric],
            marker="o",
            linewidth=2,
            label=method
        )

    ax.set_xlabel("Number of input images")
    ax.set_ylabel(ylabel)
    ax.set_xticks(COUNTS)
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUTPUT / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():

    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

    ref = read_colmap_reconstruction(
        ROOT / "data/gerrard-hall/sparse_bin"
    )

    assert len(ref.images) == 100
    assert len(ref.points3D) == 43188

    name_to_id = {
        image.name: image_id
        for image_id, image in ref.images.items()
    }

    records = list(ref.points3D.values())

    points = np.asarray([
        p.xyz for p in records
    ], dtype=np.float64)

    colors = np.asarray([
        p.rgb for p in records
    ], dtype=np.float64) / 255.0

    tracks = [
        set(map(int, p.image_ids))
        for p in records
    ]

    assert np.isfinite(points).all()
    assert np.isfinite(colors).all()

    OUTPUT.mkdir(parents=True)

    protocol = {
        "image_counts": COUNTS,
        "input_rule": "At least two selected observations",
        "heldout_rule": "Zero selected observations",
        "single_view_points": "Excluded from fusion",
        "reference": "Full COLMAP sparse reconstruction",
        "independent_ground_truth": False,
        "fresh_subset_colmap_reconstruction": False,
        "alignment_uses_full_colmap_camera_poses": True,
        "voxel_size": VOXEL,
        "gap_threshold": GAP,
        "support_multiplier": SUPPORT,
        "distance_units": "COLMAP coordinate units",
        "confidence_percentile": 75,
        "stride": 4,
    }

    (OUTPUT / "experiment_protocol.json").write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8"
    )

    all_rows = []
    all_coverage = []
    all_summaries = []

    for n in COUNTS:

        print(
            f"\n===== CPU{n} RESTRICTED FUSION =====",
            flush=True
        )

        rows, coverage, summary = run_experiment(
            n,
            points,
            colors,
            tracks,
            name_to_id
        )

        all_rows.extend(rows)
        all_coverage.extend(coverage)
        all_summaries.append(summary)

        pd.DataFrame(all_rows).to_csv(
            OUTPUT / "restricted_geometry_metrics.csv",
            index=False
        )

        pd.DataFrame(all_coverage).to_csv(
            OUTPUT / "heldout_coverage_metrics.csv",
            index=False
        )

        pd.DataFrame(all_summaries).to_csv(
            OUTPUT / "fusion_contribution_summary.csv",
            index=False
        )

        print(f"CPU{n}: COMPLETED", flush=True)

    df = pd.DataFrame(all_rows)

    assert len(df) == 36

    full = df[df["reference"] == "Full_COLMAP"]
    heldout = df[df["reference"] == "Heldout_COLMAP"]

    plot_comparison(
        full,
        "chamfer_l1",
        "Chamfer L1 (COLMAP units)",
        "full_reference_chamfer.png"
    )

    plot_comparison(
        full,
        "fscore_0_08",
        "F-score at 0.08",
        "full_reference_fscore.png"
    )

    plot_comparison(
        heldout,
        "recall_0_08",
        "Held-out recall at 0.08",
        "heldout_recall.png"
    )

    coverage = pd.DataFrame(all_coverage)

    c = coverage[
        coverage["threshold"] == 0.08
    ]

    print("\n===== HELD-OUT COVERAGE RESULTS =====")

    print(c[[
        "image_count",
        "heldout_points",
        "baseline_recall",
        "hybrid_recall",
        "newly_covered_points",
        "newly_covered_fraction",
    ]].to_string(index=False))

    print("\nRESTRICTED INPUT FUSION: COMPLETED")
    print("Saved:", OUTPUT)


if __name__ == "__main__":
    main()
