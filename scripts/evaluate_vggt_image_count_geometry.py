
"""Image-count geometric evaluation and adaptive RGB fusion."""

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
from src.alignment.sim3 import Sim3Transform
from src.fusion.point_cloud import PointCloud
from src.fusion.fusion_v1 import fuse_point_clouds_v1


SOURCE = ROOT / "outputs/vggt_cpu_experiments/test_scenes"

ALIGNMENT = ROOT / "outputs/vggt_image_count_alignment"

OUTPUT = ROOT / "outputs/vggt_image_count_geometry"

REFERENCE = ROOT / "data/gerrard-hall/sparse_bin"

COUNTS = [5, 10, 20, 30, 50, 75]

STRIDE = 4
PERCENTILE = 75
VOXEL = 0.04
GAP = 0.08
SUPPORT = 1.25

THRESHOLDS = [0.04, 0.08, 0.10, 0.20]


def save_cloud(cloud, path):
    success = o3d.io.write_point_cloud(
        str(path),
        cloud.to_open3d()
    )

    if not success:
        raise IOError(f"Failed to save {path}")

    assert path.is_file()
    assert path.stat().st_size > 0


def load_reference():
    recon = read_colmap_reconstruction(REFERENCE)

    assert len(recon.images) == 100
    assert len(recon.points3D) == 43188

    points = np.asarray([
        p.xyz for p in recon.points3D.values()
    ], dtype=np.float64)

    colors = np.asarray([
        p.rgb for p in recon.points3D.values()
    ], dtype=np.float64) / 255.0

    assert np.isfinite(points).all()
    assert np.isfinite(colors).all()

    return PointCloud(
        points=points,
        colors=colors,
        confidences=np.full(len(points), 10.0),
        source_ids=np.zeros(
            len(points), dtype=np.int32
        )
    )


def load_transform(n):
    folder = ALIGNMENT / f"cpu{n}"

    a = json.loads(
        (folder / "alignment_result.json").read_text()
    )

    validation = json.loads(
        (folder / "validation_report.json").read_text()
    )

    assert validation["passed"] is True

    t = a["transform"]

    return Sim3Transform(
        scale=t["scale"],
        rotation=np.asarray(t["rotation"]),
        translation=np.asarray(t["translation"])
    )


def load_vggt(n):
    scene = (
        "gerrard_hall_50_real"
        if n == 50
        else f"gerrard_hall_cpu{n}"
    )

    folder = SOURCE / scene

    manifest = json.loads(
        (folder / "manifest.json").read_text(
            encoding="utf-8-sig"
        )
    )

    with np.load(
        folder / "vggt_output_real.npz",
        allow_pickle=False
    ) as data:

        assert data["image_filenames"].tolist() == (
            manifest["selected_image_filenames"]
        )

        conf = data["world_points_conf"]

        assert conf.shape == (n, 518, 518)
        assert np.isfinite(conf).all()

        cutoff = float(
            np.percentile(conf, PERCENTILE)
        )

        raw_count = conf.size

        sampled_conf = conf[
            :, ::STRIDE, ::STRIDE
        ].copy().reshape(-1)

        del conf

        raw_points = data["world_points"]

        assert raw_points.shape == (n, 518, 518, 3)

        points = raw_points[
            :, ::STRIDE, ::STRIDE, :
        ].copy().reshape(-1, 3)

        del raw_points

        raw_rgb = data["rgb"]

        assert raw_rgb.shape == (n, 518, 518, 3)
        assert raw_rgb.dtype == np.uint8

        colors = raw_rgb[
            :, ::STRIDE, ::STRIDE, :
        ].copy().reshape(-1, 3)

        del raw_rgb

    sampled_count = len(points)

    valid = (
        np.isfinite(points).all(axis=1)
        & np.isfinite(sampled_conf)
    )

    keep = valid & (sampled_conf >= cutoff)

    selected_points = points[keep]
    selected_colors = colors[keep].astype(
        np.float64
    ) / 255.0

    selected_conf = sampled_conf[keep]

    assert len(selected_points) > 0

    cloud = PointCloud(
        points=selected_points,
        colors=selected_colors,
        confidences=selected_conf,
        source_ids=np.ones(
            len(selected_points),
            dtype=np.int32
        )
    )

    metadata = {
        "raw_points": int(raw_count),
        "sampled_points": sampled_count,
        "valid_sampled_points": int(valid.sum()),
        "p75_cutoff": cutoff,
        "selected_points": cloud.num_points,
    }

    return cloud, metadata


def evaluate_geometry(points, reference, ref_tree):
    assert len(points) > 0
    assert np.isfinite(points).all()

    tree = cKDTree(points)

    forward, _ = ref_tree.query(
        points, k=1, workers=2
    )

    backward, _ = tree.query(
        reference, k=1, workers=2
    )

    result = {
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
        ),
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
            if precision + recall > 0
            else 0.0
        )

        tag = str(threshold).replace(".", "_")

        result[f"precision_{tag}"] = precision
        result[f"recall_{tag}"] = recall
        result[f"fscore_{tag}"] = fscore

    return result


def run_experiment(n, colmap, ref_tree):
    start = perf_counter()

    folder = OUTPUT / f"cpu{n}"

    folder.mkdir(parents=True, exist_ok=False)

    vggt, metadata = load_vggt(n)

    transform = load_transform(n)

    print("Raw points:", metadata["raw_points"])
    print("Sampled points:", metadata["sampled_points"])
    print("Global P75:", metadata["p75_cutoff"])
    print("Selected points:", vggt.num_points)

    # VGGT-only: transform exactly once.
    aligned = vggt.transform(transform)

    vg_cloud = aligned.to_open3d().voxel_down_sample(
        VOXEL
    )

    assert vg_cloud.has_colors()

    vg_only = PointCloud.from_open3d(vg_cloud)

    save_cloud(
        vg_only,
        folder / "vggt_only_p75_rgb.ply"
    )

    vg_metrics = evaluate_geometry(
        vg_only.points,
        colmap.points,
        ref_tree
    )

    del aligned, vg_cloud, vg_only
    gc.collect()

    # Hybrid: pass native VGGT points.
    # Fusion applies the Sim(3) internally.
    fused, report = fuse_point_clouds_v1(
        colmap_pcd=colmap,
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

    save_cloud(
        fused,
        folder / "hybrid_p75_rgb.ply"
    )

    report.save_json(
        folder / "fusion_report.json"
    )

    hybrid_metrics = evaluate_geometry(
        fused.points,
        colmap.points,
        ref_tree
    )

    metadata.update({
        "image_count": n,
        "stride": STRIDE,
        "voxel_size": VOXEL,
        "spatial_gap_threshold": GAP,
        "support_multiplier": SUPPORT,
        "reference_points": colmap.num_points,
        "runtime_seconds": perf_counter() - start,
    })

    rows = [
        {
            **metadata,
            "method": "VGGT_only",
            **vg_metrics
        },
        {
            **metadata,
            "method": "Hybrid",
            **hybrid_metrics
        }
    ]

    (folder / "geometry_metrics.json").write_text(
        json.dumps(rows, indent=2),
        encoding="utf-8"
    )

    for row in rows:
        print(
            row["method"],
            "| Points:", row["points"],
            "| Chamfer:", round(row["chamfer_l1"], 6),
            "| F-score:", round(row["fscore_0_08"], 6)
        )

    del vggt, fused
    gc.collect()

    return rows


def plot_comparison(df, column, ylabel, filename):
    fig, ax = plt.subplots(figsize=(8, 5))

    for method in ["VGGT_only", "Hybrid"]:

        subset = df[
            df["method"] == method
        ].sort_values("image_count")

        ax.plot(
            subset["image_count"],
            subset[column],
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

    colmap = load_reference()

    ref_tree = cKDTree(colmap.points)

    OUTPUT.mkdir(parents=True)

    save_cloud(
        colmap,
        OUTPUT / "baseline_colmap_full_rgb.ply"
    )

    protocol = {
        "image_counts": COUNTS,
        "reference": "Full 100-camera COLMAP reconstruction",
        "reference_points": colmap.num_points,
        "independent_ground_truth": False,
        "hybrid_uses_reference_points": True,
        "distance_units": "COLMAP coordinate units",
        "stride": STRIDE,
        "confidence_percentile": PERCENTILE,
        "voxel_size": VOXEL,
        "gap_threshold": GAP,
        "support_multiplier": SUPPORT,
        "evaluation_thresholds": THRESHOLDS,
    }

    (OUTPUT / "experiment_protocol.json").write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8"
    )

    rows = []

    for n in COUNTS:

        print(f"\n===== CPU{n} GEOMETRY =====", flush=True)

        rows.extend(
            run_experiment(n, colmap, ref_tree)
        )

        # Preserve completed results after each dataset.
        pd.DataFrame(rows).to_csv(
            OUTPUT / "image_count_geometry_metrics.csv",
            index=False
        )

        print(f"CPU{n}: COMPLETED", flush=True)

    df = pd.DataFrame(rows)

    assert len(df) == 12

    plot_comparison(
        df, "chamfer_l1",
        "Chamfer L1 (COLMAP units)",
        "chamfer_comparison.png"
    )

    plot_comparison(
        df, "rmse",
        "Forward RMSE (COLMAP units)",
        "rmse_comparison.png"
    )

    plot_comparison(
        df, "fscore_0_08",
        "F-score at 0.08 COLMAP units",
        "fscore_comparison.png"
    )

    plot_comparison(
        df, "points",
        "Final point count",
        "point_count_comparison.png"
    )

    plot_comparison(
        df, "precision_0_08",
        "Precision at 0.08 COLMAP units",
        "precision_comparison.png"
    )

    plot_comparison(
        df, "recall_0_08",
        "Recall at 0.08 COLMAP units",
        "recall_comparison.png"
    )

    print("\n===== FINAL GEOMETRY RESULTS =====")

    print(df[[
        "image_count",
        "method",
        "points",
        "chamfer_l1",
        "rmse",
        "fscore_0_08"
    ]].to_string(index=False))

    print("\nIMAGE COUNT GEOMETRY: COMPLETED")
    print("Saved:", OUTPUT)


if __name__ == "__main__":
    main()
