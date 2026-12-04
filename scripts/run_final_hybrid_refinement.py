
"""Final hybrid mesh cleaning and point-supported refinement."""

import copy
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import open3d as o3d
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluate_vggt_image_count_geometry import evaluate_geometry

N = 50
SEED = 42
SAMPLES = 100000
SUPPORT_THRESHOLD = 0.08

OUTPUT = ROOT / "outputs/final_hybrid_refinement_cpu50"

SOURCE = (
    ROOT / "outputs/restricted_input_fusion"
    / f"cpu{N}"
)

ORIGINAL = (
    ROOT / "outputs/image_count_poisson"
    / f"cpu{N}/Restricted_Hybrid/poisson_rgb.ply"
)

REFERENCE = (
    ROOT / "outputs/vggt_image_count_geometry"
    / "baseline_colmap_full_rgb.ply"
)


def load_cloud(path):
    assert path.is_file(), path

    cloud = o3d.io.read_point_cloud(str(path))

    assert len(cloud.points) > 0
    assert np.isfinite(
        np.asarray(cloud.points)
    ).all()

    return cloud


def clean_mesh(mesh):

    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()

    return mesh


def evaluate_mesh(
    name,
    mesh,
    reference,
    ref_tree,
    original_points,
    original_tree,
    cleaned_tree,
    heldout
):

    start = perf_counter()

    assert len(mesh.triangles) > 0
    assert mesh.has_vertex_colors()

    assert np.isfinite(
        np.asarray(mesh.vertices)
    ).all()

    assert np.isfinite(
        np.asarray(mesh.vertex_colors)
    ).all()

    o3d.utility.random.seed(SEED)

    sampled = mesh.sample_points_uniformly(
        number_of_points=SAMPLES
    )

    points = np.asarray(sampled.points)

    metrics = evaluate_geometry(
        points,
        reference,
        ref_tree
    )

    original_dist, _ = original_tree.query(
        points, workers=2
    )

    cleaned_dist, _ = cleaned_tree.query(
        points, workers=2
    )

    sample_tree = cKDTree(points)

    heldout_dist, _ = sample_tree.query(
        heldout, workers=2
    )

    input_dist, _ = sample_tree.query(
        original_points, workers=2
    )

    _, counts, _ = (
        mesh.cluster_connected_triangles()
    )

    counts = np.asarray(counts)

    result = {
        "method": name,
        "vertices": len(mesh.vertices),
        "triangles": len(mesh.triangles),
        "surface_area": float(
            mesh.get_surface_area()
        ),
        "connected_components": len(counts),
        "largest_component_pct": float(
            100 * counts.max() /
            len(mesh.triangles)
        ),
        "original_input_support_0_08": float(
            np.mean(original_dist <= 0.08)
        ),
        "cleaned_input_support_0_08": float(
            np.mean(cleaned_dist <= 0.08)
        ),
        "unsupported_fraction_0_08": float(
            np.mean(original_dist > 0.08)
        ),
        "original_input_coverage_0_08": float(
            np.mean(input_dist <= 0.08)
        ),
        "heldout_recall_0_08": float(
            np.mean(heldout_dist <= 0.08)
        ),
        "has_rgb": bool(mesh.has_vertex_colors()),
        **metrics,
        "runtime_seconds": perf_counter() - start
    }

    path = OUTPUT / f"{name}.ply"

    assert o3d.io.write_triangle_mesh(
        str(path), mesh
    )

    print(f"\n===== {name.upper()} =====")

    for key in [
        "vertices",
        "triangles",
        "chamfer_l1",
        "fscore_0_08",
        "original_input_support_0_08",
        "original_input_coverage_0_08",
        "heldout_recall_0_08"
    ]:
        print(key, ":", result[key])

    return result


def main():

    assert not OUTPUT.exists(), OUTPUT

    original_cloud = load_cloud(
        SOURCE / "restricted_hybrid_rgb.ply"
    )

    assert len(original_cloud.points) == 33252
    assert original_cloud.has_colors()

    original_points = np.asarray(
        original_cloud.points
    ).copy()

    cleaned, indices = (
        original_cloud.remove_statistical_outlier(
            nb_neighbors=20,
            std_ratio=1.5
        )
    )

    assert len(cleaned.points) > 0
    assert cleaned.has_colors()

    print("Original points:", len(original_points))
    print("Cleaned points:", len(cleaned.points))
    print(
        "Removed points:",
        len(original_points) - len(cleaned.points)
    )

    print(
        "Cleaned bounding box:",
        np.ptp(
            np.asarray(cleaned.points),
            axis=0
        )
    )

    reference = np.asarray(
        load_cloud(REFERENCE).points
    ).copy()

    heldout = np.asarray(
        load_cloud(
            SOURCE / "heldout_reference_rgb.ply"
        ).points
    ).copy()

    assert len(reference) == 43188
    assert len(heldout) == 890

    ref_tree = cKDTree(reference)
    original_tree = cKDTree(original_points)

    cleaned_tree = cKDTree(
        np.asarray(cleaned.points)
    )

    OUTPUT.mkdir(parents=True)

    assert o3d.io.write_point_cloud(
        str(OUTPUT / "cleaned_hybrid_rgb.ply"),
        cleaned
    )

    np.save(
        OUTPUT / "retained_point_indices.npy",
        np.asarray(indices)
    )

    original_mesh = o3d.io.read_triangle_mesh(
        str(ORIGINAL)
    )

    original_mesh.compute_vertex_normals()

    rows = []

    def evaluate(name, mesh):

        row = evaluate_mesh(
            name,
            mesh,
            reference,
            ref_tree,
            original_points,
            original_tree,
            cleaned_tree,
            heldout
        )

        rows.append(row)

        pd.DataFrame(rows).to_csv(
            OUTPUT / "refinement_metrics.csv",
            index=False
        )

    evaluate("original", original_mesh)

    print("\nEstimating cleaned normals...")

    cleaned.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=0.10,
            max_nn=30
        )
    )

    cleaned.orient_normals_consistent_tangent_plane(
        30
    )

    assert np.isfinite(
        np.asarray(cleaned.normals)
    ).all()

    print("Running cleaned Poisson reconstruction...")

    mesh, densities = (
        o3d.geometry.TriangleMesh
        .create_from_point_cloud_poisson(
            cleaned,
            depth=8,
            n_threads=4
        )
    )

    densities = np.asarray(densities)

    cutoff = float(
        np.quantile(densities, 0.01)
    )

    mesh.remove_vertices_by_mask(
        densities < cutoff
    )

    mesh = clean_mesh(mesh)

    evaluate("cleaned_poisson", mesh)

    vertices = np.asarray(mesh.vertices)

    distances, _ = cleaned_tree.query(
        vertices,
        workers=2
    )

    for name, threshold in [
        ("cleaned_d08", 0.08),
        ("cleaned_d12", 0.12),
        ("cleaned_d16", 0.16),
        ("cleaned_d20", 0.20)
    ]:

        refined = copy.deepcopy(mesh)

        refined.remove_vertices_by_mask(
            distances > threshold
        )

        refined = clean_mesh(refined)

        evaluate(name, refined)

    assert len(rows) == 6

    df = pd.DataFrame(rows)

    original_area = float(
        df.loc[
            df["method"] == "original",
            "surface_area"
        ].iloc[0]
    )

    df["area_retained_pct"] = (
        100 * df["surface_area"] /
        original_area
    )

    df.to_csv(
        OUTPUT / "refinement_metrics.csv",
        index=False
    )

    protocol = {
        "image_count": N,
        "original_points": len(original_points),
        "cleaned_points": len(cleaned.points),
        "outlier_neighbors": 20,
        "outlier_std_ratio": 1.5,
        "poisson_depth": 8,
        "normal_radius": 0.10,
        "normal_max_nn": 30,
        "normal_orientation_k": 30,
        "density_trim_quantile": 0.01,
        "density_cutoff": cutoff,
        "refinement_thresholds": [
            0.08, 0.12, 0.16, 0.20
        ],
        "samples_per_mesh": SAMPLES,
        "seed": SEED,
        "independent_ground_truth": False,
        "distance_units": "COLMAP coordinate units"
    }

    (OUTPUT / "experiment_protocol.json").write_text(
        json.dumps(protocol, indent=2),
        encoding="utf-8"
    )

    print("\n===== FINAL REFINEMENT RESULTS =====")

    print(df[[
        "method",
        "triangles",
        "chamfer_l1",
        "fscore_0_08",
        "original_input_support_0_08",
        "original_input_coverage_0_08",
        "heldout_recall_0_08",
        "area_retained_pct"
    ]].round(5).to_string(index=False))

    print("\nFINAL HYBRID REFINEMENT: COMPLETED")
    print("Saved:", OUTPUT)


if __name__ == "__main__":
    main()
