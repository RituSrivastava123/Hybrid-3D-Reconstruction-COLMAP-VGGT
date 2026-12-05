"""Unit tests for Screened Poisson meshing, refinement, RGB transfer, and geometric evaluation."""

from __future__ import annotations

import numpy as np
import open3d as o3d
import pytest

from src.evaluation.geometry import (
    evaluate_mesh_geometry,
    evaluate_point_cloud_geometry,
)
from src.meshing.poisson import (
    reconstruct_poisson_mesh,
    refine_and_clean_mesh,
    remove_statistical_outliers,
    transfer_rgb_to_mesh,
)


def _make_sphere_point_cloud(num_points: int = 800, radius: float = 1.0, seed: int = 42) -> o3d.geometry.PointCloud:
    rng = np.random.RandomState(seed)
    pts = rng.normal(size=(num_points, 3))
    pts = pts / np.linalg.norm(pts, axis=1, keepdims=True) * radius
    colors = np.clip((pts + radius) / (2.0 * radius), 0.0, 1.0)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    return pcd


def test_statistical_outlier_removal_removes_far_points():
    pcd = _make_sphere_point_cloud(num_points=400, radius=1.0)
    pts = np.asarray(pcd.points)
    cols = np.asarray(pcd.colors)
    # Append 5 extreme outliers
    outliers = np.array([[20.0, 20.0, 20.0], [-25.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, -35.0], [18.0, -18.0, 18.0]])
    out_cols = np.ones_like(outliers) * 0.5
    combined = o3d.geometry.PointCloud()
    combined.points = o3d.utility.Vector3dVector(np.vstack([pts, outliers]))
    combined.colors = o3d.utility.Vector3dVector(np.vstack([cols, out_cols]))

    cleaned, idx, report = remove_statistical_outliers(combined, nb_neighbors=15, std_ratio=1.5)
    assert report.input_points == 405
    assert report.removed_points >= 5
    assert len(cleaned.points) == len(idx)
    assert np.max(np.linalg.norm(np.asarray(cleaned.points), axis=1)) < 5.0


def test_poisson_refinement_and_evaluation_roundtrip(tmp_path):
    pcd = _make_sphere_point_cloud(num_points=800, radius=1.0)
    mesh, poisson_report = reconstruct_poisson_mesh(
        pcd,
        depth=5,
        density_trim_quantile=0.01,
        normal_radius=0.4,
        normal_max_nn=30,
        normal_orientation_k=20,
    )
    assert poisson_report.final_vertices > 0
    assert poisson_report.final_triangles > 0

    refined, refine_report = refine_and_clean_mesh(
        mesh,
        support_points=np.asarray(pcd.points),
        point_support_threshold=0.25,
        min_component_triangles=10,
    )
    assert refine_report.final_triangles > 0
    assert refine_report.connected_components >= 1

    # Transfer RGB colors explicitly and verify vertex colors remain bounded in [0, 1]
    colored = transfer_rgb_to_mesh(
        refined,
        points=np.asarray(pcd.points),
        colors=np.asarray(pcd.colors),
        k=5,
        max_distance=0.35,
    )
    assert colored.has_vertex_colors()
    vcols = np.asarray(colored.vertex_colors)
    assert vcols.min() >= 0.0 and vcols.max() <= 1.0

    eval_report = evaluate_mesh_geometry(
        mesh=colored,
        reference_points=np.asarray(pcd.points),
        model_name="synthetic_sphere",
        input_points=np.asarray(pcd.points),
        heldout_points=np.asarray(pcd.points)[:50],
        sample_count=5000,
        seed=42,
        thresholds=(0.08, 0.20),
        support_threshold=0.20,
    )
    assert eval_report.independent_ground_truth is False
    assert eval_report.distance_units == "COLMAP coordinate units"
    assert eval_report.metrics["chamfer_l1"] < 0.15
    assert eval_report.surface_support is not None and eval_report.surface_support > 0.9
    assert eval_report.heldout_recall is not None and eval_report.heldout_recall > 0.9

    json_path = tmp_path / "eval.json"
    eval_report.save_json(json_path)
    assert json_path.is_file()


def test_evaluate_point_cloud_geometry_identical_clouds():
    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    res = evaluate_point_cloud_geometry(pts, pts, thresholds=(0.04, 0.08))
    assert res["chamfer_l1"] == pytest.approx(0.0)
    assert res["rmse"] == pytest.approx(0.0)
    assert res["fscore_0_08"] == pytest.approx(1.0)
