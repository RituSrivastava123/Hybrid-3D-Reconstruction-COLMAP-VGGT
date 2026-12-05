"""Reference-consistency geometric evaluation for point clouds and meshes.

Methodological Note:
--------------------
When evaluating against COLMAP sparse/reference geometry, metrics measure
reference consistency in COLMAP coordinate units rather than independent
metric ground-truth accuracy. All exported reports explicitly tag
``independent_ground_truth = False`` and ``evaluation_type = "reference_consistency_proxy"``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree


DEFAULT_THRESHOLDS: Tuple[float, ...] = (0.04, 0.08, 0.10, 0.20)


@dataclass
class MeshEvaluationReport:
    """Structured geometric evaluation report for a reconstructed triangle mesh."""

    model_name: str
    vertices: int
    triangles: int
    sampled_points: int
    reference_points: int
    surface_area: float
    connected_components: int
    largest_component_pct: float
    watertight: bool
    has_rgb: bool
    metrics: Dict[str, Any]
    surface_support: Optional[float] = None
    input_coverage: Optional[float] = None
    heldout_recall: Optional[float] = None
    support_threshold: float = 0.08
    independent_ground_truth: bool = False
    distance_units: str = "COLMAP coordinate units"
    evaluation_type: str = "reference_consistency_proxy"

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        metrics = data.pop("metrics")
        data.update(metrics)
        return data

    def save_json(self, path: Union[str, Path]) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def evaluate_point_cloud_geometry(
    points: np.ndarray,
    reference: np.ndarray,
    ref_tree: Optional[cKDTree] = None,
    thresholds: Iterable[float] = DEFAULT_THRESHOLDS,
) -> Dict[str, Any]:
    """Compute directional and symmetric reference-consistency metrics between two point sets."""
    pts = np.asarray(points, dtype=np.float64)
    ref = np.asarray(reference, dtype=np.float64)

    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise ValueError("points must be a non-empty (N, 3) array.")
    if ref.ndim != 2 or ref.shape[1] != 3 or len(ref) == 0:
        raise ValueError("reference must be a non-empty (M, 3) array.")
    if not np.isfinite(pts).all() or not np.isfinite(ref).all():
        raise ValueError("Input arrays must be finite.")

    target_tree = ref_tree if ref_tree is not None else cKDTree(ref)
    pred_tree = cKDTree(pts)

    forward, _ = target_tree.query(pts, k=1, workers=1)
    backward, _ = pred_tree.query(ref, k=1, workers=1)

    result: Dict[str, Any] = {
        "points": int(len(pts)),
        "reference_points": int(len(ref)),
        "mesh_to_reference_mean": float(forward.mean()),
        "reference_to_mesh_mean": float(backward.mean()),
        "chamfer_l1": float(forward.mean() + backward.mean()),
        "rmse": float(np.sqrt(np.mean(forward ** 2))),
        "reverse_rmse": float(np.sqrt(np.mean(backward ** 2))),
        "median_distance": float(np.median(forward)),
        "p95_distance": float(np.percentile(forward, 95)),
    }

    for threshold in thresholds:
        precision = float(np.mean(forward <= threshold))
        recall = float(np.mean(backward <= threshold))
        fscore = (
            2.0 * precision * recall / (precision + recall)
            if (precision + recall) > 0.0
            else 0.0
        )
        tag = str(threshold).replace(".", "_")
        result[f"precision_{tag}"] = precision
        result[f"recall_{tag}"] = recall
        result[f"fscore_{tag}"] = fscore

    return result


def evaluate_mesh_geometry(
    mesh: o3d.geometry.TriangleMesh,
    reference_points: np.ndarray,
    model_name: str = "reconstructed_mesh",
    input_points: Optional[np.ndarray] = None,
    heldout_points: Optional[np.ndarray] = None,
    sample_count: int = 100000,
    seed: int = 42,
    thresholds: Iterable[float] = DEFAULT_THRESHOLDS,
    support_threshold: float = 0.08,
) -> MeshEvaluationReport:
    """Uniformly sample a triangle mesh and evaluate reference-consistency and support coverage."""
    if len(mesh.triangles) == 0 or len(mesh.vertices) == 0:
        raise ValueError("Cannot evaluate an empty mesh.")
    vertices = np.asarray(mesh.vertices)
    if not np.isfinite(vertices).all():
        raise ValueError("Mesh vertices contain non-finite values.")

    o3d.utility.random.seed(seed)
    sampled = mesh.sample_points_uniformly(number_of_points=sample_count)
    sampled_pts = np.asarray(sampled.points, dtype=np.float64)

    ref_arr = np.asarray(reference_points, dtype=np.float64)
    metrics = evaluate_point_cloud_geometry(
        sampled_pts,
        ref_arr,
        thresholds=thresholds,
    )

    sample_tree = cKDTree(sampled_pts)
    surface_support = None
    input_coverage = None
    if input_points is not None:
        in_arr = np.asarray(input_points, dtype=np.float64)
        if len(in_arr) > 0:
            in_tree = cKDTree(in_arr)
            support_dist, _ = in_tree.query(sampled_pts, workers=1)
            coverage_dist, _ = sample_tree.query(in_arr, workers=1)
            surface_support = float(np.mean(support_dist <= support_threshold))
            input_coverage = float(np.mean(coverage_dist <= support_threshold))

    heldout_recall = None
    if heldout_points is not None:
        held_arr = np.asarray(heldout_points, dtype=np.float64)
        if len(held_arr) > 0:
            held_dist, _ = sample_tree.query(held_arr, workers=1)
            heldout_recall = float(np.mean(held_dist <= support_threshold))

    _, counts, _ = mesh.cluster_connected_triangles()
    counts_arr = np.asarray(counts)

    return MeshEvaluationReport(
        model_name=model_name,
        vertices=int(len(mesh.vertices)),
        triangles=int(len(mesh.triangles)),
        sampled_points=int(len(sampled_pts)),
        reference_points=int(len(ref_arr)),
        surface_area=float(mesh.get_surface_area()),
        connected_components=int(len(counts_arr)),
        largest_component_pct=(
            float(100.0 * counts_arr.max() / len(mesh.triangles))
            if len(counts_arr) > 0
            else 0.0
        ),
        watertight=bool(mesh.is_watertight()),
        has_rgb=bool(mesh.has_vertex_colors()),
        metrics=metrics,
        surface_support=surface_support,
        input_coverage=input_coverage,
        heldout_recall=heldout_recall,
        support_threshold=support_threshold,
    )
