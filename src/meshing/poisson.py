"""Screened Poisson meshing, outlier filtering, refinement, and RGB transfer.

Consolidates the surface reconstruction and refinement operations validated across
the Gerrard Hall experimental pipeline into reusable, tested library functions.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

logger = logging.getLogger(__name__)


@dataclass
class OutlierRemovalReport:
    """Summary of statistical outlier removal on an Open3D point cloud."""

    input_points: int
    retained_points: int
    removed_points: int
    nb_neighbors: int
    std_ratio: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PoissonReconstructionReport:
    """Audit report for Screened Poisson surface reconstruction and trimming."""

    input_points: int
    poisson_depth: int
    poisson_scale: float
    linear_fit: bool
    normal_radius: float
    normal_max_nn: int
    normal_orientation_k: int
    density_trim_quantile: float
    density_cutoff: float
    raw_vertices: int
    raw_triangles: int
    final_vertices: int
    final_triangles: int
    surface_area: float
    watertight: bool
    normal_runtime_seconds: float
    mesh_runtime_seconds: float
    total_runtime_seconds: float

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: Union[str, Path]) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


@dataclass
class MeshRefinementReport:
    """Audit report for point-supported refinement and connected-component cleaning."""

    input_vertices: int
    input_triangles: int
    final_vertices: int
    final_triangles: int
    point_support_threshold: Optional[float]
    min_component_triangles: int
    removed_component_triangles: int
    connected_components: int
    largest_component_pct: float
    surface_area: float
    surface_area_retained_pct: float
    watertight: bool
    has_rgb: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: Union[str, Path]) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def clean_triangle_mesh(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    """Remove duplicate/degenerate geometry, prune unreferenced vertices, and recompute normals."""
    mesh.remove_duplicated_vertices()
    mesh.remove_duplicated_triangles()
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


def remove_statistical_outliers(
    pcd: o3d.geometry.PointCloud,
    nb_neighbors: int = 20,
    std_ratio: float = 1.5,
) -> Tuple[o3d.geometry.PointCloud, np.ndarray, OutlierRemovalReport]:
    """Apply statistical outlier removal while preserving colors and finiteness checks."""
    points = np.asarray(pcd.points)
    if len(points) == 0:
        raise ValueError("Cannot run statistical outlier removal on an empty point cloud.")
    if not np.isfinite(points).all():
        raise ValueError("Input point cloud contains non-finite coordinates.")

    cleaned, indices = pcd.remove_statistical_outlier(
        nb_neighbors=nb_neighbors,
        std_ratio=std_ratio,
    )
    retained_idx = np.asarray(indices, dtype=np.int64)
    if len(cleaned.points) == 0:
        raise RuntimeError("Statistical outlier removal pruned all points.")

    report = OutlierRemovalReport(
        input_points=len(points),
        retained_points=len(cleaned.points),
        removed_points=len(points) - len(cleaned.points),
        nb_neighbors=nb_neighbors,
        std_ratio=std_ratio,
    )
    return cleaned, retained_idx, report


def reconstruct_poisson_mesh(
    pcd: o3d.geometry.PointCloud,
    depth: int = 8,
    scale: float = 1.1,
    linear_fit: bool = False,
    n_threads: int = 4,
    density_trim_quantile: float = 0.01,
    crop_to_bbox: bool = False,
    normal_radius: float = 0.10,
    normal_max_nn: int = 30,
    normal_orientation_k: int = 30,
) -> Tuple[o3d.geometry.TriangleMesh, PoissonReconstructionReport]:
    """Estimate consistent normals and build a Screened Poisson triangle mesh."""
    points = np.asarray(pcd.points)
    if len(points) < 30:
        raise ValueError(f"Insufficient points for Poisson meshing: {len(points)} < 30.")
    if not np.isfinite(points).all():
        raise ValueError("Input point cloud contains non-finite coordinates.")

    work_pcd = copy.deepcopy(pcd)
    total_start = perf_counter()

    work_pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=normal_radius,
            max_nn=normal_max_nn,
        )
    )
    if normal_orientation_k > 0 and len(points) > normal_orientation_k:
        work_pcd.orient_normals_consistent_tangent_plane(normal_orientation_k)
    work_pcd.normalize_normals()

    normals = np.asarray(work_pcd.normals)
    if not np.isfinite(normals).all():
        raise ValueError("Computed normals contain non-finite values.")

    normal_time = perf_counter() - total_start
    mesh_start = perf_counter()

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        work_pcd,
        depth=depth,
        scale=scale,
        linear_fit=linear_fit,
        n_threads=n_threads,
    )

    raw_vertices = len(mesh.vertices)
    raw_triangles = len(mesh.triangles)

    densities_arr = np.asarray(densities, dtype=np.float64)
    density_cutoff = 0.0
    if density_trim_quantile > 0.0 and len(densities_arr) > 0:
        density_cutoff = float(np.quantile(densities_arr, density_trim_quantile))
        mesh.remove_vertices_by_mask(densities_arr < density_cutoff)

    if crop_to_bbox:
        mesh = mesh.crop(work_pcd.get_axis_aligned_bounding_box())

    mesh = clean_triangle_mesh(mesh)
    mesh_time = perf_counter() - mesh_start

    if len(mesh.triangles) == 0:
        raise RuntimeError("Poisson surface reconstruction produced an empty mesh.")

    report = PoissonReconstructionReport(
        input_points=len(points),
        poisson_depth=depth,
        poisson_scale=scale,
        linear_fit=linear_fit,
        normal_radius=normal_radius,
        normal_max_nn=normal_max_nn,
        normal_orientation_k=normal_orientation_k,
        density_trim_quantile=density_trim_quantile,
        density_cutoff=density_cutoff,
        raw_vertices=raw_vertices,
        raw_triangles=raw_triangles,
        final_vertices=len(mesh.vertices),
        final_triangles=len(mesh.triangles),
        surface_area=float(mesh.get_surface_area()),
        watertight=bool(mesh.is_watertight()),
        normal_runtime_seconds=normal_time,
        mesh_runtime_seconds=mesh_time,
        total_runtime_seconds=perf_counter() - total_start,
    )
    logger.info(
        "Poisson reconstruction complete: %d vertices, %d triangles (watertight=%s)",
        report.final_vertices,
        report.final_triangles,
        report.watertight,
    )
    return mesh, report


def refine_mesh_point_support(
    mesh: o3d.geometry.TriangleMesh,
    support_points: np.ndarray,
    max_distance: float = 0.08,
) -> o3d.geometry.TriangleMesh:
    """Prune mesh vertices further than ``max_distance`` from the supporting point cloud."""
    if max_distance <= 0.0:
        raise ValueError(f"max_distance must be positive, got {max_distance}")

    pts = np.asarray(support_points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0:
        raise ValueError("support_points must be a non-empty (N, 3) array.")

    refined = copy.deepcopy(mesh)
    vertices = np.asarray(refined.vertices)
    if len(vertices) == 0:
        raise ValueError("Cannot refine an empty mesh.")

    tree = cKDTree(pts)
    distances, _ = tree.query(vertices, workers=1)
    refined.remove_vertices_by_mask(distances > max_distance)
    refined = clean_triangle_mesh(refined)
    if len(refined.triangles) == 0:
        raise RuntimeError(f"Point-supported refinement at threshold {max_distance} removed all triangles.")
    return refined


def clean_mesh_components(
    mesh: o3d.geometry.TriangleMesh,
    min_triangles: int = 50,
) -> Tuple[o3d.geometry.TriangleMesh, int]:
    """Remove small disconnected triangle components below ``min_triangles``."""
    if min_triangles < 1:
        raise ValueError(f"min_triangles must be >= 1, got {min_triangles}")

    cleaned = copy.deepcopy(mesh)
    labels, counts, _ = cleaned.cluster_connected_triangles()
    labels_arr = np.asarray(labels)
    counts_arr = np.asarray(counts)

    remove_mask = counts_arr[labels_arr] < min_triangles
    removed_triangles = int(remove_mask.sum())
    if removed_triangles >= len(cleaned.triangles):
        raise RuntimeError(
            f"Connected-component cleaning (min_triangles={min_triangles}) would remove all triangles."
        )

    if removed_triangles > 0:
        cleaned.remove_triangles_by_mask(remove_mask)
        cleaned.remove_unreferenced_vertices()
        cleaned.compute_vertex_normals()

    return cleaned, removed_triangles


def refine_and_clean_mesh(
    mesh: o3d.geometry.TriangleMesh,
    support_points: Optional[np.ndarray] = None,
    point_support_threshold: Optional[float] = 0.08,
    min_component_triangles: int = 50,
) -> Tuple[o3d.geometry.TriangleMesh, MeshRefinementReport]:
    """Run point-supported vertex pruning followed by connected-component cleaning."""
    input_vertices = len(mesh.vertices)
    input_triangles = len(mesh.triangles)
    original_area = float(mesh.get_surface_area()) if input_triangles > 0 else 0.0

    current = copy.deepcopy(mesh)
    if point_support_threshold is not None:
        if support_points is None:
            raise ValueError("support_points must be provided when point_support_threshold is set.")
        current = refine_mesh_point_support(
            current,
            support_points=support_points,
            max_distance=point_support_threshold,
        )

    removed_comp_tris = 0
    if min_component_triangles > 1:
        current, removed_comp_tris = clean_mesh_components(
            current,
            min_triangles=min_component_triangles,
        )

    _, final_counts, _ = current.cluster_connected_triangles()
    final_counts_arr = np.asarray(final_counts)
    final_area = float(current.get_surface_area())

    report = MeshRefinementReport(
        input_vertices=input_vertices,
        input_triangles=input_triangles,
        final_vertices=len(current.vertices),
        final_triangles=len(current.triangles),
        point_support_threshold=point_support_threshold,
        min_component_triangles=min_component_triangles,
        removed_component_triangles=removed_comp_tris,
        connected_components=int(len(final_counts_arr)),
        largest_component_pct=(
            float(100.0 * final_counts_arr.max() / len(current.triangles))
            if len(current.triangles) > 0 and len(final_counts_arr) > 0
            else 0.0
        ),
        surface_area=final_area,
        surface_area_retained_pct=(
            float(100.0 * final_area / original_area) if original_area > 0 else 0.0
        ),
        watertight=bool(current.is_watertight()),
        has_rgb=bool(current.has_vertex_colors()),
    )
    return current, report


def transfer_rgb_to_mesh(
    mesh: o3d.geometry.TriangleMesh,
    points: np.ndarray,
    colors: np.ndarray,
    confidences: Optional[np.ndarray] = None,
    k: int = 5,
    max_distance: float = 0.15,
    fallback_gray: float = 0.65,
) -> o3d.geometry.TriangleMesh:
    """Transfer RGB vertex colors onto a triangle mesh via inverse-distance (and optional confidence) weighting."""
    pts = np.asarray(points, dtype=np.float64)
    cols = np.asarray(colors, dtype=np.float64)
    if cols.max(initial=0.0) > 1.0:
        cols = cols / 255.0

    if pts.shape != cols.shape or pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError("points and colors must both have shape (N, 3).")
    if len(pts) == 0:
        raise ValueError("Cannot transfer RGB colors from an empty point cloud.")

    conf = (
        np.ones(len(pts), dtype=np.float64)
        if confidences is None
        else np.asarray(confidences, dtype=np.float64).reshape(-1)
    )
    if len(conf) != len(pts):
        raise ValueError("confidences length must match points.")

    k_eff = min(k, len(pts))
    tree = cKDTree(pts)

    colored_mesh = copy.deepcopy(mesh)
    vertices = np.asarray(colored_mesh.vertices)
    if len(vertices) == 0:
        raise ValueError("Cannot transfer colors onto an empty mesh.")

    distances, indices = tree.query(vertices, k=k_eff, workers=1)
    if k_eff == 1:
        distances = distances[:, None]
        indices = indices[:, None]

    valid = distances <= max_distance
    weights = np.where(
        valid,
        np.maximum(conf[indices], 0.0) / np.maximum(distances, 1e-6),
        0.0,
    )
    weight_sum = weights.sum(axis=1)
    supported = weight_sum > 0

    vertex_colors = np.full((len(vertices), 3), fallback_gray, dtype=np.float64)
    vertex_colors[supported] = (
        (cols[indices[supported]] * weights[supported, :, None]).sum(axis=1)
        / weight_sum[supported, None]
    )
    vertex_colors = np.clip(vertex_colors, 0.0, 1.0)

    colored_mesh.vertex_colors = o3d.utility.Vector3dVector(vertex_colors)
    colored_mesh.compute_vertex_normals()
    return colored_mesh
