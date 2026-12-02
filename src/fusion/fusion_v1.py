"""Fusion V1: Confidence-Guided Spatial Point Cloud Selection and Fusion.

Core Research Concept:
1. Classical SfM (COLMAP) achieves high geometric precision on textured features,
   but fails or leaves massive holes on untextured, low-contrast, or sparse surfaces.
2. Learned Multi-View Geometry (VGGT) infers dense 3D geometry even in low-texture
   indoor zones, with model-internal uncertainty/confidence logits.
3. Fusion V1 leverages genuinely available signals:
   - Evaluates empirical confidence distributions without naive [0, 1] assumptions.
   - Prunes unreliable / low-confidence VGGT points.
   - Spatial KD-Tree distance partitioning: classifies VGGT points into:
       a) Gap-filling points (d >= d_gap): restoring surfaces missed by COLMAP.
       b) Support / reinforcement points (d < d_gap): overlapping COLMAP geometry.
   - Applies dual or adaptive confidence gating to prevent noisy points from corrupting
     accurate COLMAP surfaces while maximizing structural completeness in empty regions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.spatial import cKDTree

from src.alignment.sim3 import Sim3Transform
from src.fusion.confidence import (
    ConfidenceDistribution,
    analyze_confidence,
)
from src.fusion.point_cloud import PointCloud


@dataclass
class FusionV1Report:
    """Comprehensive audit report for Confidence-Guided Fusion V1."""

    strategy: str
    num_colmap_input: int
    num_vggt_input: int
    vggt_pruned_low_confidence: int
    vggt_retained_after_conf: int
    gap_filling_points_added: int
    support_points_added: int
    final_fused_points: int
    colmap_retained_in_voxels: int
    vggt_retained_in_voxels: int
    voxel_size: float
    spatial_gap_threshold: float
    confidence_cutoff_used: float
    confidence_mode: str
    vggt_conf_distribution_raw: Dict[str, Any]
    vggt_conf_distribution_fused: Dict[str, Any]
    bbox_min: List[float]
    bbox_max: List[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: Union[str, Path]) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    def format_summary(self) -> str:
        lines = [
            "============================================================",
            "  FUSION V1 REPORT (CONFIDENCE-GUIDED SPATIAL SELECTION)",
            "============================================================",
            f"  Fusion Strategy:             {self.strategy}",
            f"  Voxel Grid Cell Size:        {self.voxel_size:.4f}",
            f"  Spatial Gap Threshold (d):   {self.spatial_gap_threshold:.4f}",
            f"  Confidence Cutoff:           {self.confidence_cutoff_used:.4f} (mode: {self.confidence_mode})",
            "------------------------------------------------------------",
            f"  COLMAP Input Points:         {self.num_colmap_input}",
            f"  VGGT Input Points:           {self.num_vggt_input}",
            f"  VGGT Pruned (Low Conf):      {self.vggt_pruned_low_confidence} ({self.vggt_pruned_low_confidence / max(1, self.num_vggt_input) * 100:.1f}%)",
            f"  VGGT Retained (High Conf):   {self.vggt_retained_after_conf} ({self.vggt_retained_after_conf / max(1, self.num_vggt_input) * 100:.1f}%)",
            f"    - Gap-Filling (d >= {self.spatial_gap_threshold:.2f}): {self.gap_filling_points_added}",
            f"    - Support / Overlap:       {self.support_points_added}",
            "------------------------------------------------------------",
            f"  Final Fused Points:          {self.final_fused_points}",
            f"    - From COLMAP:             {self.colmap_retained_in_voxels} ({self.colmap_retained_in_voxels / max(1, self.final_fused_points) * 100:.1f}%)",
            f"    - From VGGT:               {self.vggt_retained_in_voxels} ({self.vggt_retained_in_voxels / max(1, self.final_fused_points) * 100:.1f}%)",
            "============================================================",
        ]
        return "\n".join(lines)


def fuse_point_clouds_v1(
    colmap_pcd: PointCloud,
    vggt_pcd: PointCloud,
    transform: Sim3Transform,
    voxel_size: float = 0.05,
    confidence_threshold: Optional[float] = None,
    confidence_percentile: Optional[float] = 30.0,
    spatial_gap_threshold: float = 0.10,
    strategy: str = "adaptive_gap_fill",
    support_confidence_multiplier: float = 1.25,
) -> Tuple[PointCloud, FusionV1Report]:
    """Execute Fusion V1: Confidence-guided spatial selection and fusion.

    Args:
        colmap_pcd: PointCloud in COLMAP world coordinates.
        vggt_pcd: PointCloud in native VGGT world coordinates.
        transform: Sim3Transform mapping VGGT -> COLMAP frame.
        voxel_size: Size of cubic grid cells for post-selection deduplication.
        confidence_threshold: Absolute raw confidence cutoff.
        confidence_percentile: Percentile confidence cutoff (default 30.0: drops bottom 30%).
        spatial_gap_threshold: Distance d_gap (in COLMAP units) defining a spatial hole/gap.
        strategy: 'adaptive_gap_fill', 'prune_and_union', or 'gap_fill_only'.
        support_confidence_multiplier: Stricter factor for admitting VGGT points near COLMAP points.

    Returns:
        Tuple of (fused_pcd, report).
    """
    if not vggt_pcd.has_confidences or vggt_pcd.confidences is None:
        raise ValueError("VGGT point cloud must contain confidence scores for Fusion V1.")

    if voxel_size <= 0:
        raise ValueError(f"voxel_size must be positive, got {voxel_size}")

    if strategy not in ("adaptive_gap_fill", "prune_and_union", "gap_fill_only"):
        raise ValueError(f"Invalid strategy '{strategy}'")

    # 1. Inspect raw confidence distribution
    raw_conf = vggt_pcd.confidences
    raw_dist = analyze_confidence(raw_conf)

    # 2. Determine confidence cutoff
    if confidence_threshold is not None:
        base_cutoff = float(confidence_threshold)
        conf_mode = "absolute"
    else:
        p = 30.0 if confidence_percentile is None else float(confidence_percentile)
        base_cutoff = float(np.percentile(raw_conf, p))
        conf_mode = f"percentile_{p:.1f}"

    # 3. Transform VGGT points into COLMAP reference frame
    vggt_aligned = vggt_pcd.transform(transform)
    v_pts = vggt_aligned.points
    v_conf = vggt_aligned.confidences
    assert v_conf is not None

    # Step A: Base confidence filtering
    conf_mask = v_conf >= base_cutoff
    num_pruned_base = int(np.sum(~conf_mask))

    # Step B: Spatial distance analysis against COLMAP points via KD-Tree
    c_pts = colmap_pcd.points
    has_colmap = len(c_pts) > 0

    if has_colmap:
        colmap_tree = cKDTree(c_pts)
        # Query nearest distance for every VGGT point
        dists, _ = colmap_tree.query(v_pts, k=1, workers=1)
    else:
        dists = np.full(len(v_pts), np.inf)

    # Step C: Apply spatial strategy
    is_gap = dists >= spatial_gap_threshold
    is_support = ~is_gap

    selected_vggt_mask = np.zeros(len(v_pts), dtype=bool)

    if strategy == "prune_and_union":
        # Simply keep all VGGT points that pass base confidence
        selected_vggt_mask = conf_mask
        gap_count = int(np.sum(selected_vggt_mask & is_gap))
        support_count = int(np.sum(selected_vggt_mask & is_support))

    elif strategy == "gap_fill_only":
        # Only admit VGGT points in gaps where COLMAP has no coverage
        selected_vggt_mask = conf_mask & is_gap
        gap_count = int(np.sum(selected_vggt_mask))
        support_count = 0

    else:  # 'adaptive_gap_fill'
        # In gaps: require base confidence cutoff
        # In support regions: require stricter confidence (base_cutoff * multiplier)
        stricter_cutoff = base_cutoff * support_confidence_multiplier
        gap_mask = conf_mask & is_gap
        support_mask = (v_conf >= stricter_cutoff) & is_support

        selected_vggt_mask = gap_mask | support_mask
        gap_count = int(np.sum(gap_mask))
        support_count = int(np.sum(support_mask))

    retained_v_pts = v_pts[selected_vggt_mask]
    retained_v_conf = v_conf[selected_vggt_mask]
    retained_v_colors = vggt_aligned.colors[selected_vggt_mask] if vggt_aligned.has_colors and vggt_aligned.colors is not None else None
    retained_v_normals = vggt_aligned.normals[selected_vggt_mask] if vggt_aligned.has_normals and vggt_aligned.normals is not None else None

    # Step D: Spatial Union of COLMAP + Filtered VGGT
    N_c = len(c_pts)
    N_v_ret = len(retained_v_pts)

    if N_c == 0 and N_v_ret == 0:
        empty = PointCloud(points=np.zeros((0, 3)))
        report = FusionV1Report(
            strategy=strategy,
            num_colmap_input=0,
            num_vggt_input=len(v_pts),
            vggt_pruned_low_confidence=len(v_pts),
            vggt_retained_after_conf=0,
            gap_filling_points_added=0,
            support_points_added=0,
            final_fused_points=0,
            colmap_retained_in_voxels=0,
            vggt_retained_in_voxels=0,
            voxel_size=voxel_size,
            spatial_gap_threshold=spatial_gap_threshold,
            confidence_cutoff_used=base_cutoff,
            confidence_mode=conf_mode,
            vggt_conf_distribution_raw=raw_dist.to_dict(),
            vggt_conf_distribution_fused={},
            bbox_min=[0.0, 0.0, 0.0],
            bbox_max=[0.0, 0.0, 0.0],
        )
        return empty, report

    all_pts = np.vstack([c_pts, retained_v_pts]) if N_c > 0 and N_v_ret > 0 else (c_pts if N_c > 0 else retained_v_pts)
    all_source = np.concatenate([
        np.zeros(N_c, dtype=np.int32),
        np.ones(N_v_ret, dtype=np.int32),
    ]) if N_c > 0 and N_v_ret > 0 else (np.zeros(N_c, dtype=np.int32) if N_c > 0 else np.ones(N_v_ret, dtype=np.int32))

    all_conf = None
    if colmap_pcd.has_confidences or N_v_ret > 0:
        conf_c = colmap_pcd.confidences if colmap_pcd.has_confidences and colmap_pcd.confidences is not None else np.full(N_c, 10.0)
        all_conf = np.concatenate([conf_c, retained_v_conf]) if N_c > 0 and N_v_ret > 0 else (conf_c if N_c > 0 else retained_v_conf)

    all_colors = None
    if colmap_pcd.has_colors or (retained_v_colors is not None):
        col_c = colmap_pcd.colors if colmap_pcd.has_colors and colmap_pcd.colors is not None else np.full((N_c, 3), 0.5)
        col_v = retained_v_colors if retained_v_colors is not None else np.full((N_v_ret, 3), 0.5)
        all_colors = np.vstack([col_c, col_v]) if N_c > 0 and N_v_ret > 0 else (col_c if N_c > 0 else col_v)

    all_normals = None
    if colmap_pcd.has_normals or (retained_v_normals is not None):
        norm_c = colmap_pcd.normals if colmap_pcd.has_normals and colmap_pcd.normals is not None else np.zeros((N_c, 3))
        norm_v = retained_v_normals if retained_v_normals is not None else np.zeros((N_v_ret, 3))
        all_normals = np.vstack([norm_c, norm_v]) if N_c > 0 and N_v_ret > 0 else (norm_c if N_c > 0 else norm_v)

    # Step E: Voxel Deduplication (Priority: COLMAP)
    voxel_coords = np.floor(all_pts / voxel_size).astype(np.int64)
    voxel_dict: Dict[Tuple[int, int, int], List[int]] = {}
    for idx, coord in enumerate(voxel_coords):
        key = (int(coord[0]), int(coord[1]), int(coord[2]))
        if key not in voxel_dict:
            voxel_dict[key] = []
        voxel_dict[key].append(idx)

    final_pts = []
    final_sources = []
    final_colors = [] if all_colors is not None else None
    final_conf = [] if all_conf is not None else None
    final_normals = [] if all_normals is not None else None

    colmap_voxel_count = 0
    vggt_voxel_count = 0

    for key, indices in voxel_dict.items():
        sub_sources = all_source[indices]
        has_c = np.any(sub_sources == 0)

        if has_c:
            chosen = [i for i in indices if all_source[i] == 0]
            colmap_voxel_count += 1
            src_tag = 0
        else:
            chosen = indices
            vggt_voxel_count += 1
            src_tag = 1

        centroid = np.mean(all_pts[chosen], axis=0)
        final_pts.append(centroid)
        final_sources.append(src_tag)

        if final_colors is not None and all_colors is not None:
            final_colors.append(np.mean(all_colors[chosen], axis=0))

        if final_conf is not None and all_conf is not None:
            final_conf.append(np.max(all_conf[chosen]))

        if final_normals is not None and all_normals is not None:
            avg_n = np.mean(all_normals[chosen], axis=0)
            norm = np.linalg.norm(avg_n)
            final_normals.append(avg_n / norm if norm > 0 else avg_n)

    pts_arr = np.array(final_pts, dtype=np.float64)
    colors_arr = np.array(final_colors, dtype=np.float64) if final_colors is not None else None
    conf_arr = np.array(final_conf, dtype=np.float64) if final_conf is not None else None
    normals_arr = np.array(final_normals, dtype=np.float64) if final_normals is not None else None
    sources_arr = np.array(final_sources, dtype=np.int32)

    fused_pcd = PointCloud(
        points=pts_arr,
        colors=colors_arr,
        normals=normals_arr,
        confidences=conf_arr,
        source_ids=sources_arr,
        metadata={
            "fusion_type": "Fusion_V1",
            "strategy": strategy,
            "voxel_size": voxel_size,
            "spatial_gap_threshold": spatial_gap_threshold,
            "confidence_cutoff": base_cutoff,
        },
    )

    b_min, b_max = fused_pcd.bounding_box
    fused_conf_dist = analyze_confidence(conf_arr) if conf_arr is not None else None

    report = FusionV1Report(
        strategy=strategy,
        num_colmap_input=N_c,
        num_vggt_input=len(v_pts),
        vggt_pruned_low_confidence=len(v_pts) - N_v_ret,
        vggt_retained_after_conf=N_v_ret,
        gap_filling_points_added=gap_count,
        support_points_added=support_count,
        final_fused_points=len(pts_arr),
        colmap_retained_in_voxels=colmap_voxel_count,
        vggt_retained_in_voxels=vggt_voxel_count,
        voxel_size=voxel_size,
        spatial_gap_threshold=spatial_gap_threshold,
        confidence_cutoff_used=base_cutoff,
        confidence_mode=conf_mode,
        vggt_conf_distribution_raw=raw_dist.to_dict(),
        vggt_conf_distribution_fused=fused_conf_dist.to_dict() if fused_conf_dist else {},
        bbox_min=b_min.tolist(),
        bbox_max=b_max.tolist(),
    )

    return fused_pcd, report
