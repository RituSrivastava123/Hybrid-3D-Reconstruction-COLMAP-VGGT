"""Fusion V0: Spatial Union and Voxel-Based Deduplication.

Methodology:
1. Applies recovered Sim(3) transformation to align VGGT point cloud into COLMAP reference frame.
2. Forms a joint spatial union of COLMAP and VGGT 3D points.
3. Performs 3D voxel grid deduplication:
   - For voxels containing both COLMAP and VGGT points, resolves collision according to
     source priority (default: 'colmap', preserving geometrically calibrated SfM/MVS points).
   - VGGT fills empty voxels where COLMAP produced no points.
4. Returns standardized PointCloud and comprehensive audit report.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from src.alignment.sim3 import Sim3Transform
from src.fusion.point_cloud import PointCloud


@dataclass
class FusionV0Report:
    """Audit report detailing spatial union and voxel deduplication statistics."""

    num_colmap_input: int
    num_vggt_input: int
    total_input_points: int
    num_fused_points: int
    colmap_points_retained: int
    vggt_points_added: int
    overlapping_voxels: int
    compression_ratio: float
    voxel_size: float
    priority: str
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
            "  FUSION V0 REPORT (SPATIAL UNION + VOXEL DEDUPLICATION)",
            "============================================================",
            f"  COLMAP Input Points:       {self.num_colmap_input}",
            f"  VGGT Input Points:         {self.num_vggt_input}",
            f"  Total Union Points:        {self.total_input_points}",
            f"  Voxel Grid Cell Size:      {self.voxel_size:.4f}",
            f"  Collision Priority:        {self.priority}",
            "------------------------------------------------------------",
            f"  Fused Points (Deduplicated): {self.num_fused_points}",
            f"    - From COLMAP:           {self.colmap_points_retained} ({self.colmap_points_retained / max(1, self.num_fused_points) * 100:.1f}%)",
            f"    - From VGGT (New Cells): {self.vggt_points_added} ({self.vggt_points_added / max(1, self.num_fused_points) * 100:.1f}%)",
            f"  Overlapping Voxels:        {self.overlapping_voxels}",
            f"  Voxel Compression Ratio:   {self.compression_ratio * 100:.1f}% of union retained",
            "============================================================",
        ]
        return "\n".join(lines)


def fuse_point_clouds_v0(
    colmap_pcd: PointCloud,
    vggt_pcd: PointCloud,
    transform: Sim3Transform,
    voxel_size: float = 0.05,
    priority: str = "colmap",
) -> Tuple[PointCloud, FusionV0Report]:
    """Execute Fusion V0: Transform VGGT -> Spatial Union -> Voxel Deduplication.

    Args:
        colmap_pcd: PointCloud in COLMAP world frame.
        vggt_pcd: PointCloud in native VGGT world frame.
        transform: Sim3Transform mapping VGGT -> COLMAP (X_colmap = s * R * X_vggt + t).
        voxel_size: Size of cubic grid cells for spatial deduplication.
        priority: Priority rule when both COLMAP and VGGT occupy a voxel:
                  - 'colmap': retain COLMAP centroid / geometry.
                  - 'vggt': retain VGGT centroid.
                  - 'average': compute centroid of all points in voxel.

    Returns:
        Tuple of (fused_point_cloud, report).
    """
    if voxel_size <= 0:
        raise ValueError(f"voxel_size must be positive, got {voxel_size}")

    if priority not in ("colmap", "vggt", "average"):
        raise ValueError(f"Invalid priority '{priority}'. Must be 'colmap', 'vggt', or 'average'.")

    # 1. Transform VGGT into COLMAP coordinate frame
    vggt_aligned = vggt_pcd.transform(transform)

    # 2. Extract arrays
    pts_c = colmap_pcd.points
    pts_v = vggt_aligned.points

    N_c = len(pts_c)
    N_v = len(pts_v)
    total_in = N_c + N_v

    if total_in == 0:
        empty = PointCloud(points=np.zeros((0, 3)))
        report = FusionV0Report(
            num_colmap_input=0,
            num_vggt_input=0,
            total_input_points=0,
            num_fused_points=0,
            colmap_points_retained=0,
            vggt_points_added=0,
            overlapping_voxels=0,
            compression_ratio=0.0,
            voxel_size=voxel_size,
            priority=priority,
            bbox_min=[0.0, 0.0, 0.0],
            bbox_max=[0.0, 0.0, 0.0],
        )
        return empty, report

    # Combine points and assign source tags (0=COLMAP, 1=VGGT)
    all_pts = np.vstack([pts_c, pts_v]) if N_c > 0 and N_v > 0 else (pts_c if N_c > 0 else pts_v)
    source_tags = np.concatenate([
        np.zeros(N_c, dtype=np.int32),
        np.ones(N_v, dtype=np.int32),
    ]) if N_c > 0 and N_v > 0 else (np.zeros(N_c, dtype=np.int32) if N_c > 0 else np.ones(N_v, dtype=np.int32))

    # Combine colors if present
    all_colors = None
    if colmap_pcd.has_colors or vggt_aligned.has_colors:
        colors_c = colmap_pcd.colors if colmap_pcd.has_colors else np.full((N_c, 3), 0.5)
        colors_v = vggt_aligned.colors if vggt_aligned.has_colors else np.full((N_v, 3), 0.5)
        all_colors = np.vstack([colors_c, colors_v]) if N_c > 0 and N_v > 0 else (colors_c if N_c > 0 else colors_v)

    # Combine confidences if present
    all_conf = None
    if vggt_aligned.has_confidences or colmap_pcd.has_confidences:
        conf_c = colmap_pcd.confidences if colmap_pcd.has_confidences else np.full(N_c, 10.0)  # High confidence default for COLMAP
        conf_v = vggt_aligned.confidences if vggt_aligned.has_confidences else np.zeros(N_v)
        all_conf = np.concatenate([conf_c, conf_v]) if N_c > 0 and N_v > 0 else (conf_c if N_c > 0 else conf_v)

    # Combine normals if present
    all_normals = None
    if colmap_pcd.has_normals or vggt_aligned.has_normals:
        norm_c = colmap_pcd.normals if colmap_pcd.has_normals else np.zeros((N_c, 3))
        norm_v = vggt_aligned.normals if vggt_aligned.has_normals else np.zeros((N_v, 3))
        all_normals = np.vstack([norm_c, norm_v]) if N_c > 0 and N_v > 0 else (norm_c if N_c > 0 else norm_v)

    # 3. Discretize into voxel coordinates
    voxel_coords = np.floor(all_pts / voxel_size).astype(np.int64)

    # Use dict grouping for deterministic, stable voxel aggregation
    # Map (vx, vy, vz) -> list of point indices
    voxel_dict: Dict[Tuple[int, int, int], List[int]] = {}
    for idx, coord in enumerate(voxel_coords):
        key = (int(coord[0]), int(coord[1]), int(coord[2]))
        if key not in voxel_dict:
            voxel_dict[key] = []
        voxel_dict[key].append(idx)

    fused_pts = []
    fused_colors = [] if all_colors is not None else None
    fused_conf = [] if all_conf is not None else None
    fused_normals = [] if all_normals is not None else None
    fused_sources = []

    colmap_retained_count = 0
    vggt_added_count = 0
    overlapping_voxel_count = 0

    for key, indices in voxel_dict.items():
        sub_sources = source_tags[indices]
        has_colmap = np.any(sub_sources == 0)
        has_vggt = np.any(sub_sources == 1)

        if has_colmap and has_vggt:
            overlapping_voxel_count += 1

        # Determine which indices to select/average
        if priority == "colmap":
            if has_colmap:
                chosen_idx = [i for i in indices if source_tags[i] == 0]
                colmap_retained_count += 1
                source_id = 0
            else:
                chosen_idx = indices
                vggt_added_count += 1
                source_id = 1
        elif priority == "vggt":
            if has_vggt:
                chosen_idx = [i for i in indices if source_tags[i] == 1]
                vggt_added_count += 1
                source_id = 1
            else:
                chosen_idx = indices
                colmap_retained_count += 1
                source_id = 0
        else:  # priority == 'average'
            chosen_idx = indices
            source_id = 0 if has_colmap else 1
            if has_colmap:
                colmap_retained_count += 1
            else:
                vggt_added_count += 1

        # Compute centroid of chosen points in this voxel
        pt_centroid = np.mean(all_pts[chosen_idx], axis=0)
        fused_pts.append(pt_centroid)
        fused_sources.append(source_id)

        if fused_colors is not None and all_colors is not None:
            fused_colors.append(np.mean(all_colors[chosen_idx], axis=0))

        if fused_conf is not None and all_conf is not None:
            fused_conf.append(np.max(all_conf[chosen_idx]))

        if fused_normals is not None and all_normals is not None:
            avg_n = np.mean(all_normals[chosen_idx], axis=0)
            norm = np.linalg.norm(avg_n)
            fused_normals.append(avg_n / norm if norm > 0 else avg_n)

    pts_arr = np.array(fused_pts, dtype=np.float64)
    colors_arr = np.array(fused_colors, dtype=np.float64) if fused_colors is not None else None
    conf_arr = np.array(fused_conf, dtype=np.float64) if fused_conf is not None else None
    normals_arr = np.array(fused_normals, dtype=np.float64) if fused_normals is not None else None
    sources_arr = np.array(fused_sources, dtype=np.int32)

    fused_pcd = PointCloud(
        points=pts_arr,
        colors=colors_arr,
        normals=normals_arr,
        confidences=conf_arr,
        source_ids=sources_arr,
        metadata={
            "fusion_type": "Fusion_V0",
            "voxel_size": voxel_size,
            "priority": priority,
            "num_colmap_input": N_c,
            "num_vggt_input": N_v,
        },
    )

    b_min, b_max = fused_pcd.bounding_box
    compression = len(pts_arr) / total_in if total_in > 0 else 0.0

    report = FusionV0Report(
        num_colmap_input=N_c,
        num_vggt_input=N_v,
        total_input_points=total_in,
        num_fused_points=len(pts_arr),
        colmap_points_retained=colmap_retained_count,
        vggt_points_added=vggt_added_count,
        overlapping_voxels=overlapping_voxel_count,
        compression_ratio=compression,
        voxel_size=voxel_size,
        priority=priority,
        bbox_min=b_min.tolist(),
        bbox_max=b_max.tolist(),
    )

    return fused_pcd, report
