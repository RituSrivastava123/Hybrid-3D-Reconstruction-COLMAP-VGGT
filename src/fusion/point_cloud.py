"""Unified Point Cloud data structure and I/O utilities for 3D reconstruction.

Provides a clean, framework-agnostic PointCloud container supporting:
- 3D coordinates (N, 3)
- RGB colors (N, 3) in [0, 1] range
- Surface normals (N, 3)
- Reliability / confidence scores (N,)
- Per-point origin source identifiers (e.g., 'colmap', 'vggt')
- Sim(3) coordinate transformation
- Voxel grid downsampling / deduplication
- Conversion to and from Open3D PointCloud
- Binary and ASCII PLY file I/O
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import open3d as o3d

from src.alignment.sim3 import Sim3Transform
from src.colmap.bin_reader import COLMAPReconstruction
from src.vggt.base import VGGTResult


@dataclass
class PointCloud:
    """Unified 3D point cloud container with geometric, color, and confidence attributes."""

    points: np.ndarray  # Shape: (N, 3), float64 or float32
    colors: Optional[np.ndarray] = None  # Shape: (N, 3), float64 in [0.0, 1.0]
    normals: Optional[np.ndarray] = None  # Shape: (N, 3), unit vectors
    confidences: Optional[np.ndarray] = None  # Shape: (N,), float64
    source_ids: Optional[np.ndarray] = None  # Shape: (N,), int32: 0=COLMAP, 1=VGGT, etc.
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.points = np.asarray(self.points, dtype=np.float64)
        if self.points.ndim != 2 or self.points.shape[1] != 3:
            raise ValueError(f"points must have shape (N, 3), got {self.points.shape}")

        N = len(self.points)

        if self.colors is not None:
            self.colors = np.asarray(self.colors, dtype=np.float64)
            if self.colors.shape != (N, 3):
                raise ValueError(f"colors shape {self.colors.shape} must match (N, 3) where N={N}")
            # If colors are provided in [0, 255] range, normalize to [0, 1]
            if len(self.colors) > 0 and np.max(self.colors) > 1.0:
                self.colors = self.colors / 255.0

        if self.normals is not None:
            self.normals = np.asarray(self.normals, dtype=np.float64)
            if self.normals.shape != (N, 3):
                raise ValueError(f"normals shape {self.normals.shape} must match (N, 3) where N={N}")

        if self.confidences is not None:
            self.confidences = np.asarray(self.confidences, dtype=np.float64).reshape(-1)
            if len(self.confidences) != N:
                raise ValueError(f"confidences length {len(self.confidences)} must match N={N}")

        if self.source_ids is not None:
            self.source_ids = np.asarray(self.source_ids, dtype=np.int32).reshape(-1)
            if len(self.source_ids) != N:
                raise ValueError(f"source_ids length {len(self.source_ids)} must match N={N}")

    @property
    def num_points(self) -> int:
        """Total number of points N."""
        return len(self.points)

    @property
    def has_colors(self) -> bool:
        return self.colors is not None and len(self.colors) == self.num_points

    @property
    def has_normals(self) -> bool:
        return self.normals is not None and len(self.normals) == self.num_points

    @property
    def has_confidences(self) -> bool:
        return self.confidences is not None and len(self.confidences) == self.num_points

    @property
    def bounding_box(self) -> Tuple[np.ndarray, np.ndarray]:
        """Compute axis-aligned bounding box (min_bound, max_bound)."""
        if self.num_points == 0:
            return np.zeros(3), np.zeros(3)
        return np.min(self.points, axis=0), np.max(self.points, axis=0)

    @property
    def bbox_extent(self) -> np.ndarray:
        """Extent (dimensions) of the axis-aligned bounding box."""
        b_min, b_max = self.bounding_box
        return b_max - b_min

    def transform(self, transform: Sim3Transform) -> PointCloud:
        """Apply a 7-DoF Sim(3) transformation: X' = s * R * X + t.

        Normals are rotated by R and re-normalized. Colors and confidences are unchanged.
        """
        pts_new = transform.transform_points(self.points)
        normals_new = None
        if self.has_normals:
            # Normals rotate with R and are scale-invariant
            normals_new = self.normals @ transform.rotation.T
            norms = np.linalg.norm(normals_new, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            normals_new = normals_new / norms

        return PointCloud(
            points=pts_new,
            colors=self.colors.copy() if self.has_colors else None,
            normals=normals_new,
            confidences=self.confidences.copy() if self.has_confidences else None,
            source_ids=self.source_ids.copy() if self.source_ids is not None else None,
            metadata=dict(self.metadata),
        )

    def to_open3d(self) -> o3d.geometry.PointCloud:
        """Convert to Open3D PointCloud."""
        pcd = o3d.geometry.PointCloud()
        if self.num_points > 0:
            pcd.points = o3d.utility.Vector3dVector(self.points)
            if self.has_colors:
                pcd.colors = o3d.utility.Vector3dVector(self.colors)
            if self.has_normals:
                pcd.normals = o3d.utility.Vector3dVector(self.normals)
        return pcd

    @classmethod
    def from_open3d(
        cls,
        pcd: o3d.geometry.PointCloud,
        confidences: Optional[np.ndarray] = None,
        source_ids: Optional[np.ndarray] = None,
    ) -> PointCloud:
        """Create PointCloud from an Open3D PointCloud."""
        pts = np.asarray(pcd.points, dtype=np.float64)
        colors = np.asarray(pcd.colors, dtype=np.float64) if pcd.has_colors() else None
        normals = np.asarray(pcd.normals, dtype=np.float64) if pcd.has_normals() else None
        return cls(
            points=pts,
            colors=colors,
            normals=normals,
            confidences=confidences,
            source_ids=source_ids,
        )

    def estimate_normals(
        self,
        search_radius: float = 0.1,
        max_nn: int = 30,
    ) -> None:
        """Estimate surface normals using Open3D covariance analysis."""
        if self.num_points == 0:
            return
        o3d_pcd = self.to_open3d()
        o3d_pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=search_radius, max_nn=max_nn)
        )
        o3d_pcd.orient_normals_consistent_tangent_plane(k=15)
        self.normals = np.asarray(o3d_pcd.normals, dtype=np.float64)

    def save_ply(self, path: Union[str, Path], write_ascii: bool = False) -> None:
        """Save point cloud to a standard PLY file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        o3d_pcd = self.to_open3d()
        o3d.io.write_point_cloud(str(p), o3d_pcd, write_ascii=write_ascii)

    @classmethod
    def load_ply(cls, path: Union[str, Path]) -> PointCloud:
        """Load point cloud from a PLY file."""
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(f"PLY file not found: {p}")
        o3d_pcd = o3d.io.read_point_cloud(str(p))
        return cls.from_open3d(o3d_pcd)

    @classmethod
    def from_colmap(cls, colmap_recon: COLMAPReconstruction) -> PointCloud:
        """Construct PointCloud from a COLMAPReconstruction sparse model.

        Extracts 3D coordinates and RGB colors from registered 3D points.
        Assigns source_id = 0 (COLMAP).
        """
        pts_list = []
        rgb_list = []
        for pt3d in colmap_recon.points3D.values():
            pts_list.append(pt3d.xyz)
            rgb_list.append(pt3d.rgb)

        if len(pts_list) == 0:
            return cls(points=np.zeros((0, 3)), source_ids=np.zeros(0, dtype=np.int32))

        pts = np.array(pts_list, dtype=np.float64)
        colors = np.array(rgb_list, dtype=np.float64) / 255.0
        source_ids = np.zeros(len(pts), dtype=np.int32)

        return cls(
            points=pts,
            colors=colors,
            source_ids=source_ids,
            metadata={"source": "colmap", "num_points": len(pts)},
        )

    @classmethod
    def from_vggt(
        cls,
        vggt_result: VGGTResult,
        subsample_stride: Optional[int] = None,
    ) -> PointCloud:
        """Construct PointCloud from a VGGTResult.

        Extracts dense 3D points and raw unnormalized confidence scores.
        Assigns source_id = 1 (VGGT).
        """
        pts, conf = vggt_result.get_point_cloud(flatten=False)
        rgb = vggt_result.rgb
        if vggt_result.has_dense_maps and subsample_stride is not None and subsample_stride > 1:
            # Subsample spatially: (S, H, W, 3) -> slice spatial dimensions
            pts = pts[:, ::subsample_stride, ::subsample_stride, :]
            conf = conf[:, ::subsample_stride, ::subsample_stride]

            if rgb is not None:
                rgb = rgb[:, ::subsample_stride, ::subsample_stride, :]

        pts_flat = pts.reshape(-1, 3).astype(np.float64)
        conf_flat = conf.reshape(-1).astype(np.float64)

        # Filter non-finite points if any
        valid_mask = np.isfinite(pts_flat).all(axis=1) & np.isfinite(conf_flat)
        pts_flat = pts_flat[valid_mask]
        conf_flat = conf_flat[valid_mask]

        colors_flat = None

        if rgb is not None:
            colors_flat = rgb.reshape(-1, 3)[valid_mask]

        source_ids = np.ones(len(pts_flat), dtype=np.int32)

        return cls(
            points=pts_flat,
            colors=colors_flat,
            confidences=conf_flat,
            source_ids=source_ids,
            metadata={"source": "vggt", "num_points": len(pts_flat)},
        )
