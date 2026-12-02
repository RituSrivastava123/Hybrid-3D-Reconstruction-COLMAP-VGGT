"""Closed-form Umeyama Sim(3) similarity transformation and RANSAC estimator.

Estimates the 7-DoF similarity transformation (scale s, 3D rotation R, translation t)
such that:
    p_target ≈ s * R * p_source + t

Formulation:
------------
Reference:
    Shinji Umeyama, "Least-squares estimation of transformation parameters between
    two point patterns", IEEE TPAMI, 1991.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np


def so3_geodesic_distance(R1: np.ndarray, R2: np.ndarray) -> float:
    """Compute the geodesic angular distance between two rotation matrices in SO(3).

    Formula:
        theta = arccos( clamp( (trace(R1 * R2^T) - 1) / 2, -1.0, 1.0 ) )

    Args:
        R1: (3, 3) rotation matrix.
        R2: (3, 3) rotation matrix.

    Returns:
        Angular distance theta in radians in range [0, pi].
    """
    R1 = np.asarray(R1, dtype=np.float64)
    R2 = np.asarray(R2, dtype=np.float64)
    rot_diff = np.dot(R1, R2.T)
    trace_val = float(np.trace(rot_diff))
    cos_theta = (trace_val - 1.0) / 2.0
    clamped_cos = max(-1.0, min(1.0, cos_theta))
    return float(math.acos(clamped_cos))


def so3_geodesic_distance_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    """Compute the geodesic angular distance in degrees."""
    return float(math.degrees(so3_geodesic_distance(R1, R2)))


@dataclass
class Sim3Transform:
    """Represents a 7-DoF similarity transformation: p_target = s * R * p_source + t."""

    scale: float
    rotation: np.ndarray      # Shape: (3, 3) in SO(3)
    translation: np.ndarray   # Shape: (3,)

    def __post_init__(self) -> None:
        self.scale = float(self.scale)
        if self.scale <= 0.0:
            raise ValueError(f"Sim(3) scale must be strictly positive, got {self.scale}")
        self.rotation = np.asarray(self.rotation, dtype=np.float64)
        if self.rotation.shape != (3, 3):
            raise ValueError(f"Rotation must be shape (3, 3), got {self.rotation.shape}")
        self.translation = np.asarray(self.translation, dtype=np.float64)
        if self.translation.shape != (3,):
            raise ValueError(f"Translation must be shape (3,), got {self.translation.shape}")

    def transform_points(self, points: np.ndarray) -> np.ndarray:
        """Apply the Sim(3) transformation to an array of 3D points.

        Args:
            points: Array of shape (N, 3) or dense point map (S, H, W, 3).

        Returns:
            Transformed points in target coordinate frame with identical input shape.
        """
        pts = np.asarray(points, dtype=np.float64)
        orig_shape = pts.shape
        if pts.shape[-1] != 3:
            raise ValueError(f"Expected last dimension to be 3 (XYZ), got {pts.shape[-1]}")

        flat_pts = pts.reshape(-1, 3)
        # p_aligned = s * (p @ R^T) + t
        transformed = self.scale * np.dot(flat_pts, self.rotation.T) + self.translation
        return transformed.reshape(orig_shape)

    def transform_camera_center(self, center: np.ndarray) -> np.ndarray:
        """Apply the Sim(3) transformation to a single 3D camera optical center."""
        c = np.asarray(center, dtype=np.float64)
        if c.shape != (3,):
            raise ValueError(f"Expected camera center shape (3,), got {c.shape}")
        return self.scale * np.dot(self.rotation, c) + self.translation

    def transform_camera_rotation(self, R_cam: np.ndarray) -> np.ndarray:
        """Rotate a camera orientation matrix R_cam by the Sim(3) rotation R.

        For camera-to-world (c2w) matrices: R_aligned = R_sim3 * R_cam.
        """
        R_in = np.asarray(R_cam, dtype=np.float64)
        if R_in.shape != (3, 3):
            raise ValueError(f"Expected rotation shape (3, 3), got {R_in.shape}")
        return np.dot(self.rotation, R_in)

    @property
    def homogeneous_matrix(self) -> np.ndarray:
        """Construct the 4x4 homogeneous transformation matrix [s*R | t; 0 1]."""
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self.scale * self.rotation
        T[:3, 3] = self.translation
        return T

    def inverse(self) -> Sim3Transform:
        """Compute the inverse transformation (target -> source)."""
        inv_scale = 1.0 / self.scale
        inv_rot = self.rotation.T
        inv_trans = -inv_scale * np.dot(inv_rot, self.translation)
        return Sim3Transform(scale=inv_scale, rotation=inv_rot, translation=inv_trans)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "scale": self.scale,
            "rotation": self.rotation.tolist(),
            "translation": self.translation.tolist(),
            "homogeneous_matrix": self.homogeneous_matrix.tolist(),
        }

    @classmethod
    def identity(cls) -> Sim3Transform:
        """Create an identity 7-DoF Sim(3) transformation (scale=1.0, R=I, t=0)."""
        return cls(scale=1.0, rotation=np.eye(3, dtype=np.float64), translation=np.zeros(3, dtype=np.float64))


def umeyama_sim3(
    source_points: np.ndarray,
    target_points: np.ndarray,
) -> Sim3Transform:
    """Compute optimal closed-form least-squares Sim(3) transform via Umeyama algorithm.

    Finds s > 0, R in SO(3), t in R^3 minimizing:
        (1/N) * sum_i || target_i - (s * R * source_i + t) ||^2

    Args:
        source_points: (N, 3) coordinates in source frame (e.g., VGGT).
        target_points: (N, 3) coordinates in target frame (e.g., COLMAP reference).

    Returns:
        Optimal Sim3Transform instance.

    Raises:
        ValueError: If N < 3, shapes mismatch, or source points are degenerate (zero variance / collinear).
    """
    src = np.asarray(source_points, dtype=np.float64)
    dst = np.asarray(target_points, dtype=np.float64)

    if src.ndim != 2 or src.shape[1] != 3:
        raise ValueError(f"source_points must be (N, 3), got {src.shape}")
    if dst.ndim != 2 or dst.shape[1] != 3:
        raise ValueError(f"target_points must be (N, 3), got {dst.shape}")
    if src.shape[0] != dst.shape[0]:
        raise ValueError(f"Point count mismatch: source has {src.shape[0]}, target has {dst.shape[0]}")

    N = src.shape[0]
    if N < 3:
        raise ValueError(f"Umeyama Sim(3) requires at least 3 non-collinear point correspondences, got {N}")

    mu_src = np.mean(src, axis=0)
    mu_dst = np.mean(dst, axis=0)

    src_centered = src - mu_src
    dst_centered = dst - mu_dst

    var_src = float(np.mean(np.sum(src_centered**2, axis=1)))
    if var_src < 1e-12:
        raise ValueError("Degenerate source points: spatial variance is near zero (points are coincident).")

    # Cross-covariance matrix: Sigma_yx = (1/N) * dst_centered^T * src_centered
    cov = np.dot(dst_centered.T, src_centered) / N

    # SVD decomposition
    U, D, Vt = np.linalg.svd(cov)

    # Check for collinearity degeneracy (rank < 2)
    if len(D) < 2 or D[1] < 1e-8:
        raise ValueError("Degenerate configuration: points are collinear (rank < 2); 3D rotation cannot be determined.")

    # Reflection matrix to guarantee det(R) = +1 in SO(3)
    S = np.eye(3, dtype=np.float64)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0.0:
        S[2, 2] = -1.0

    R = np.dot(U, np.dot(S, Vt))
    # Guarantee strict orthonormality via projection
    if abs(np.linalg.det(R) - 1.0) > 1e-5:
        # Re-orthogonalize
        U_r, _, Vt_r = np.linalg.svd(R)
        R = np.dot(U_r, Vt_r)

    scale = float(np.sum(D * np.diag(S)) / var_src)
    if scale <= 1e-12:
        raise ValueError("Degenerate scale estimated from point correspondences.")

    translation = mu_dst - scale * np.dot(R, mu_src)

    return Sim3Transform(scale=scale, rotation=R, translation=translation)


def _check_collinear_3pts(p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, eps: float = 1e-6) -> bool:
    """Check if 3 points are approximately collinear via cross product."""
    v1 = p2 - p1
    v2 = p3 - p1
    cross = np.cross(v1, v2)
    norm_cross = float(np.linalg.norm(cross))
    norm_v1 = float(np.linalg.norm(v1))
    norm_v2 = float(np.linalg.norm(v2))
    if norm_v1 < eps or norm_v2 < eps:
        return True
    # Area of triangle formed by 3 points
    return (norm_cross / (norm_v1 * norm_v2)) < eps


def ransac_umeyama_sim3(
    source_points: np.ndarray,
    target_points: np.ndarray,
    inlier_threshold: float = 0.1,
    max_iterations: int = 1000,
    random_seed: Optional[int] = 42,
) -> Tuple[Sim3Transform, np.ndarray, Dict[str, Any]]:
    """Estimate robust Sim(3) transformation using RANSAC and Umeyama refitting.

    Args:
        source_points: (N, 3) coordinates in source frame.
        target_points: (N, 3) coordinates in target frame.
        inlier_threshold: Maximum Euclidean distance residual in target coordinate
                          units (e.g., meters) to consider a correspondence an inlier.
        max_iterations: Maximum number of RANSAC hypothesis iterations.
        random_seed: Optional integer seed for deterministic hypothesis generation.

    Returns:
        Tuple of:
            - Final Sim3Transform refitted on all inliers.
            - Boolean inlier mask array of shape (N,).
            - Diagnostics dictionary with iteration details, residual distributions,
              and inlier metrics.

    Raises:
        ValueError: If N < 3 or inlier_threshold <= 0.
        RuntimeError: If RANSAC fails to find any valid 3-point sample.
    """
    src = np.asarray(source_points, dtype=np.float64)
    dst = np.asarray(target_points, dtype=np.float64)
    N = src.shape[0]

    if N < 3:
        raise ValueError(f"RANSAC Sim(3) requires at least 3 points, got {N}")
    if inlier_threshold <= 0.0:
        raise ValueError(f"inlier_threshold must be strictly positive, got {inlier_threshold}")

    # For exactly 3 correspondences, direct Umeyama estimation
    if N == 3:
        transform = umeyama_sim3(src, dst)
        preds = transform.transform_points(src)
        residuals = np.linalg.norm(dst - preds, axis=1)
        inliers = residuals < inlier_threshold
        diagnostics = {
            "iterations_performed": 1,
            "best_inlier_count": int(np.sum(inliers)),
            "inlier_ratio": float(np.mean(inliers)),
            "residuals": residuals.tolist(),
        }
        return transform, inliers, diagnostics

    rng = np.random.RandomState(random_seed)

    best_inlier_count = -1
    best_residual_sum = float("inf")
    best_inlier_mask = np.zeros(N, dtype=bool)
    best_transform: Optional[Sim3Transform] = None

    valid_hypotheses = 0

    for it in range(max_iterations):
        sample_indices = rng.choice(N, size=3, replace=False)
        p1, p2, p3 = src[sample_indices[0]], src[sample_indices[1]], src[sample_indices[2]]

        # Degeneracy check for 3 sampled points
        if _check_collinear_3pts(p1, p2, p3):
            continue

        try:
            cand_transform = umeyama_sim3(src[sample_indices], dst[sample_indices])
        except ValueError:
            continue

        valid_hypotheses += 1
        cand_preds = cand_transform.transform_points(src)
        cand_residuals = np.linalg.norm(dst - cand_preds, axis=1)
        inlier_mask = cand_residuals < inlier_threshold
        inlier_count = int(np.sum(inlier_mask))

        if inlier_count > best_inlier_count:
            best_inlier_count = inlier_count
            best_residual_sum = float(np.sum(cand_residuals[inlier_mask]))
            best_inlier_mask = inlier_mask
            best_transform = cand_transform
        elif inlier_count == best_inlier_count and inlier_count > 0:
            res_sum = float(np.sum(cand_residuals[inlier_mask]))
            if res_sum < best_residual_sum:
                best_residual_sum = res_sum
                best_inlier_mask = inlier_mask
                best_transform = cand_transform

        # Early termination if all correspondences are inliers
        if best_inlier_count == N:
            break

    if best_transform is None or best_inlier_count < 3:
        # Fallback to standard Umeyama on all points if RANSAC failed to find 3 inliers
        transform = umeyama_sim3(src, dst)
        preds = transform.transform_points(src)
        residuals = np.linalg.norm(dst - preds, axis=1)
        inliers = residuals < inlier_threshold
        diagnostics = {
            "iterations_performed": max_iterations,
            "valid_hypotheses": valid_hypotheses,
            "best_inlier_count": int(np.sum(inliers)),
            "inlier_ratio": float(np.mean(inliers)),
            "fallback_used": True,
            "residuals": residuals.tolist(),
        }
        return transform, inliers, diagnostics

    # Refit Umeyama on all identified inliers for optimal least-squares precision
    inlier_indices = np.where(best_inlier_mask)[0]
    final_transform = umeyama_sim3(src[inlier_indices], dst[inlier_indices])

    # Recompute residuals and final inlier mask with refitted transform
    final_preds = final_transform.transform_points(src)
    final_residuals = np.linalg.norm(dst - final_preds, axis=1)
    final_inlier_mask = final_residuals < inlier_threshold

    diagnostics = {
        "iterations_performed": it + 1,
        "valid_hypotheses": valid_hypotheses,
        "best_inlier_count": int(np.sum(final_inlier_mask)),
        "inlier_ratio": float(np.mean(final_inlier_mask)),
        "inlier_threshold_units": "COLMAP coordinate units",
        "inlier_threshold": inlier_threshold,
        "mean_inlier_residual": float(np.mean(final_residuals[final_inlier_mask])),
        "max_inlier_residual": float(np.max(final_residuals[final_inlier_mask])),
        "residuals": final_residuals.tolist(),
        "fallback_used": False,
    }

    return final_transform, final_inlier_mask, diagnostics
