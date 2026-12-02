"""Camera-correspondence-based Sim(3) alignment between COLMAP and VGGT models.

Matches registered camera optical centers between COLMAP and VGGT using exact
image filenames from the common ImageManifest, estimates the 7-DoF Sim(3)
transformation (s, R, t) using Umeyama + RANSAC, and evaluates both camera
center Euclidean residuals and SO(3) rotation geodesic angles.

Coordinate Conventions:
-----------------------
- Both COLMAP and official VGGT follow the standard OpenCV camera-from-world
  (world-to-camera, w2c) convention:
      X_cam = R_w2c * X_world + t_w2c
- For both systems, the camera optical center in world coordinates is:
      C_world = -R_w2c^T * t_w2c
- The camera orientation in world coordinates (camera-to-world, c2w) is:
      R_c2w = R_w2c^T
- Aligned VGGT camera rotation in the COLMAP reference frame:
      R_vggt_aligned_c2w = R_sim3 * R_vggt_c2w
- The geodesic rotation error is computed between R_colmap_c2w and R_vggt_aligned_c2w.

Ground-Truth Rule:
------------------
This alignment MUST NOT use ScanNet++ ground-truth poses or GT meshes.
Reconstruction alignment is established purely via mutual camera observations.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from src.alignment.sim3 import (
    Sim3Transform,
    ransac_umeyama_sim3,
    so3_geodesic_distance_deg,
)
from src.colmap.bin_reader import COLMAPReconstruction
from src.vggt.base import VGGTResult


@dataclass
class AlignmentResult:
    """Structured report and transformation from camera-correspondence Sim(3) alignment."""

    transform: Sim3Transform
    matched_image_names: List[str]
    inlier_image_names: List[str]
    outlier_image_names: List[str]
    pre_alignment_position_errors: Dict[str, float]    # In target/COLMAP coordinate units
    post_alignment_position_errors: Dict[str, float]   # In target/COLMAP coordinate units
    camera_rotation_errors_deg: Dict[str, float]       # Geodesic SO(3) angular distance in degrees
    inlier_ratio: float
    convention_used: str                               # 'w2c' (official OpenCV) or 'c2w'
    diagnostics: Dict[str, Any]

    @property
    def num_correspondences(self) -> int:
        return len(self.matched_image_names)

    @property
    def num_inliers(self) -> int:
        return len(self.inlier_image_names)

    @property
    def num_outliers(self) -> int:
        return len(self.outlier_image_names)

    def summary(self) -> Dict[str, Any]:
        """Compute key summary statistics of the alignment."""
        inlier_post_pos = [self.post_alignment_position_errors[n] for n in self.inlier_image_names]
        inlier_rot = [self.camera_rotation_errors_deg[n] for n in self.inlier_image_names]

        return {
            "num_mutual_cameras": self.num_correspondences,
            "num_inliers": self.num_inliers,
            "num_outliers": self.num_outliers,
            "inlier_ratio": self.inlier_ratio,
            "scale_factor_s": self.transform.scale,
            "mean_inlier_position_error": float(np.mean(inlier_post_pos)) if inlier_post_pos else 0.0,
            "median_inlier_position_error": float(np.median(inlier_post_pos)) if inlier_post_pos else 0.0,
            "max_inlier_position_error": float(np.max(inlier_post_pos)) if inlier_post_pos else 0.0,
            "mean_inlier_rotation_error_deg": float(np.mean(inlier_rot)) if inlier_rot else 0.0,
            "median_inlier_rotation_error_deg": float(np.median(inlier_rot)) if inlier_rot else 0.0,
            "max_inlier_rotation_error_deg": float(np.max(inlier_rot)) if inlier_rot else 0.0,
            "convention_used": self.convention_used,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "transform": self.transform.to_dict(),
            "matched_image_names": self.matched_image_names,
            "inlier_image_names": self.inlier_image_names,
            "outlier_image_names": self.outlier_image_names,
            "pre_alignment_position_errors": self.pre_alignment_position_errors,
            "post_alignment_position_errors": self.post_alignment_position_errors,
            "camera_rotation_errors_deg": self.camera_rotation_errors_deg,
            "inlier_ratio": self.inlier_ratio,
            "convention_used": self.convention_used,
            "summary": self.summary(),
            "diagnostics": self.diagnostics,
        }

    def save_json(self, path: Union[str, Path], indent: int = 2) -> None:
        """Write alignment report to JSON file."""
        out_path = Path(path).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=indent)

    def apply_to_vggt_result(
        self,
        vggt_result: VGGTResult,
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Transform VGGT point cloud and camera centers into the COLMAP reference frame.

        Formulas:
            p_aligned = s * R * p_vggt + t
            C_aligned = s * R * C_vggt + t

        Args:
            vggt_result: Original VGGTResult in native coordinates.

        Returns:
            Tuple of:
                - aligned_world_points: Transformed point map / point cloud.
                - aligned_camera_centers: Dict mapping image filename to 3D center in COLMAP frame.
        """
        aligned_pts = self.transform.transform_points(vggt_result.world_points)
        raw_centers = vggt_result.get_camera_centers(convention=self.convention_used)
        aligned_centers: Dict[str, np.ndarray] = {
            name: self.transform.transform_camera_center(c) for name, c in raw_centers.items()
        }
        return aligned_pts, aligned_centers


def align_colmap_vggt(
    colmap_recon: COLMAPReconstruction,
    vggt_result: VGGTResult,
    inlier_threshold: float = 0.1,
    max_iterations: int = 1000,
    random_seed: Optional[int] = 42,
    vggt_camera_convention: str = "w2c",
) -> AlignmentResult:
    """Perform camera-correspondence Sim(3) alignment between COLMAP and VGGT.

    Steps:
        1. Find mutual registered image filenames: I_mutual = I_COLMAP ∩ I_VGGT.
        2. Extract 3D optical centers C = -R^T * t for mutual cameras from both models.
        3. Extract 3D camera rotation matrices in world frame: R_c2w = R_w2c^T.
        4. Robustly estimate Sim(3) (s, R, t) using RANSAC Umeyama on camera centers.
        5. Validate alignment via camera center Euclidean residuals and SO(3) rotation geodesic angles.

    Args:
        colmap_recon: Parsed COLMAP sparse reconstruction (serves as the reference frame).
        vggt_result: Parsed VGGT result (to be aligned into COLMAP frame).
        inlier_threshold: Maximum residual distance in COLMAP coordinate units (e.g. meters)
                          to consider a camera center correspondence an inlier.
        max_iterations: RANSAC sampling iterations.
        random_seed: Random seed for deterministic RANSAC hypothesis generation.
        vggt_camera_convention: 'w2c' (official OpenCV world-to-camera, default) or 'c2w'.

    Returns:
        AlignmentResult instance containing estimated transform, inliers/outliers,
        residuals, and rotation errors.

    Raises:
        ValueError: If fewer than 3 mutual registered cameras exist between the two models.
    """
    colmap_centers = colmap_recon.get_camera_centers()
    vggt_centers = vggt_result.get_camera_centers(convention=vggt_camera_convention)

    # Preserve canonical sequence order from manifest/vggt_result
    mutual_names = [
        name for name in vggt_result.image_filenames
        if name in colmap_centers and name in vggt_centers
    ]

    if len(mutual_names) < 3:
        raise ValueError(
            f"Insufficient shared camera correspondences for Sim(3) alignment. "
            f"Found {len(mutual_names)} mutual cameras, but a minimum of 3 is required."
        )

    src_centers = np.array([vggt_centers[n] for n in mutual_names], dtype=np.float64)
    dst_centers = np.array([colmap_centers[n] for n in mutual_names], dtype=np.float64)

    # Extract rotation matrices in world coordinate frame (c2w)
    colmap_images_by_name = {img.name: img for img in colmap_recon.images.values()}
    vggt_poses = vggt_result.get_camera_poses()

    colmap_rotations: List[np.ndarray] = []
    vggt_rotations: List[np.ndarray] = []

    for n in mutual_names:
        # COLMAP Image.R is w2c: X_cam = R * X_world + t => R_c2w = R^T
        R_colmap_c2w = colmap_images_by_name[n].R.T
        colmap_rotations.append(R_colmap_c2w)

        mat_vggt = vggt_poses[n]
        if vggt_camera_convention == "w2c":
            # Official VGGT OpenCV convention: mat is [R_w2c | t_w2c] => R_c2w = R_w2c^T
            R_vggt_c2w = mat_vggt[:3, :3].T
        else:
            R_vggt_c2w = mat_vggt[:3, :3]
        vggt_rotations.append(R_vggt_c2w)

    # Estimate 7-DoF Sim(3) via RANSAC Umeyama
    transform, inlier_mask, diagnostics = ransac_umeyama_sim3(
        source_points=src_centers,
        target_points=dst_centers,
        inlier_threshold=inlier_threshold,
        max_iterations=max_iterations,
        random_seed=random_seed,
    )

    inlier_names = [name for name, is_in in zip(mutual_names, inlier_mask) if is_in]
    outlier_names = [name for name, is_in in zip(mutual_names, inlier_mask) if not is_in]

    # Pre- and post-alignment camera position errors
    pre_errors: Dict[str, float] = {}
    post_errors: Dict[str, float] = {}
    rotation_errors_deg: Dict[str, float] = {}

    for idx, name in enumerate(mutual_names):
        c_src = src_centers[idx]
        c_dst = dst_centers[idx]

        # Euclidean position error before alignment
        pre_errors[name] = float(np.linalg.norm(c_dst - c_src))

        # Euclidean position error after Sim(3) alignment: || C_colmap - (s * R * C_vggt + t) ||
        c_aligned = transform.transform_camera_center(c_src)
        post_errors[name] = float(np.linalg.norm(c_dst - c_aligned))

        # Aligned camera rotation in COLMAP frame: R_aligned = R_sim3 * R_vggt_c2w
        R_vggt_c2w = vggt_rotations[idx]
        R_vggt_aligned = transform.transform_camera_rotation(R_vggt_c2w)
        R_colmap_c2w = colmap_rotations[idx]

        # SO(3) geodesic distance between camera orientations
        rot_err = so3_geodesic_distance_deg(R_colmap_c2w, R_vggt_aligned)
        rotation_errors_deg[name] = rot_err

    return AlignmentResult(
        transform=transform,
        matched_image_names=mutual_names,
        inlier_image_names=inlier_names,
        outlier_image_names=outlier_names,
        pre_alignment_position_errors=pre_errors,
        post_alignment_position_errors=post_errors,
        camera_rotation_errors_deg=rotation_errors_deg,
        inlier_ratio=float(np.mean(inlier_mask)),
        convention_used=vggt_camera_convention,
        diagnostics=diagnostics,
    )
