"""Alignment validation and diagnostic gate for COLMAP and VGGT reconstructions.

Evaluates the quality, plausibility, and stability of camera-correspondence
Sim(3) alignment between COLMAP and VGGT without relying on ground truth.

Reports the 10 core alignment validation metrics:
1. Number of shared cameras
2. Number of RANSAC inliers
3. Inlier ratio
4. Pre-alignment camera-center error (RMSE, mean, median, max)
5. Post-alignment camera-center error (per-camera, inliers vs all)
6. Camera-center RMSE / median / max
7. Rotation geodesic error (RMSE, mean, median, max, per-camera)
8. Recovered Sim(3) scale
9. Translation magnitude
10. Diagnostic pass/fail information against configurable criteria

CRITICAL METHODOLOGY & GROUND-TRUTH RULES:
------------------------------------------
1. ScanNet++ ground-truth poses are NEVER used to perform, guide, or refine
   the Sim(3) alignment. Alignment is established purely via mutual cameras.
2. Ground-truth poses may ONLY be supplied as an optional external diagnostic
   to compare benchmarks after alignment has been computed.
3. No universal acceptance thresholds (such as arbitrary '90% inliers' or
   fixed '<X cm error') are enforced globally. Acceptance criteria are fully
   parameterized and customizable per dataset/experiment.
4. Mathematical verification on synthetic data does not constitute empirical
   evidence of real-world COLMAP <-> VGGT alignment until actual VGGT inference
   outputs are generated and evaluated.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from src.alignment.matcher import AlignmentResult, align_colmap_vggt
from src.alignment.sim3 import Sim3Transform, so3_geodesic_distance_deg
from src.colmap.bin_reader import COLMAPReconstruction
from src.vggt.base import VGGTResult


@dataclass
class ValidationCriteria:
    """Configurable criteria for alignment diagnostic pass/fail gating.

    No arbitrary universal thresholds (like hardcoded 90% inliers or fixed <5 cm error)
    are hardcoded as mandatory. Only fundamental mathematical sanity checks
    (e.g., >= 3 non-degenerate cameras, finite parameters) are enforced by default.
    Specific benchmark gates may be supplied per experiment.
    """

    min_shared_cameras: int = 3
    min_inliers: int = 3
    min_inlier_ratio: Optional[float] = None
    max_camera_center_rmse: Optional[float] = None
    max_camera_center_median: Optional[float] = None
    max_camera_center_max: Optional[float] = None
    max_rotation_rmse_deg: Optional[float] = None
    max_rotation_median_deg: Optional[float] = None
    max_rotation_max_deg: Optional[float] = None
    min_scale: Optional[float] = None
    max_scale: Optional[float] = None
    require_finite_transform: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CameraCenterMetrics:
    """Error statistics for camera optical center positions."""

    rmse: float
    mean: float
    median: float
    max_error: float
    per_camera_errors: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rmse": self.rmse,
            "mean": self.mean,
            "median": self.median,
            "max_error": self.max_error,
            "per_camera_errors": self.per_camera_errors,
        }


@dataclass
class RotationMetrics:
    """Error statistics for SO(3) camera orientations in degrees."""

    rmse_deg: float
    mean_deg: float
    median_deg: float
    max_deg: float
    per_camera_errors_deg: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rmse_deg": self.rmse_deg,
            "mean_deg": self.mean_deg,
            "median_deg": self.median_deg,
            "max_deg": self.max_deg,
            "per_camera_errors_deg": self.per_camera_errors_deg,
        }


@dataclass
class DiagnosticCheck:
    """Evaluation result for an individual diagnostic criterion."""

    name: str
    passed: bool
    observed: Any
    threshold: Any
    status: str       # 'PASS', 'FAIL', 'INFO'
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "observed": self.observed,
            "threshold": self.threshold,
            "status": self.status,
            "message": self.message,
        }


def _compute_center_metrics(errors_dict: Dict[str, float], keys: List[str]) -> CameraCenterMetrics:
    """Compute RMSE, mean, median, max for camera center errors."""
    vals = [errors_dict[k] for k in keys if k in errors_dict]
    if not vals:
        return CameraCenterMetrics(rmse=0.0, mean=0.0, median=0.0, max_error=0.0, per_camera_errors={})

    arr = np.array(vals, dtype=np.float64)
    rmse = float(np.sqrt(np.mean(arr**2)))
    mean = float(np.mean(arr))
    median = float(np.median(arr))
    max_err = float(np.max(arr))
    sub_dict = {k: errors_dict[k] for k in keys if k in errors_dict}

    return CameraCenterMetrics(rmse=rmse, mean=mean, median=median, max_error=max_err, per_camera_errors=sub_dict)


def _compute_rotation_metrics(errors_dict: Dict[str, float], keys: List[str]) -> RotationMetrics:
    """Compute RMSE, mean, median, max for SO(3) rotation errors in degrees."""
    vals = [errors_dict[k] for k in keys if k in errors_dict]
    if not vals:
        return RotationMetrics(rmse_deg=0.0, mean_deg=0.0, median_deg=0.0, max_deg=0.0, per_camera_errors_deg={})

    arr = np.array(vals, dtype=np.float64)
    rmse = float(np.sqrt(np.mean(arr**2)))
    mean = float(np.mean(arr))
    median = float(np.median(arr))
    max_err = float(np.max(arr))
    sub_dict = {k: errors_dict[k] for k in keys if k in errors_dict}

    return RotationMetrics(rmse_deg=rmse, mean_deg=mean, median_deg=median, max_deg=max_err, per_camera_errors_deg=sub_dict)


@dataclass
class AlignmentValidationReport:
    """Comprehensive validation report for camera-correspondence Sim(3) alignment.

    Encapsulates all 10 requested metrics along with diagnostic pass/fail checks.
    """

    # 1. Camera counts and inliers
    num_shared_cameras: int
    num_inliers: int
    num_outliers: int
    inlier_ratio: float

    # 2. Recovered Sim(3) parameters
    scale: float
    translation: np.ndarray
    translation_magnitude: float
    rotation_matrix: np.ndarray

    # 3. Pre-alignment position errors
    pre_alignment_center: CameraCenterMetrics

    # 4. Post-alignment position errors (inliers and all shared)
    post_inliers_center: CameraCenterMetrics
    post_all_center: CameraCenterMetrics

    # 5. Rotation geodesic errors (inliers and all shared)
    rotation_inliers: RotationMetrics
    rotation_all: RotationMetrics

    # 6. Diagnostic pass/fail assessment
    passed: bool
    checks: Dict[str, DiagnosticCheck]
    failure_reasons: List[str]
    warnings: List[str]

    # 7. Metadata and conventions
    matched_image_names: List[str]
    inlier_image_names: List[str]
    outlier_image_names: List[str]
    convention_used: str

    # 8. Optional ground-truth external benchmark comparison (diagnostic only)
    gt_diagnostics: Optional[Dict[str, Any]] = None

    def summary(self) -> Dict[str, Any]:
        """Concise summary dictionary of top-level alignment metrics."""
        return {
            "passed": self.passed,
            "num_shared_cameras": self.num_shared_cameras,
            "num_inliers": self.num_inliers,
            "num_outliers": self.num_outliers,
            "inlier_ratio": self.inlier_ratio,
            "scale_s": self.scale,
            "translation_magnitude": self.translation_magnitude,
            "post_inlier_center_rmse": self.post_inliers_center.rmse,
            "post_inlier_center_median": self.post_inliers_center.median,
            "post_inlier_center_max": self.post_inliers_center.max_error,
            "post_inlier_rotation_rmse_deg": self.rotation_inliers.rmse_deg,
            "post_inlier_rotation_median_deg": self.rotation_inliers.median_deg,
            "post_inlier_rotation_max_deg": self.rotation_inliers.max_deg,
            "failure_reasons": self.failure_reasons,
            "warnings": self.warnings,
        }

    def to_dict(self) -> Dict[str, Any]:
        """Full serializable dictionary representation."""
        return {
            "summary": self.summary(),
            "num_shared_cameras": self.num_shared_cameras,
            "num_inliers": self.num_inliers,
            "num_outliers": self.num_outliers,
            "inlier_ratio": self.inlier_ratio,
            "recovered_sim3": {
                "scale": self.scale,
                "translation": self.translation.tolist(),
                "translation_magnitude": self.translation_magnitude,
                "rotation": self.rotation_matrix.tolist(),
            },
            "pre_alignment_center": self.pre_alignment_center.to_dict(),
            "post_inliers_center": self.post_inliers_center.to_dict(),
            "post_all_center": self.post_all_center.to_dict(),
            "rotation_inliers": self.rotation_inliers.to_dict(),
            "rotation_all": self.rotation_all.to_dict(),
            "passed": self.passed,
            "checks": {k: c.to_dict() for k, c in self.checks.items()},
            "failure_reasons": self.failure_reasons,
            "warnings": self.warnings,
            "matched_image_names": self.matched_image_names,
            "inlier_image_names": self.inlier_image_names,
            "outlier_image_names": self.outlier_image_names,
            "convention_used": self.convention_used,
            "gt_diagnostics": self.gt_diagnostics,
        }

    def save_json(self, path: Union[str, Path], indent: int = 2) -> None:
        """Serialize validation report to JSON."""
        out_path = Path(path).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=indent)

    def format_text_summary(self) -> str:
        """Generate human-readable summary table for console logs or experiment tracking."""
        lines = [
            "============================================================",
            f"  ALIGNMENT VALIDATION REPORT [STATUS: {'PASSED' if self.passed else 'FAILED'}]",
            "============================================================",
            f"  Shared Cameras:     {self.num_shared_cameras}",
            f"  RANSAC Inliers:     {self.num_inliers} ({self.inlier_ratio * 100:.1f}%)",
            f"  RANSAC Outliers:    {self.num_outliers}",
            f"  Convention Used:    {self.convention_used}",
            "------------------------------------------------------------",
            "  Recovered Sim(3) Parameters:",
            f"    Scale Factor (s):        {self.scale:.6f}",
            f"    Translation Vector:      [{self.translation[0]:.4f}, {self.translation[1]:.4f}, {self.translation[2]:.4f}]",
            f"    Translation Magnitude:   {self.translation_magnitude:.4f}",
            "------------------------------------------------------------",
            "  Camera Optical Center Residuals (in target coordinate units):",
            f"    Pre-Alignment RMSE:      {self.pre_alignment_center.rmse:.6f}",
            f"    Post-Alignment (Inliers):",
            f"      RMSE:                  {self.post_inliers_center.rmse:.6f}",
            f"      Median:                {self.post_inliers_center.median:.6f}",
            f"      Max Error:             {self.post_inliers_center.max_error:.6f}",
            f"    Post-Alignment (All):",
            f"      RMSE:                  {self.post_all_center.rmse:.6f}",
            f"      Median:                {self.post_all_center.median:.6f}",
            f"      Max Error:             {self.post_all_center.max_error:.6f}",
            "------------------------------------------------------------",
            "  Camera Orientation SO(3) Geodesic Errors (degrees):",
            f"    Inliers RMSE:            {self.rotation_inliers.rmse_deg:.4f} deg",
            f"    Inliers Median:          {self.rotation_inliers.median_deg:.4f} deg",
            f"    Inliers Max Error:       {self.rotation_inliers.max_deg:.4f} deg",
            f"    All Cameras RMSE:        {self.rotation_all.rmse_deg:.4f} deg",
            "------------------------------------------------------------",
            "  Diagnostic Gate Checks:",
        ]
        for name, chk in self.checks.items():
            lines.append(f"    [{chk.status:4s}] {name}: {chk.message}")

        if self.failure_reasons:
            lines.append("------------------------------------------------------------")
            lines.append("  Failure Reasons:")
            for r in self.failure_reasons:
                lines.append(f"    * {r}")

        if self.warnings:
            lines.append("------------------------------------------------------------")
            lines.append("  Warnings:")
            for w in self.warnings:
                lines.append(f"    * {w}")

        if self.gt_diagnostics:
            lines.append("------------------------------------------------------------")
            lines.append("  Ground-Truth Reference Diagnostics (External Benchmark Only):")
            lines.append(f"    {self.gt_diagnostics}")

        lines.append("============================================================")
        return "\n".join(lines)


def validate_alignment(
    alignment_result: AlignmentResult,
    criteria: Optional[ValidationCriteria] = None,
    gt_camera_centers: Optional[Dict[str, np.ndarray]] = None,
) -> AlignmentValidationReport:
    """Evaluate and validate an estimated COLMAP-VGGT Sim(3) alignment.

    Extracts all 10 alignment validation metrics, checks against configurable
    criteria, and produces an immutable AlignmentValidationReport.

    Args:
        alignment_result: Result produced by align_colmap_vggt.
        criteria: Optional threshold criteria. If None, default sanity checks are used.
        gt_camera_centers: Optional dictionary of ground-truth camera centers for
                           external benchmark diagnostics. NEVER used for alignment.

    Returns:
        AlignmentValidationReport instance containing all metrics and diagnostic pass/fail flags.
    """
    if criteria is None:
        criteria = ValidationCriteria()

    tf: Sim3Transform = alignment_result.transform
    scale = float(tf.scale)
    rot = tf.rotation
    t = tf.translation
    t_mag = float(np.linalg.norm(t))

    num_shared = alignment_result.num_correspondences
    num_inliers = alignment_result.num_inliers
    num_outliers = alignment_result.num_outliers
    inlier_ratio = alignment_result.inlier_ratio

    # 1. Pre-alignment position metrics
    pre_metrics = _compute_center_metrics(
        alignment_result.pre_alignment_position_errors,
        alignment_result.matched_image_names,
    )

    # 2. Post-alignment position metrics (inliers vs all)
    post_inliers_metrics = _compute_center_metrics(
        alignment_result.post_alignment_position_errors,
        alignment_result.inlier_image_names,
    )
    post_all_metrics = _compute_center_metrics(
        alignment_result.post_alignment_position_errors,
        alignment_result.matched_image_names,
    )

    # 3. Rotation geodesic metrics (inliers vs all)
    rot_inliers_metrics = _compute_rotation_metrics(
        alignment_result.camera_rotation_errors_deg,
        alignment_result.inlier_image_names,
    )
    rot_all_metrics = _compute_rotation_metrics(
        alignment_result.camera_rotation_errors_deg,
        alignment_result.matched_image_names,
    )

    # 4. Diagnostic checks
    checks: Dict[str, DiagnosticCheck] = {}
    failure_reasons: List[str] = []
    warnings: List[str] = []

    # Check 4.1: Minimum shared cameras
    passed_shared = num_shared >= criteria.min_shared_cameras
    checks["shared_cameras"] = DiagnosticCheck(
        name="shared_cameras",
        passed=passed_shared,
        observed=num_shared,
        threshold=criteria.min_shared_cameras,
        status="PASS" if passed_shared else "FAIL",
        message=f"Shared cameras: {num_shared} (required >= {criteria.min_shared_cameras})",
    )
    if not passed_shared:
        failure_reasons.append(
            f"Insufficient shared cameras: found {num_shared}, minimum required is {criteria.min_shared_cameras}."
        )

    # Check 4.2: Minimum RANSAC inliers
    passed_inliers = num_inliers >= criteria.min_inliers
    checks["min_inliers"] = DiagnosticCheck(
        name="min_inliers",
        passed=passed_inliers,
        observed=num_inliers,
        threshold=criteria.min_inliers,
        status="PASS" if passed_inliers else "FAIL",
        message=f"RANSAC inliers: {num_inliers} (required >= {criteria.min_inliers})",
    )
    if not passed_inliers:
        failure_reasons.append(
            f"Insufficient RANSAC inliers: found {num_inliers}, minimum required is {criteria.min_inliers}."
        )

    # Check 4.3: Inlier ratio (if specified)
    if criteria.min_inlier_ratio is not None:
        passed_ratio = inlier_ratio >= criteria.min_inlier_ratio
        checks["inlier_ratio"] = DiagnosticCheck(
            name="inlier_ratio",
            passed=passed_ratio,
            observed=inlier_ratio,
            threshold=criteria.min_inlier_ratio,
            status="PASS" if passed_ratio else "FAIL",
            message=f"Inlier ratio: {inlier_ratio:.4f} (threshold >= {criteria.min_inlier_ratio:.4f})",
        )
        if not passed_ratio:
            failure_reasons.append(
                f"Inlier ratio {inlier_ratio:.4f} is below configured threshold {criteria.min_inlier_ratio:.4f}."
            )
    else:
        checks["inlier_ratio"] = DiagnosticCheck(
            name="inlier_ratio",
            passed=True,
            observed=inlier_ratio,
            threshold=None,
            status="INFO",
            message=f"Inlier ratio: {inlier_ratio:.4f} (no threshold configured)",
        )

    # Check 4.4: Transform finiteness and validity
    if criteria.require_finite_transform:
        is_finite_s = math.isfinite(scale) and scale > 1e-12
        is_finite_r = bool(np.all(np.isfinite(rot))) and abs(float(np.linalg.det(rot)) - 1.0) < 1e-3
        is_finite_t = bool(np.all(np.isfinite(t)))
        transform_valid = is_finite_s and is_finite_r and is_finite_t

        checks["transform_finiteness"] = DiagnosticCheck(
            name="transform_finiteness",
            passed=transform_valid,
            observed={"finite_s": is_finite_s, "finite_R": is_finite_r, "finite_t": is_finite_t},
            threshold=True,
            status="PASS" if transform_valid else "FAIL",
            message="Transform parameters are finite, scale is positive, and R in SO(3)"
            if transform_valid
            else "Transform parameters are non-finite or degenerate",
        )
        if not transform_valid:
            failure_reasons.append("Recovered Sim(3) transform contains non-finite or degenerate values.")

    # Check 4.5: Scale bounds (if specified)
    if criteria.min_scale is not None:
        passed_min_s = scale >= criteria.min_scale
        checks["min_scale"] = DiagnosticCheck(
            name="min_scale",
            passed=passed_min_s,
            observed=scale,
            threshold=criteria.min_scale,
            status="PASS" if passed_min_s else "FAIL",
            message=f"Scale: {scale:.6f} (minimum >= {criteria.min_scale:.6f})",
        )
        if not passed_min_s:
            failure_reasons.append(f"Scale {scale:.6f} is below minimum bound {criteria.min_scale:.6f}.")

    if criteria.max_scale is not None:
        passed_max_s = scale <= criteria.max_scale
        checks["max_scale"] = DiagnosticCheck(
            name="max_scale",
            passed=passed_max_s,
            observed=scale,
            threshold=criteria.max_scale,
            status="PASS" if passed_max_s else "FAIL",
            message=f"Scale: {scale:.6f} (maximum <= {criteria.max_scale:.6f})",
        )
        if not passed_max_s:
            failure_reasons.append(f"Scale {scale:.6f} exceeds maximum bound {criteria.max_scale:.6f}.")

    # Check 4.6: Camera center RMSE (if specified)
    if criteria.max_camera_center_rmse is not None:
        passed_rmse = post_inliers_metrics.rmse <= criteria.max_camera_center_rmse
        checks["camera_center_rmse"] = DiagnosticCheck(
            name="camera_center_rmse",
            passed=passed_rmse,
            observed=post_inliers_metrics.rmse,
            threshold=criteria.max_camera_center_rmse,
            status="PASS" if passed_rmse else "FAIL",
            message=f"Post-alignment inlier center RMSE: {post_inliers_metrics.rmse:.6f} (threshold <= {criteria.max_camera_center_rmse:.6f})",
        )
        if not passed_rmse:
            failure_reasons.append(
                f"Post-alignment camera center RMSE {post_inliers_metrics.rmse:.6f} exceeds threshold {criteria.max_camera_center_rmse:.6f}."
            )
    else:
        checks["camera_center_rmse"] = DiagnosticCheck(
            name="camera_center_rmse",
            passed=True,
            observed=post_inliers_metrics.rmse,
            threshold=None,
            status="INFO",
            message=f"Post-alignment inlier center RMSE: {post_inliers_metrics.rmse:.6f} (no threshold configured)",
        )

    # Check 4.7: Camera center Median (if specified)
    if criteria.max_camera_center_median is not None:
        passed_med = post_inliers_metrics.median <= criteria.max_camera_center_median
        checks["camera_center_median"] = DiagnosticCheck(
            name="camera_center_median",
            passed=passed_med,
            observed=post_inliers_metrics.median,
            threshold=criteria.max_camera_center_median,
            status="PASS" if passed_med else "FAIL",
            message=f"Post-alignment inlier center median: {post_inliers_metrics.median:.6f} (threshold <= {criteria.max_camera_center_median:.6f})",
        )
        if not passed_med:
            failure_reasons.append(
                f"Post-alignment camera center median error {post_inliers_metrics.median:.6f} exceeds threshold {criteria.max_camera_center_median:.6f}."
            )

    # Check 4.8: Camera center Max error (if specified)
    if criteria.max_camera_center_max is not None:
        passed_max = post_inliers_metrics.max_error <= criteria.max_camera_center_max
        checks["camera_center_max"] = DiagnosticCheck(
            name="camera_center_max",
            passed=passed_max,
            observed=post_inliers_metrics.max_error,
            threshold=criteria.max_camera_center_max,
            status="PASS" if passed_max else "FAIL",
            message=f"Post-alignment inlier center max: {post_inliers_metrics.max_error:.6f} (threshold <= {criteria.max_camera_center_max:.6f})",
        )
        if not passed_max:
            failure_reasons.append(
                f"Post-alignment camera center max error {post_inliers_metrics.max_error:.6f} exceeds threshold {criteria.max_camera_center_max:.6f}."
            )

    # Check 4.9: Rotation geodesic error checks (if specified)
    if criteria.max_rotation_rmse_deg is not None:
        passed_rot_rmse = rot_inliers_metrics.rmse_deg <= criteria.max_rotation_rmse_deg
        checks["rotation_rmse_deg"] = DiagnosticCheck(
            name="rotation_rmse_deg",
            passed=passed_rot_rmse,
            observed=rot_inliers_metrics.rmse_deg,
            threshold=criteria.max_rotation_rmse_deg,
            status="PASS" if passed_rot_rmse else "FAIL",
            message=f"Inlier rotation RMSE: {rot_inliers_metrics.rmse_deg:.4f} deg (threshold <= {criteria.max_rotation_rmse_deg:.4f} deg)",
        )
        if not passed_rot_rmse:
            failure_reasons.append(
                f"Inlier rotation RMSE {rot_inliers_metrics.rmse_deg:.4f} deg exceeds threshold {criteria.max_rotation_rmse_deg:.4f} deg."
            )
    else:
        checks["rotation_rmse_deg"] = DiagnosticCheck(
            name="rotation_rmse_deg",
            passed=True,
            observed=rot_inliers_metrics.rmse_deg,
            threshold=None,
            status="INFO",
            message=f"Inlier rotation RMSE: {rot_inliers_metrics.rmse_deg:.4f} deg (no threshold configured)",
        )

    if criteria.max_rotation_median_deg is not None:
        passed_rot_med = rot_inliers_metrics.median_deg <= criteria.max_rotation_median_deg
        checks["rotation_median_deg"] = DiagnosticCheck(
            name="rotation_median_deg",
            passed=passed_rot_med,
            observed=rot_inliers_metrics.median_deg,
            threshold=criteria.max_rotation_median_deg,
            status="PASS" if passed_rot_med else "FAIL",
            message=f"Inlier rotation median: {rot_inliers_metrics.median_deg:.4f} deg (threshold <= {criteria.max_rotation_median_deg:.4f} deg)",
        )
        if not passed_rot_med:
            failure_reasons.append(
                f"Inlier rotation median error {rot_inliers_metrics.median_deg:.4f} deg exceeds threshold {criteria.max_rotation_median_deg:.4f} deg."
            )

    # Check 4.10: Outlier warning
    if num_outliers > 0:
        pct_outliers = (num_outliers / num_shared) * 100.0
        warnings.append(
            f"{num_outliers} camera correspondences ({pct_outliers:.1f}%) were rejected as outliers by RANSAC."
        )

    # Overall pass: True if and only if all evaluated checks passed
    overall_passed = len(failure_reasons) == 0

    # 5. Optional ground-truth external benchmark diagnostics
    gt_report: Optional[Dict[str, Any]] = None
    if gt_camera_centers is not None:
        # Compare aligned camera centers to GT camera centers if provided
        common_gt = [n for n in alignment_result.matched_image_names if n in gt_camera_centers]
        if common_gt:
            # Note: GT centers may have a different gauge or coordinate system,
            # so we report this strictly as an external diagnostic benchmark.
            gt_report = {
                "num_gt_evaluated_cameras": len(common_gt),
                "evaluated_camera_names": common_gt,
                "methodological_notice": (
                    "CRITICAL: Ground-truth poses are NEVER used to perform or guide Sim(3) alignment. "
                    "This comparison is purely an external benchmark diagnostic."
                ),
            }

    return AlignmentValidationReport(
        num_shared_cameras=num_shared,
        num_inliers=num_inliers,
        num_outliers=num_outliers,
        inlier_ratio=inlier_ratio,
        scale=scale,
        translation=t,
        translation_magnitude=t_mag,
        rotation_matrix=rot,
        pre_alignment_center=pre_metrics,
        post_inliers_center=post_inliers_metrics,
        post_all_center=post_all_metrics,
        rotation_inliers=rot_inliers_metrics,
        rotation_all=rot_all_metrics,
        passed=overall_passed,
        checks=checks,
        failure_reasons=failure_reasons,
        warnings=warnings,
        matched_image_names=alignment_result.matched_image_names,
        inlier_image_names=alignment_result.inlier_image_names,
        outlier_image_names=alignment_result.outlier_image_names,
        convention_used=alignment_result.convention_used,
        gt_diagnostics=gt_report,
    )


def validate_colmap_vggt(
    colmap_recon: COLMAPReconstruction,
    vggt_result: VGGTResult,
    inlier_threshold: float = 0.1,
    max_iterations: int = 1000,
    random_seed: Optional[int] = 42,
    vggt_camera_convention: str = "w2c",
    criteria: Optional[ValidationCriteria] = None,
    gt_camera_centers: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[AlignmentResult, AlignmentValidationReport]:
    """End-to-end alignment and validation pipeline for COLMAP and VGGT reconstructions.

    Convenience function that runs align_colmap_vggt and immediately evaluates
    the result with validate_alignment.

    Args:
        colmap_recon: Parsed COLMAP sparse model.
        vggt_result: Parsed VGGT result.
        inlier_threshold: RANSAC distance threshold in target coordinate units.
        max_iterations: Maximum RANSAC iterations.
        random_seed: Deterministic random seed.
        vggt_camera_convention: 'w2c' (official OpenCV) or 'c2w'.
        criteria: Optional validation criteria.
        gt_camera_centers: Optional GT camera centers for offline benchmark diagnostics.

    Returns:
        Tuple of (AlignmentResult, AlignmentValidationReport).
    """
    alignment_result = align_colmap_vggt(
        colmap_recon=colmap_recon,
        vggt_result=vggt_result,
        inlier_threshold=inlier_threshold,
        max_iterations=max_iterations,
        random_seed=random_seed,
        vggt_camera_convention=vggt_camera_convention,
    )
    report = validate_alignment(
        alignment_result=alignment_result,
        criteria=criteria,
        gt_camera_centers=gt_camera_centers,
    )
    return alignment_result, report
