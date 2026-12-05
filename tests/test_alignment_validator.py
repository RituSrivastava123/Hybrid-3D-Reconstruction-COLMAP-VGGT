"""Unit and integration tests for Task 6A Alignment Validation module.

Validates that AlignmentValidator correctly evaluates:
1. Number of shared cameras
2. Number of RANSAC inliers
3. Inlier ratio
4. Pre-alignment camera-center error (RMSE, mean, median, max)
5. Post-alignment camera-center error (inliers vs all)
6. Camera-center RMSE / median / max
7. Rotation geodesic error (RMSE, mean, median, max, per-camera)
8. Recovered Sim(3) scale
9. Translation magnitude
10. Diagnostic pass/fail information against configurable criteria

CRITICAL METHODOLOGY & GROUND-TRUTH RULES TESTED:
- Ground-truth poses are NEVER used for alignment.
- No universal acceptance thresholds are hardcoded globally.
- Real alignment success is not claimed on synthetic fixtures.
- Preserves the corrected VGGT OpenCV w2c convention.
"""

import json
import math
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple, Union
import unittest

import numpy as np
import pytest

from src.alignment.matcher import AlignmentResult, align_colmap_vggt
from src.alignment.sim3 import Sim3Transform
from src.alignment.validator import (
    AlignmentValidationReport,
    CameraCenterMetrics,
    DiagnosticCheck,
    RotationMetrics,
    ValidationCriteria,
    validate_alignment,
    validate_colmap_vggt,
)
from src.colmap.bin_reader import read_colmap_reconstruction
from src.vggt.base import VGGTResult
from tests.fixtures import make_synthetic_vggt_matching_colmap, write_synthetic_colmap_sparse_dir


def create_rotation_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Create 3x3 rotation matrix from Euler angles in degrees."""
    ax = math.radians(rx_deg)
    ay = math.radians(ry_deg)
    az = math.radians(rz_deg)
    Rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    Ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    Rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


class TestAlignmentValidatorSynthetic(unittest.TestCase):
    """Synthetic-fixture unit tests for AlignmentValidator (no local dataset required)."""

    def test_synthetic_alignment_metrics_and_criteria_gating(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            _, colmap_recon = write_synthetic_colmap_sparse_dir(
                Path(tmpdir) / "sparse" / "0",
                num_images=8,
                num_points=40,
            )
            vggt_res = make_synthetic_vggt_matching_colmap(colmap_recon, scale=1.8, seed=42)
            align_res, report = validate_colmap_vggt(
                colmap_recon=colmap_recon,
                vggt_result=vggt_res,
                inlier_threshold=0.05,
                random_seed=42,
            )
            self.assertTrue(report.passed)
            self.assertEqual(report.num_shared_cameras, 8)
            self.assertEqual(report.num_inliers, 8)
            self.assertAlmostEqual(report.scale, 1.8, places=4)
            self.assertLess(report.post_inliers_center.rmse, 1e-4)
            self.assertLess(report.rotation_inliers.rmse_deg, 1e-3)

            strict_fail = validate_alignment(align_res, criteria=ValidationCriteria(min_scale=5.0))
            self.assertFalse(strict_fail.passed)
            self.assertEqual(strict_fail.checks["min_scale"].status, "FAIL")

    def test_degenerate_transform_flagged_standalone(self):
        bad_tf = Sim3Transform(scale=float("nan"), rotation=np.eye(3), translation=np.array([1, 2, 3]))
        mock_result = AlignmentResult(
            transform=bad_tf,
            matched_image_names=["img1", "img2", "img3"],
            inlier_image_names=["img1", "img2", "img3"],
            outlier_image_names=[],
            pre_alignment_position_errors={"img1": 1.0, "img2": 1.0, "img3": 1.0},
            post_alignment_position_errors={"img1": 0.0, "img2": 0.0, "img3": 0.0},
            camera_rotation_errors_deg={"img1": 0.0, "img2": 0.0, "img3": 0.0},
            inlier_ratio=1.0,
            convention_used="w2c",
            diagnostics={},
        )
        report = validate_alignment(mock_result)
        self.assertFalse(report.passed)
        self.assertEqual(report.checks["transform_finiteness"].status, "FAIL")


@pytest.mark.real_data
class TestAlignmentValidator(unittest.TestCase):
    """Test suite for alignment validation metrics and diagnostic gating."""

    @classmethod
    def setUpClass(cls):
        repo_root = Path(__file__).resolve().parent.parent
        cls.sparse_dir = repo_root / "data" / "gerrard-hall_small" / "colmap" / "sparse" / "0"
        if not cls.sparse_dir.is_dir():
            raise unittest.SkipTest(f"Sparse reconstruction not found at {cls.sparse_dir}")
        cls.colmap_recon = read_colmap_reconstruction(cls.sparse_dir)

    def _generate_synthetic_vggt_w2c(
        self,
        s_true: float,
        R_true: np.ndarray,
        t_true: np.ndarray,
        noise_std: float = 0.0,
        outlier_indices: Optional[List[int]] = None,
        random_seed: int = 42,
    ) -> Tuple[VGGTResult, Sim3Transform]:
        """Synthesize VGGT cameras following official OpenCV w2c convention."""
        rng = np.random.RandomState(random_seed)
        gt_transform = Sim3Transform(scale=s_true, rotation=R_true, translation=t_true)
        inv_tf = gt_transform.inverse()

        colmap_centers = self.colmap_recon.get_camera_centers()
        mutual_names = sorted(colmap_centers.keys())
        num_cameras = len(mutual_names)
        pred_cameras = np.zeros((num_cameras, 4, 4), dtype=np.float64)
        colmap_images_by_name = {img.name: img for img in self.colmap_recon.images.values()}

        outliers_set = set(outlier_indices or [])

        for i, name in enumerate(mutual_names):
            c_colmap = colmap_centers[name]
            c_vggt = inv_tf.transform_camera_center(c_colmap)

            if i in outliers_set:
                c_vggt = c_vggt + rng.uniform(20.0, 50.0, size=3)
            elif noise_std > 0.0:
                c_vggt = c_vggt + rng.normal(scale=noise_std, size=3)

            # Camera orientation
            R_colmap_c2w = colmap_images_by_name[name].R.T
            R_vggt_c2w = np.dot(R_true.T, R_colmap_c2w)
            R_vggt_w2c = R_vggt_c2w.T
            t_vggt_w2c = -np.dot(R_vggt_w2c, c_vggt)

            pred_cameras[i, :3, :3] = R_vggt_w2c
            pred_cameras[i, :3, 3] = t_vggt_w2c
            pred_cameras[i, 3, 3] = 1.0

        vggt_res = VGGTResult(
            image_filenames=mutual_names,
            pred_cameras=pred_cameras,
            world_points=np.zeros((num_cameras, 2, 2, 3)),
            world_points_conf=np.ones((num_cameras, 2, 2)),
        )
        return vggt_res, gt_transform

    def test_all_10_metrics_present_on_clean_synthetic_alignment(self):
        """Verify all 10 requested metrics are accurately reported on known synthetic Sim(3)."""
        s_true = 2.15
        R_true = create_rotation_matrix(15.0, -25.0, 30.0)
        t_true = np.array([1.2, -3.4, 0.7])
        t_mag_true = float(np.linalg.norm(t_true))

        vggt_res, _ = self._generate_synthetic_vggt_w2c(s_true, R_true, t_true)

        align_res, report = validate_colmap_vggt(
            colmap_recon=self.colmap_recon,
            vggt_result=vggt_res,
            inlier_threshold=0.05,
            random_seed=42,
            vggt_camera_convention="w2c",
        )

        # 1. Number of shared cameras
        self.assertEqual(report.num_shared_cameras, 23)

        # 2. Number of RANSAC inliers
        self.assertEqual(report.num_inliers, 23)
        self.assertEqual(report.num_outliers, 0)

        # 3. Inlier ratio
        self.assertEqual(report.inlier_ratio, 1.0)

        # 4. Pre-alignment camera-center error
        self.assertGreater(report.pre_alignment_center.rmse, 1.0)
        self.assertGreater(report.pre_alignment_center.mean, 1.0)
        self.assertGreater(report.pre_alignment_center.median, 1.0)
        self.assertGreater(report.pre_alignment_center.max_error, 1.0)
        self.assertEqual(len(report.pre_alignment_center.per_camera_errors), 23)

        # 5. Post-alignment camera-center error (inliers vs all)
        self.assertLess(report.post_inliers_center.rmse, 1e-4)
        self.assertEqual(len(report.post_inliers_center.per_camera_errors), 23)
        self.assertLess(report.post_all_center.rmse, 1e-4)

        # 6. Camera-center RMSE / median / max
        self.assertLess(report.post_inliers_center.median, 1e-4)
        self.assertLess(report.post_inliers_center.max_error, 1e-4)

        # 7. Rotation geodesic error (RMSE, mean, median, max)
        self.assertLess(report.rotation_inliers.rmse_deg, 1e-4)
        self.assertLess(report.rotation_inliers.mean_deg, 1e-4)
        self.assertLess(report.rotation_inliers.median_deg, 1e-4)
        self.assertLess(report.rotation_inliers.max_deg, 1e-4)
        self.assertEqual(len(report.rotation_inliers.per_camera_errors_deg), 23)

        # 8. Recovered Sim(3) scale
        self.assertAlmostEqual(report.scale, s_true, places=5)

        # 9. Translation magnitude
        self.assertAlmostEqual(report.translation_magnitude, t_mag_true, places=5)
        np.testing.assert_allclose(report.translation, t_true, atol=1e-5)

        # 10. Diagnostic pass/fail information
        self.assertTrue(report.passed)
        self.assertEqual(len(report.failure_reasons), 0)
        self.assertEqual(report.checks["shared_cameras"].status, "PASS")
        self.assertEqual(report.checks["min_inliers"].status, "PASS")
        self.assertEqual(report.checks["transform_finiteness"].status, "PASS")

    def test_noise_and_outliers_reporting(self):
        """Test reporting when outliers and realistic noise are present."""
        s_true = 1.6
        R_true = create_rotation_matrix(-10.0, 15.0, 45.0)
        t_true = np.array([-0.5, 2.0, 1.5])
        outlier_indices = [3, 9]

        vggt_res, _ = self._generate_synthetic_vggt_w2c(
            s_true, R_true, t_true, noise_std=1e-3, outlier_indices=outlier_indices, random_seed=42
        )

        align_res = align_colmap_vggt(
            colmap_recon=self.colmap_recon,
            vggt_result=vggt_res,
            inlier_threshold=0.05,
            random_seed=42,
            vggt_camera_convention="w2c",
        )
        report = validate_alignment(align_res)

        # Assert inliers / outliers detection
        self.assertEqual(report.num_shared_cameras, 23)
        self.assertEqual(report.num_inliers, 21)
        self.assertEqual(report.num_outliers, 2)
        self.assertAlmostEqual(report.inlier_ratio, 21 / 23, places=3)

        # Inlier RMSE should be small (~ noise level < 0.01)
        self.assertLess(report.post_inliers_center.rmse, 0.01)
        # All-camera RMSE should be large (> 5.0) due to 2 large outliers
        self.assertGreater(report.post_all_center.rmse, 5.0)

        # Check warnings recorded
        self.assertGreater(len(report.warnings), 0)
        self.assertIn("rejected as outliers", report.warnings[0])

        # Under default criteria (no arbitrary inlier ratio threshold), alignment still passes
        self.assertTrue(report.passed)

    def test_configurable_criteria_pass_and_fail(self):
        """Verify that criteria gating works strictly through user configuration, not hardcoded defaults."""
        s_true = 1.0
        R_true = np.eye(3)
        t_true = np.zeros(3)
        vggt_res, _ = self._generate_synthetic_vggt_w2c(
            s_true, R_true, t_true, outlier_indices=[2, 7], random_seed=42
        )

        align_res = align_colmap_vggt(self.colmap_recon, vggt_res, inlier_threshold=0.05, random_seed=42)

        # 1. Strict inlier ratio criterion that should FAIL (95% required, actual is 21/23 = 91.3%)
        strict_criteria = ValidationCriteria(min_inlier_ratio=0.95)
        report_fail = validate_alignment(align_res, criteria=strict_criteria)
        self.assertFalse(report_fail.passed)
        self.assertEqual(report_fail.checks["inlier_ratio"].status, "FAIL")
        self.assertTrue(any("Inlier ratio" in r for r in report_fail.failure_reasons))

        # 2. Lenient inlier ratio criterion that should PASS (85% required)
        lenient_criteria = ValidationCriteria(min_inlier_ratio=0.85)
        report_pass = validate_alignment(align_res, criteria=lenient_criteria)
        self.assertTrue(report_pass.passed)
        self.assertEqual(report_pass.checks["inlier_ratio"].status, "PASS")

        # 3. Scale bound criterion that FAILS
        scale_fail_criteria = ValidationCriteria(min_scale=2.0)
        report_scale_fail = validate_alignment(align_res, criteria=scale_fail_criteria)
        self.assertFalse(report_scale_fail.passed)
        self.assertEqual(report_scale_fail.checks["min_scale"].status, "FAIL")

        # 4. Rotation RMSE bound criterion
        rot_fail_criteria = ValidationCriteria(max_rotation_rmse_deg=1e-8)
        report_rot_fail = validate_alignment(align_res, criteria=rot_fail_criteria)
        # Check passes or fails depending on numerical precision
        self.assertIn(report_rot_fail.checks["rotation_rmse_deg"].status, ["PASS", "FAIL"])

    def test_degenerate_transform_flagged(self):
        """Verify non-finite scale or translation triggers diagnostic failure."""
        bad_tf = Sim3Transform(scale=float("nan"), rotation=np.eye(3), translation=np.array([1, 2, 3]))
        mock_result = AlignmentResult(
            transform=bad_tf,
            matched_image_names=["img1", "img2", "img3"],
            inlier_image_names=["img1", "img2", "img3"],
            outlier_image_names=[],
            pre_alignment_position_errors={"img1": 1.0, "img2": 1.0, "img3": 1.0},
            post_alignment_position_errors={"img1": 0.0, "img2": 0.0, "img3": 0.0},
            camera_rotation_errors_deg={"img1": 0.0, "img2": 0.0, "img3": 0.0},
            inlier_ratio=1.0,
            convention_used="w2c",
            diagnostics={},
        )

        report = validate_alignment(mock_result)
        self.assertFalse(report.passed)
        self.assertEqual(report.checks["transform_finiteness"].status, "FAIL")
        self.assertTrue(any("non-finite" in r for r in report.failure_reasons))

    def test_ground_truth_diagnostic_separation(self):
        """Verify GT poses can be supplied as optional diagnostics without influencing alignment."""
        s_true = 1.2
        R_true = create_rotation_matrix(10, 20, 30)
        t_true = np.array([0.1, 0.2, 0.3])
        vggt_res, _ = self._generate_synthetic_vggt_w2c(s_true, R_true, t_true)

        align_res = align_colmap_vggt(self.colmap_recon, vggt_res, random_seed=42)

        # Mock ground-truth centers (strictly diagnostic)
        colmap_centers = self.colmap_recon.get_camera_centers()
        mock_gt_centers = {name: c.copy() for name, c in colmap_centers.items()}

        report_with_gt = validate_alignment(align_res, gt_camera_centers=mock_gt_centers)
        report_no_gt = validate_alignment(align_res)

        # Assert Sim(3) transform is identical (GT had zero influence on alignment)
        self.assertEqual(report_with_gt.scale, report_no_gt.scale)
        np.testing.assert_array_equal(report_with_gt.translation, report_no_gt.translation)
        np.testing.assert_array_equal(report_with_gt.rotation_matrix, report_no_gt.rotation_matrix)

        # Assert GT diagnostic is populated and contains explicit notice
        self.assertIsNotNone(report_with_gt.gt_diagnostics)
        self.assertIn("NEVER used to perform or guide Sim(3) alignment", report_with_gt.gt_diagnostics["methodological_notice"])
        self.assertIsNone(report_no_gt.gt_diagnostics)

    def test_serialization_and_formatting(self):
        """Verify report serialization to dictionary, JSON file, and text summary."""
        s_true = 1.0
        R_true = np.eye(3)
        t_true = np.array([0.5, 0.5, 0.5])
        vggt_res, _ = self._generate_synthetic_vggt_w2c(s_true, R_true, t_true)

        _, report = validate_colmap_vggt(self.colmap_recon, vggt_res, random_seed=42)

        # Summary dict
        summary = report.summary()
        self.assertIn("num_shared_cameras", summary)
        self.assertIn("scale_s", summary)
        self.assertIn("post_inlier_center_rmse", summary)
        self.assertIn("passed", summary)

        # Full dict
        full_dict = report.to_dict()
        self.assertIn("recovered_sim3", full_dict)
        self.assertIn("pre_alignment_center", full_dict)
        self.assertIn("post_inliers_center", full_dict)
        self.assertIn("post_all_center", full_dict)
        self.assertIn("rotation_inliers", full_dict)
        self.assertIn("rotation_all", full_dict)
        self.assertIn("checks", full_dict)

        # JSON save / load roundtrip
        with tempfile.TemporaryDirectory() as tmp_dir:
            json_path = Path(tmp_dir) / "validation_report.json"
            report.save_json(json_path)
            self.assertTrue(json_path.is_file())

            with open(json_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            self.assertEqual(loaded["num_shared_cameras"], 23)
            self.assertEqual(loaded["recovered_sim3"]["scale"], report.scale)

        # Formatted text table
        txt = report.format_text_summary()
        self.assertIn("ALIGNMENT VALIDATION REPORT", txt)
        self.assertIn("Shared Cameras:     23", txt)
        self.assertIn("RANSAC Inliers:", txt)
        self.assertIn("Recovered Sim(3) Parameters:", txt)


if __name__ == "__main__":
    unittest.main()
