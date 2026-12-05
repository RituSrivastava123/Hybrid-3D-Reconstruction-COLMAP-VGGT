"""Unit and integration tests for Sim(3) Umeyama alignment and camera matching.

Includes:
1. Pure translation
2. Pure rotation
3. Pure scale
4. Combined 7-DoF Sim(3)
5. Small numerical noise tolerance
6. Robustness against outlier correspondences
7. Insufficient correspondences (< 3)
8. Degenerate/collinear camera configurations
9. Transforming points (shapes (N, 3) and (S, H, W, 3))
10. Transforming camera centers
11. Rotation geodesic error in SO(3)
12. Deterministic results with fixed random seed
13. Mathematical integration test on Gerrard Hall prototype data using a KNOWN
    synthetic transformation. (Explicitly labeled as synthetic test data, NOT research evidence).
"""

import math
from pathlib import Path
import unittest

import numpy as np
import pytest

from src.alignment.matcher import AlignmentResult, align_colmap_vggt
from src.alignment.sim3 import (
    Sim3Transform,
    ransac_umeyama_sim3,
    so3_geodesic_distance,
    so3_geodesic_distance_deg,
    umeyama_sim3,
)
from src.colmap.bin_reader import read_colmap_reconstruction
from src.vggt.base import VGGTResult


def create_rotation_matrix(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Create 3x3 rotation matrix from Euler angles in degrees."""
    ax = math.radians(rx_deg)
    ay = math.radians(ry_deg)
    az = math.radians(rz_deg)
    Rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    Ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    Rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


class TestSim3Math(unittest.TestCase):
    """Unit tests for closed-form Umeyama Sim(3) mathematics."""

    def test_pure_translation(self):
        rng = np.random.RandomState(42)
        src = rng.randn(10, 3)
        t_true = np.array([2.5, -4.1, 7.8])
        dst = src + t_true

        transform = umeyama_sim3(src, dst)
        self.assertAlmostEqual(transform.scale, 1.0, places=6)
        np.testing.assert_allclose(transform.rotation, np.eye(3), atol=1e-6)
        np.testing.assert_allclose(transform.translation, t_true, atol=1e-6)

    def test_pure_rotation(self):
        rng = np.random.RandomState(42)
        src = rng.randn(12, 3)
        R_true = create_rotation_matrix(35.0, -20.0, 65.0)
        dst = src @ R_true.T

        transform = umeyama_sim3(src, dst)
        self.assertAlmostEqual(transform.scale, 1.0, places=6)
        np.testing.assert_allclose(transform.rotation, R_true, atol=1e-6)
        np.testing.assert_allclose(transform.translation, np.zeros(3), atol=1e-6)

    def test_pure_scale(self):
        rng = np.random.RandomState(42)
        src = rng.randn(15, 3)
        s_true = 3.75
        dst = s_true * src

        transform = umeyama_sim3(src, dst)
        self.assertAlmostEqual(transform.scale, s_true, places=6)
        np.testing.assert_allclose(transform.rotation, np.eye(3), atol=1e-6)
        np.testing.assert_allclose(transform.translation, np.zeros(3), atol=1e-6)

    def test_combined_sim3(self):
        rng = np.random.RandomState(123)
        src = rng.randn(20, 3)
        s_true = 2.45
        R_true = create_rotation_matrix(-15.0, 40.0, 110.0)
        t_true = np.array([-1.5, 3.2, 0.9])

        dst = s_true * (src @ R_true.T) + t_true

        transform = umeyama_sim3(src, dst)
        self.assertAlmostEqual(transform.scale, s_true, places=6)
        np.testing.assert_allclose(transform.rotation, R_true, atol=1e-6)
        np.testing.assert_allclose(transform.translation, t_true, atol=1e-6)

    def test_small_numerical_noise(self):
        rng = np.random.RandomState(2024)
        src = rng.randn(25, 3)
        s_true = 1.5
        R_true = create_rotation_matrix(10.0, -15.0, 20.0)
        t_true = np.array([0.5, -0.5, 1.0])

        dst_clean = s_true * (src @ R_true.T) + t_true
        noise = rng.normal(scale=1e-4, size=dst_clean.shape)
        dst_noisy = dst_clean + noise

        transform = umeyama_sim3(src, dst_noisy)
        self.assertAlmostEqual(transform.scale, s_true, places=3)
        self.assertLess(so3_geodesic_distance_deg(transform.rotation, R_true), 0.1)
        np.testing.assert_allclose(transform.translation, t_true, atol=1e-3)

    def test_outlier_correspondences_ransac(self):
        rng = np.random.RandomState(42)
        src = rng.randn(20, 3)
        s_true = 2.0
        R_true = create_rotation_matrix(25.0, -30.0, 45.0)
        t_true = np.array([1.0, 2.0, -1.0])
        dst = s_true * (src @ R_true.T) + t_true

        # Corrupt 4 points with massive outliers
        outlier_indices = [3, 7, 12, 18]
        for idx in outlier_indices:
            dst[idx] += rng.uniform(low=50.0, high=100.0, size=3)

        transform, inliers, diag = ransac_umeyama_sim3(
            src, dst, inlier_threshold=0.1, max_iterations=500, random_seed=42
        )

        # Assert inliers detected correctly
        self.assertEqual(int(np.sum(inliers)), 16)
        for idx in outlier_indices:
            self.assertFalse(inliers[idx], f"Outlier {idx} was not rejected by RANSAC.")

        # Assert transformation recovered accurately
        self.assertAlmostEqual(transform.scale, s_true, places=5)
        self.assertLess(so3_geodesic_distance_deg(transform.rotation, R_true), 1e-4)
        np.testing.assert_allclose(transform.translation, t_true, atol=1e-5)

    def test_insufficient_correspondences_raises(self):
        src = np.array([[0, 0, 0], [1, 0, 0]])  # Only 2 points
        dst = np.array([[0, 0, 1], [1, 0, 1]])
        with self.assertRaises(ValueError):
            umeyama_sim3(src, dst)

    def test_collinear_degeneracy_raises(self):
        # 4 points along a straight line (collinear)
        src = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2], [3, 3, 3]], dtype=np.float64)
        dst = src + np.array([1, 2, 3])
        with self.assertRaises(ValueError):
            umeyama_sim3(src, dst)

    def test_transform_points_and_camera_centers(self):
        s_true = 2.0
        R_true = create_rotation_matrix(90.0, 0.0, 0.0)
        t_true = np.array([1.0, 2.0, 3.0])
        tf = Sim3Transform(scale=s_true, rotation=R_true, translation=t_true)

        # Single camera center
        center = np.array([0.0, 1.0, 0.0])
        aligned_c = tf.transform_camera_center(center)
        # R rotates [0, 1, 0] around X by 90 deg -> [0, 0, 1]
        # s * [0, 0, 1] = [0, 0, 2] + [1, 2, 3] = [1, 2, 5]
        np.testing.assert_allclose(aligned_c, [1.0, 2.0, 5.0], atol=1e-6)

        # Dense point map (S, H, W, 3)
        dense_pts = np.zeros((2, 4, 4, 3))
        dense_pts[0, 0, 0] = [0.0, 1.0, 0.0]
        aligned_dense = tf.transform_points(dense_pts)
        self.assertEqual(aligned_dense.shape, (2, 4, 4, 3))
        np.testing.assert_allclose(aligned_dense[0, 0, 0], [1.0, 2.0, 5.0], atol=1e-6)

    def test_so3_geodesic_distance(self):
        R1 = np.eye(3)
        R2 = create_rotation_matrix(30.0, 0.0, 0.0)
        dist_rad = so3_geodesic_distance(R1, R2)
        dist_deg = so3_geodesic_distance_deg(R1, R2)

        self.assertAlmostEqual(dist_deg, 30.0, places=5)
        self.assertAlmostEqual(dist_rad, math.radians(30.0), places=5)
        # Identity distance is 0
        self.assertAlmostEqual(so3_geodesic_distance(R1, R1), 0.0, places=6)

    def test_determinism_fixed_seed(self):
        rng = np.random.RandomState(42)
        src = rng.randn(15, 3)
        dst = 1.8 * (src @ create_rotation_matrix(20, -10, 30).T) + np.array([1, -1, 2])
        # Add 2 outliers
        dst[0] += 50.0
        dst[1] += 50.0

        tf1, in1, _ = ransac_umeyama_sim3(src, dst, inlier_threshold=0.1, random_seed=42)
        tf2, in2, _ = ransac_umeyama_sim3(src, dst, inlier_threshold=0.1, random_seed=42)

        self.assertEqual(tf1.scale, tf2.scale)
        np.testing.assert_array_equal(tf1.rotation, tf2.rotation)
        np.testing.assert_array_equal(tf1.translation, tf2.translation)
        np.testing.assert_array_equal(in1, in2)


@pytest.mark.real_data
class TestCOLMAPVGGTAlignmentIntegration(unittest.TestCase):
    """Integration test: validates alignment on Gerrard Hall prototype data.

    METHODOLOGICAL NOTICE:
    This test uses SYNTHETIC VGGT camera data generated by applying a known Sim(3)
    transformation to the verified COLMAP reconstruction.
    It serves strictly as a mathematical integration test.
    It is NOT empirical evidence of real COLMAP <-> VGGT alignment.
    """

    @classmethod
    def setUpClass(cls):
        repo_root = Path(__file__).resolve().parent.parent
        cls.sparse_dir = repo_root / "data" / "gerrard-hall_small" / "colmap" / "sparse" / "0"
        if not cls.sparse_dir.is_dir():
            raise unittest.SkipTest(f"Sparse reconstruction not found at {cls.sparse_dir}")
        cls.colmap_recon = read_colmap_reconstruction(cls.sparse_dir)

    def test_synthetic_known_sim3_recovery_on_prototype_cameras(self):
        # Ground-truth known synthetic transformation (for mathematical verification only)
        s_true = 1.85
        R_true = create_rotation_matrix(25.0, -15.0, 40.0)
        t_true = np.array([0.8, -1.2, 2.5])
        gt_transform = Sim3Transform(scale=s_true, rotation=R_true, translation=t_true)

        # 1. Synthesize VGGT cameras from COLMAP camera centers
        # Since C_COLMAP = s * R * C_VGGT + t, the inverse mapping is:
        # C_VGGT = (1/s) * R^T * (C_COLMAP - t)
        inv_tf = gt_transform.inverse()

        colmap_centers = self.colmap_recon.get_camera_centers()
        mutual_names = sorted(colmap_centers.keys())
        self.assertEqual(len(mutual_names), 23, "Expected 23 registered COLMAP cameras.")

        num_cameras = len(mutual_names)
        pred_cameras = np.zeros((num_cameras, 4, 4), dtype=np.float64)

        colmap_images_by_name = {img.name: img for img in self.colmap_recon.images.values()}

        for i, name in enumerate(mutual_names):
            c_colmap = colmap_centers[name]
            c_vggt = inv_tf.transform_camera_center(c_colmap)

            # Camera orientation: R_COLMAP_c2w = R_true * R_VGGT_c2w => R_VGGT_c2w = R_true^T * R_COLMAP_c2w
            R_colmap_c2w = colmap_images_by_name[name].R.T
            R_vggt_c2w = np.dot(R_true.T, R_colmap_c2w)

            # Official VGGT OpenCV w2c convention: X_cam = R_w2c * X_world + t_w2c
            # R_w2c = R_c2w^T, t_w2c = -R_w2c * C_world
            R_vggt_w2c = R_vggt_c2w.T
            t_vggt_w2c = -np.dot(R_vggt_w2c, c_vggt)

            pred_cameras[i, :3, :3] = R_vggt_w2c
            pred_cameras[i, :3, 3] = t_vggt_w2c
            pred_cameras[i, 3, 3] = 1.0

        # Construct synthetic VGGTResult (explicitly labeled synthetic)
        synthetic_points = np.zeros((num_cameras, 4, 4, 3))
        synthetic_conf = np.ones((num_cameras, 4, 4)) * 5.0

        synthetic_vggt = VGGTResult(
            image_filenames=mutual_names,
            pred_cameras=pred_cameras,
            world_points=synthetic_points,
            world_points_conf=synthetic_conf,
        )

        # 2. Execute alignment using default official w2c convention
        result: AlignmentResult = align_colmap_vggt(
            colmap_recon=self.colmap_recon,
            vggt_result=synthetic_vggt,
            inlier_threshold=0.05,  # 5 cm in COLMAP units
            max_iterations=500,
            random_seed=42,
            vggt_camera_convention="w2c",
        )

        # 3. Assert mathematical recovery of known transformation
        self.assertEqual(result.num_correspondences, 23)
        self.assertEqual(result.num_inliers, 23)
        self.assertEqual(result.num_outliers, 0)
        self.assertEqual(result.inlier_ratio, 1.0)

        # Numerical accuracy: recovery within 1e-5
        self.assertAlmostEqual(result.transform.scale, s_true, places=5)
        rot_error_to_gt = so3_geodesic_distance_deg(result.transform.rotation, R_true)
        self.assertLess(rot_error_to_gt, 1e-4, f"Rotation error {rot_error_to_gt} deg too large")
        np.testing.assert_allclose(result.transform.translation, t_true, atol=1e-5)

        # Post-alignment camera position errors should be near zero (< 1e-4)
        for name, err in result.post_alignment_position_errors.items():
            self.assertLess(err, 1e-4, f"Camera {name} position error {err} too large")

        # Post-alignment camera rotation errors should be near zero (< 1e-4 deg)
        for name, rot_err in result.camera_rotation_errors_deg.items():
            self.assertLess(rot_err, 1e-4, f"Camera {name} rotation error {rot_err} too large")

    def test_outlier_rejection_on_prototype_cameras(self):
        # Ground-truth known synthetic transformation
        s_true = 1.5
        R_true = create_rotation_matrix(10.0, 20.0, -30.0)
        t_true = np.array([1.0, 1.0, 1.0])
        gt_transform = Sim3Transform(scale=s_true, rotation=R_true, translation=t_true)
        inv_tf = gt_transform.inverse()

        colmap_centers = self.colmap_recon.get_camera_centers()
        mutual_names = sorted(colmap_centers.keys())
        num_cameras = len(mutual_names)
        pred_cameras = np.zeros((num_cameras, 4, 4), dtype=np.float64)

        colmap_images_by_name = {img.name: img for img in self.colmap_recon.images.values()}

        for i, name in enumerate(mutual_names):
            c_colmap = colmap_centers[name]
            c_vggt = inv_tf.transform_camera_center(c_colmap)
            # Add 2 large position outliers
            if i in (4, 11):
                c_vggt = c_vggt + np.array([10.0, -10.0, 15.0])

            R_colmap_c2w = colmap_images_by_name[name].R.T
            R_vggt_c2w = np.dot(R_true.T, R_colmap_c2w)
            R_vggt_w2c = R_vggt_c2w.T
            t_vggt_w2c = -np.dot(R_vggt_w2c, c_vggt)

            pred_cameras[i, :3, :3] = R_vggt_w2c
            pred_cameras[i, :3, 3] = t_vggt_w2c
            pred_cameras[i, 3, 3] = 1.0

        synthetic_vggt = VGGTResult(
            image_filenames=mutual_names,
            pred_cameras=pred_cameras,
            world_points=np.zeros((num_cameras, 2, 2, 3)),
            world_points_conf=np.ones((num_cameras, 2, 2)),
        )

        result: AlignmentResult = align_colmap_vggt(
            colmap_recon=self.colmap_recon,
            vggt_result=synthetic_vggt,
            inlier_threshold=0.1,
            random_seed=42,
            vggt_camera_convention="w2c",
        )

        self.assertEqual(result.num_correspondences, 23)
        self.assertEqual(result.num_inliers, 21)
        self.assertEqual(result.num_outliers, 2)
        self.assertIn(mutual_names[4], result.outlier_image_names)
        self.assertIn(mutual_names[11], result.outlier_image_names)
        self.assertAlmostEqual(result.transform.scale, s_true, places=5)


if __name__ == "__main__":
    unittest.main()
