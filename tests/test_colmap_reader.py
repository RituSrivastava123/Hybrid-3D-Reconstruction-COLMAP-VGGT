"""Unit tests for COLMAP binary reader on Gerrard Hall prototype data.

Verifies:
1. Parsing of cameras.bin, images.bin, and points3D.bin.
2. Verified baseline metrics on data/gerrard-hall_small/colmap/sparse/0/:
   - 23 registered images
   - 10,044 3D points
   - Mean reprojection error ~1.0577 px
   - 1 calibrated camera model
3. Extracted data fields:
   - Camera intrinsics K (3x3)
   - Extrinsic rotation R and translation t
   - Camera optical center C = -R^T * t
   - Point coordinates (XYZ), RGB colors, reprojection errors, and track lengths.
"""

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pytest

from src.colmap.bin_reader import (
    COLMAPReconstruction,
    qvec2rotmat,
    rotmat2qvec,
    read_cameras_binary,
    read_images_binary,
    read_points3D_binary,
    read_colmap_reconstruction,
)
from tests.fixtures import write_synthetic_colmap_sparse_dir


class TestCOLMAPBinaryReaderSynthetic(unittest.TestCase):
    """Synthetic binary COLMAP fixture tests (run everywhere without local dataset)."""

    def test_synthetic_binary_roundtrip_and_summary(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sparse_dir, expected = write_synthetic_colmap_sparse_dir(
                Path(tmpdir) / "sparse" / "0",
                num_images=6,
                num_points=45,
            )
            recon = read_colmap_reconstruction(sparse_dir)
            self.assertEqual(recon.num_cameras, 1)
            self.assertEqual(recon.num_images, 6)
            self.assertEqual(recon.num_points3D, 45)
            self.assertEqual(recon.cameras[1].model_name, "SIMPLE_RADIAL")
            self.assertEqual(recon.get_xyz().shape, (45, 3))
            self.assertEqual(recon.get_rgb().shape, (45, 3))
            centers = recon.get_camera_centers()
            self.assertEqual(len(centers), 6)
            for name, c in centers.items():
                np.testing.assert_allclose(c, expected.get_camera_centers()[name], atol=1e-6)
            summary = recon.summary()
            self.assertEqual(summary["num_registered_images"], 6)
            self.assertEqual(summary["num_points3D"], 45)


@pytest.mark.real_data
class TestCOLMAPBinaryReader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Resolve path to gerrard-hall_small sparse model
        repo_root = Path(__file__).resolve().parent.parent
        cls.sparse_dir = repo_root / "data" / "gerrard-hall_small" / "colmap" / "sparse" / "0"
        if not cls.sparse_dir.is_dir():
            raise unittest.SkipTest(f"Prototype sparse directory not found at {cls.sparse_dir}")

    def test_read_cameras_binary(self):
        cameras_path = self.sparse_dir / "cameras.bin"
        cameras = read_cameras_binary(cameras_path)

        self.assertEqual(len(cameras), 1, "Expected exactly 1 camera model.")
        cam = cameras[1]
        self.assertEqual(cam.id, 1)
        self.assertEqual(cam.model_id, 2)  # SIMPLE_RADIAL
        self.assertEqual(cam.model_name, "SIMPLE_RADIAL")
        self.assertEqual(cam.width, 5616)
        self.assertEqual(cam.height, 3744)
        self.assertEqual(len(cam.params), 4)

        # Verify intrinsic matrix K is 3x3 with non-zero focal length and principal points
        K = cam.K
        self.assertEqual(K.shape, (3, 3))
        self.assertAlmostEqual(K[0, 0], K[1, 1], places=5, msg="fx and fy should be equal for SIMPLE_RADIAL")
        self.assertGreater(K[0, 0], 0.0, "Focal length must be positive")
        self.assertGreater(K[0, 2], 0.0, "Principal point cx must be positive")
        self.assertGreater(K[1, 2], 0.0, "Principal point cy must be positive")
        self.assertEqual(K[2, 2], 1.0)

    def test_read_images_binary(self):
        images_path = self.sparse_dir / "images.bin"
        images = read_images_binary(images_path)

        # Baseline: exactly 23 registered images
        self.assertEqual(len(images), 23, "Expected 23 registered images.")

        for img_id, img in images.items():
            self.assertIsInstance(img.name, str)
            self.assertTrue(img.name.endswith(".JPG"), f"Unexpected image name format: {img.name}")
            self.assertEqual(img.camera_id, 1)
            self.assertEqual(img.qvec.shape, (4,))
            self.assertEqual(img.tvec.shape, (3,))

            # Quaternion unit norm check
            q_norm = np.linalg.norm(img.qvec)
            self.assertAlmostEqual(q_norm, 1.0, places=5, msg=f"Quaternion not normalized for {img.name}")

            # Rotation matrix orthonormal check: R * R^T = I and det(R) = +1
            R = img.R
            self.assertEqual(R.shape, (3, 3))
            np.testing.assert_allclose(np.dot(R, R.T), np.eye(3), atol=1e-6)
            self.assertAlmostEqual(np.linalg.det(R), 1.0, places=5)

            # Optical center C = -R^T * t
            C = img.center
            self.assertEqual(C.shape, (3,))
            self.assertFalse(np.isnan(C).any(), f"NaN in optical center for {img.name}")
            self.assertFalse(np.isinf(C).any(), f"Inf in optical center for {img.name}")

            # Verify 2D point arrays
            self.assertEqual(img.xys.ndim, 2)
            self.assertEqual(img.xys.shape[1], 2)
            self.assertEqual(len(img.point3D_ids), len(img.xys))

    def test_read_points3D_binary(self):
        points_path = self.sparse_dir / "points3D.bin"
        points3D = read_points3D_binary(points_path)

        # Baseline: exactly 10,044 points
        self.assertEqual(len(points3D), 10044, "Expected exactly 10,044 3D points.")

        errors = [p.error for p in points3D.values()]
        mean_error = float(np.mean(errors))
        track_lengths = [p.track_length for p in points3D.values()]
        mean_track = float(np.mean(track_lengths))

        # Baseline: mean reprojection error ~ 1.0577 px
        self.assertAlmostEqual(mean_error, 1.057712, places=4,
                               msg=f"Mean reprojection error {mean_error} diverges from baseline 1.0577 px")

        # Baseline: mean track length ~ 3.345
        self.assertAlmostEqual(mean_track, 3.345281, places=3,
                               msg=f"Mean track length {mean_track} diverges from baseline 3.345")

        # Check sample point properties
        first_pt = next(iter(points3D.values()))
        self.assertEqual(first_pt.xyz.shape, (3,))
        self.assertEqual(first_pt.rgb.shape, (3,))
        self.assertTrue(np.all(first_pt.rgb >= 0) and np.all(first_pt.rgb <= 255))
        self.assertGreater(first_pt.track_length, 0)
        self.assertEqual(len(first_pt.image_ids), first_pt.track_length)
        self.assertEqual(len(first_pt.point2D_idxs), first_pt.track_length)

    def test_reconstruction_container(self):
        recon = read_colmap_reconstruction(self.sparse_dir)

        self.assertEqual(recon.num_cameras, 1)
        self.assertEqual(recon.num_images, 23)
        self.assertEqual(recon.num_points3D, 10044)

        centers = recon.get_camera_centers()
        self.assertEqual(len(centers), 23)
        for name, center in centers.items():
            self.assertTrue(name.startswith("IMG_"))
            self.assertEqual(center.shape, (3,))

        xyz = recon.get_xyz()
        rgb = recon.get_rgb()
        errors = recon.get_errors()
        tracks = recon.get_track_lengths()

        self.assertEqual(xyz.shape, (10044, 3))
        self.assertEqual(rgb.shape, (10044, 3))
        self.assertEqual(errors.shape, (10044,))
        self.assertEqual(tracks.shape, (10044,))

        summary = recon.summary()
        self.assertEqual(summary["num_registered_images"], 23)
        self.assertEqual(summary["num_points3D"], 10044)
        self.assertAlmostEqual(summary["mean_reprojection_error"], 1.057712, places=4)

    def test_quaternion_rotation_roundtrip(self):
        # Test arbitrary random rotation matrix roundtrip
        angles = np.array([0.3, -0.5, 1.2])
        # Construct rotation via Euler angles
        Rx = np.array([[1, 0, 0], [0, np.cos(angles[0]), -np.sin(angles[0])], [0, np.sin(angles[0]), np.cos(angles[0])]])
        Ry = np.array([[np.cos(angles[1]), 0, np.sin(angles[1])], [0, 1, 0], [-np.sin(angles[1]), 0, np.cos(angles[1])]])
        Rz = np.array([[np.cos(angles[2]), -np.sin(angles[2]), 0], [np.sin(angles[2]), np.cos(angles[2]), 0], [0, 0, 1]])
        R_orig = Rz @ Ry @ Rx

        q = rotmat2qvec(R_orig)
        R_rec = qvec2rotmat(q)

        np.testing.assert_allclose(R_rec, R_orig, atol=1e-7, err_msg="Rotation roundtrip failed")


if __name__ == "__main__":
    unittest.main()
