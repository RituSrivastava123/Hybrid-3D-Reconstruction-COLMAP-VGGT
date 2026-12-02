"""Unit tests for VGGT data structures, loader, and GPU inference stub.

Uses synthetic/mock VGGT output fixtures solely to test the loader and validation logic.
These fixtures do NOT represent experimental reconstruction results.
"""

from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", message=".*Failed to initialize NumPy.*")

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from src.data.sampler import ImageManifest
from src.vggt.base import VGGTResult, run_vggt_inference
from src.vggt.loader import load_vggt_output, save_vggt_output


def create_synthetic_vggt_result(
    num_views: int = 8,
    height: int = 32,
    width: int = 32,
    conf_range: tuple = (-2.5, 14.8),
) -> VGGTResult:
    """Helper generating synthetic mock VGGT data for loader testing."""
    filenames = [f"IMG_{2331 + i * 3:04d}.JPG" for i in range(num_views)]

    # Mock 4x4 camera matrices [R | t; 0 1]
    cameras = np.zeros((num_views, 4, 4), dtype=np.float64)
    for i in range(num_views):
        cameras[i] = np.eye(4, dtype=np.float64)
        cameras[i, :3, 3] = np.array([float(i) * 0.2, 0.1, 1.5])

    # Mock dense point maps (S, H, W, 3)
    rng = np.random.RandomState(42)
    world_points = rng.uniform(low=-3.0, high=3.0, size=(num_views, height, width, 3))

    # Mock RAW unnormalized confidence map with values outside [0, 1]
    world_points_conf = rng.uniform(low=conf_range[0], high=conf_range[1], size=(num_views, height, width))

    depth_maps = rng.uniform(low=0.5, high=5.0, size=(num_views, height, width))

    return VGGTResult(
        image_filenames=filenames,
        pred_cameras=cameras,
        world_points=world_points,
        world_points_conf=world_points_conf,
        depth_maps=depth_maps,
    )


class TestVGGTLoader(unittest.TestCase):
    """Test suite verifying VGGT precomputed loader and validation constraints."""

    def test_load_npz_valid(self):
        mock = create_synthetic_vggt_result(num_views=8, height=16, width=16)

        with tempfile.TemporaryDirectory() as tmpdir:
            npz_path = Path(tmpdir) / "vggt_test.npz"
            save_vggt_output(mock, npz_path)

            loaded = load_vggt_output(npz_path)
            self.assertEqual(loaded.num_frames, 8)
            self.assertEqual(loaded.image_filenames, mock.image_filenames)
            self.assertEqual(loaded.pred_cameras.shape, (8, 4, 4))
            self.assertEqual(loaded.world_points.shape, (8, 16, 16, 3))
            self.assertEqual(loaded.world_points_conf.shape, (8, 16, 16))
            self.assertEqual(loaded.total_points, 8 * 16 * 16)
            np.testing.assert_allclose(loaded.pred_cameras, mock.pred_cameras)
            np.testing.assert_allclose(loaded.world_points, mock.world_points)

    def test_load_pt_valid(self):
        mock = create_synthetic_vggt_result(num_views=5, height=8, width=8)

        with tempfile.TemporaryDirectory() as tmpdir:
            pt_path = Path(tmpdir) / "vggt_test.pt"
            save_vggt_output(mock, pt_path)

            loaded = load_vggt_output(pt_path)
            self.assertEqual(loaded.num_frames, 5)
            self.assertEqual(loaded.image_filenames, mock.image_filenames)
            self.assertEqual(loaded.pred_cameras.shape, (5, 4, 4))
            self.assertEqual(loaded.world_points.shape, (5, 8, 8, 3))
            self.assertEqual(loaded.world_points_conf.shape, (5, 8, 8))
            np.testing.assert_allclose(loaded.pred_cameras, mock.pred_cameras)
            np.testing.assert_allclose(loaded.world_points, mock.world_points)

    def test_raw_confidence_preservation(self):
        # Generate synthetic data specifically with negative values and values > 1
        mock = create_synthetic_vggt_result(num_views=3, height=4, width=4, conf_range=(-15.7, 42.9))

        with tempfile.TemporaryDirectory() as tmpdir:
            npz_path = Path(tmpdir) / "conf_test.npz"
            save_vggt_output(mock, npz_path)

            loaded = load_vggt_output(npz_path)

            # Assert raw confidence is NOT clipped to [0, 1]
            self.assertLess(np.min(loaded.world_points_conf), 0.0, "Negative confidence was altered.")
            self.assertGreater(np.max(loaded.world_points_conf), 1.0, "Confidence > 1.0 was normalized or clipped.")

            # Bitwise exact float64 match
            np.testing.assert_array_equal(loaded.world_points_conf, mock.world_points_conf)

    def test_image_ordering_preserved(self):
        mock = create_synthetic_vggt_result(num_views=4)
        with tempfile.TemporaryDirectory() as tmpdir:
            npz_path = Path(tmpdir) / "order_test.npz"
            save_vggt_output(mock, npz_path)

            loaded = load_vggt_output(npz_path)
            self.assertEqual(loaded.image_filenames, mock.image_filenames)

    def test_camera_shape_validation(self):
        mock = create_synthetic_vggt_result(num_views=4)
        # Corrupt camera matrix shape to (4, 5, 5)
        bad_cameras = np.zeros((4, 5, 5))
        with tempfile.TemporaryDirectory() as tmpdir:
            npz_path = Path(tmpdir) / "bad_cam.npz"
            np.savez(
                npz_path,
                image_filenames=mock.image_filenames,
                pred_cameras=bad_cameras,
                world_points=mock.world_points,
                world_points_conf=mock.world_points_conf,
            )
            with self.assertRaises(ValueError) as ctx:
                load_vggt_output(npz_path)
            self.assertIn("Invalid pred_cameras shape", str(ctx.exception))

    def test_point_map_shape_validation(self):
        mock = create_synthetic_vggt_result(num_views=4)
        # Corrupt view count in world_points to 3
        bad_points = mock.world_points[:3]
        with tempfile.TemporaryDirectory() as tmpdir:
            npz_path = Path(tmpdir) / "bad_pts.npz"
            np.savez(
                npz_path,
                image_filenames=mock.image_filenames,
                pred_cameras=mock.pred_cameras,
                world_points=bad_points,
                world_points_conf=mock.world_points_conf,
            )
            with self.assertRaises(ValueError) as ctx:
                load_vggt_output(npz_path)
            self.assertIn("Point map view count mismatch", str(ctx.exception))

    def test_confidence_shape_validation(self):
        mock = create_synthetic_vggt_result(num_views=4, height=16, width=16)
        # Confidence map with spatial dimension mismatch (height 12 instead of 16)
        bad_conf = np.zeros((4, 12, 16))
        with tempfile.TemporaryDirectory() as tmpdir:
            npz_path = Path(tmpdir) / "bad_conf.npz"
            np.savez(
                npz_path,
                image_filenames=mock.image_filenames,
                pred_cameras=mock.pred_cameras,
                world_points=mock.world_points,
                world_points_conf=bad_conf,
            )
            with self.assertRaises(ValueError) as ctx:
                load_vggt_output(npz_path)
            self.assertIn("Confidence shape", str(ctx.exception))

    def test_nan_rejection(self):
        mock = create_synthetic_vggt_result(num_views=2, height=4, width=4)
        mock.world_points[0, 1, 1, 0] = np.nan

        with tempfile.TemporaryDirectory() as tmpdir:
            npz_path = Path(tmpdir) / "nan_test.npz"
            save_vggt_output(mock, npz_path)
            with self.assertRaises(ValueError) as ctx:
                load_vggt_output(npz_path)
            self.assertIn("Non-finite", str(ctx.exception))

    def test_inf_rejection(self):
        mock = create_synthetic_vggt_result(num_views=2, height=4, width=4)
        mock.pred_cameras[0, 0, 0] = np.inf

        with tempfile.TemporaryDirectory() as tmpdir:
            npz_path = Path(tmpdir) / "inf_test.npz"
            save_vggt_output(mock, npz_path)
            with self.assertRaises(ValueError) as ctx:
                load_vggt_output(npz_path)
            self.assertIn("Non-finite", str(ctx.exception))

    def test_manifest_validation_success(self):
        mock = create_synthetic_vggt_result(num_views=3)
        manifest = ImageManifest(
            dataset_id="test_scene",
            image_dir="dummy",
            percentage=10.0,
            seed=42,
            total_available_images=30,
            selected_image_count=3,
            selected_image_filenames=mock.image_filenames,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            npz_path = Path(tmpdir) / "valid_manifest.npz"
            save_vggt_output(mock, npz_path)

            loaded = load_vggt_output(npz_path, manifest=manifest)
            self.assertEqual(loaded.image_filenames, manifest.selected_image_filenames)

    def test_manifest_image_count_mismatch(self):
        mock = create_synthetic_vggt_result(num_views=3)
        manifest = ImageManifest(
            dataset_id="test_scene",
            image_dir="dummy",
            percentage=20.0,
            seed=42,
            total_available_images=30,
            selected_image_count=4,
            selected_image_filenames=mock.image_filenames + ["IMG_9999.JPG"],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            npz_path = Path(tmpdir) / "count_mismatch.npz"
            save_vggt_output(mock, npz_path)

            with self.assertRaises(ValueError) as ctx:
                load_vggt_output(npz_path, manifest=manifest)
            self.assertIn("Manifest image count mismatch", str(ctx.exception))

    def test_manifest_order_mismatch(self):
        mock = create_synthetic_vggt_result(num_views=3)
        # Swap first two image filenames in manifest
        swapped_filenames = [mock.image_filenames[1], mock.image_filenames[0], mock.image_filenames[2]]
        manifest = ImageManifest(
            dataset_id="test_scene",
            image_dir="dummy",
            percentage=10.0,
            seed=42,
            total_available_images=30,
            selected_image_count=3,
            selected_image_filenames=swapped_filenames,
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            npz_path = Path(tmpdir) / "order_mismatch.npz"
            save_vggt_output(mock, npz_path)

            with self.assertRaises(ValueError) as ctx:
                load_vggt_output(npz_path, manifest=manifest)
            self.assertIn("ordering in VGGT output do not match", str(ctx.exception))

    def test_unsupported_file_format(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            txt_path = Path(tmpdir) / "test.txt"
            txt_path.write_text("dummy")
            with self.assertRaises(ValueError) as ctx:
                load_vggt_output(txt_path)
            self.assertIn("Unsupported format", str(ctx.exception))

    def test_gpu_inference_stub_on_cpu(self):
        # Assert clean informative error when cuda inference is attempted on CPU system
        if not torch.cuda.is_available():
            with self.assertRaises(RuntimeError) as ctx:
                run_vggt_inference(["img1.jpg"], device="cuda")
            self.assertIn("CUDA is not available", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
