"""Unit and integration tests for Task 6B VGGT Inference/Export Adapter.

Tests cover:
1. Valid VGGT result loading (from dict, .npz, and .pt)
2. Image count validation against ImageManifest
3. Exact image-order validation
4. Missing / unexpected image detection
5. Finite-value validation (NaN/Inf rejection)
6. Camera shape and SO(3) rotation validation
7. Camera-center extraction under OpenCV w2c convention (C = -R^T t)
8. Preservation of raw, unnormalized confidence values
9. Compatibility with deterministic experiment manifests (100%, 50%, 25%, seeds 42, 123, 2024)
10. End-to-end pipeline compatibility with camera matcher, Sim(3) estimator, and Task 6A validator.

CRITICAL METHODOLOGICAL RULES:
- Synthetic/mock VGGT outputs demonstrate interface and mathematical correctness only.
- Real empirical COLMAP <-> VGGT alignment remains pending until actual GPU inference is run.
"""

import math
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Tuple, Union
import unittest

import numpy as np
import pytest
import torch

from src.alignment.matcher import align_colmap_vggt
from src.alignment.sim3 import Sim3Transform
from src.alignment.validator import validate_alignment, validate_colmap_vggt
from src.colmap.bin_reader import read_colmap_reconstruction
from src.data.dataset import ImageDataset
from src.data.sampler import ImageManifest, SubsetSampler
from src.vggt.adapter import (
    VGGTExportAdapter,
    adapt_vggt_export,
    create_vggt_export_package,
)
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


class TestVGGTAdapterSynthetic(unittest.TestCase):
    """Synthetic-fixture unit tests for VGGTExportAdapter (run everywhere without local dataset)."""

    def test_synthetic_adapter_aliases_ordering_and_raw_confidence(self):
        filenames = ["IMG_0001.JPG", "IMG_0002.JPG", "IMG_0003.JPG"]
        manifest = ImageManifest(
            dataset_id="synthetic",
            image_dir=".",
            percentage=100.0,
            seed=None,
            total_available_images=3,
            selected_image_count=3,
            selected_image_filenames=filenames,
        )
        raw_conf = np.array([
            [[-5.0, 1.0], [2.0, 120.0]],
            [[0.0, 3.0], [4.0, 5.0]],
            [[-1.5, 6.0], [7.0, 8.0]],
        ], dtype=np.float64)
        raw_export = {
            "extrinsic": np.tile(np.eye(4), (3, 1, 1)),
            "pts3d": np.ones((3, 2, 2, 3), dtype=np.float64),
            "conf": raw_conf,
            "filenames": filenames,
        }
        res = VGGTExportAdapter.adapt_dict(raw_export, manifest=manifest)
        self.assertEqual(res.image_filenames, filenames)
        np.testing.assert_array_equal(res.world_points_conf, raw_conf)

        # Out-of-order sequence must fail
        bad_order = dict(raw_export, filenames=["IMG_0002.JPG", "IMG_0001.JPG", "IMG_0003.JPG"])
        with self.assertRaises(ValueError):
            VGGTExportAdapter.adapt_dict(bad_order, manifest=manifest)


@pytest.mark.real_data
class TestVGGTAdapter(unittest.TestCase):
    """Test suite for VGGTExportAdapter."""

    @classmethod
    def setUpClass(cls):
        repo_root = Path(__file__).resolve().parent.parent
        cls.image_dir = repo_root / "data" / "gerrard-hall_small" / "images"
        cls.sparse_dir = repo_root / "data" / "gerrard-hall_small" / "colmap" / "sparse" / "0"
        if not cls.image_dir.is_dir() or not cls.sparse_dir.is_dir():
            raise unittest.SkipTest("Prototype dataset or sparse reconstruction not found.")
        cls.dataset = ImageDataset(cls.image_dir)
        cls.colmap_recon = read_colmap_reconstruction(cls.sparse_dir)

    def _create_synthetic_export_dict(
        self,
        image_filenames: List[str],
        H: int = 4,
        W: int = 4,
        raw_conf_values: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        """Create a mock prediction dictionary following official VGGT w2c convention."""
        S = len(image_filenames)
        pred_cameras = np.zeros((S, 4, 4), dtype=np.float64)
        for i in range(S):
            R = create_rotation_matrix(float(i * 2), float(-i), float(i * 3))
            t = np.array([float(i), -float(i) * 0.5, 2.0])
            pred_cameras[i, :3, :3] = R
            pred_cameras[i, :3, 3] = t
            pred_cameras[i, 3, 3] = 1.0

        world_points = np.ones((S, H, W, 3), dtype=np.float64) * 2.5
        if raw_conf_values is not None:
            world_points_conf = raw_conf_values
        else:
            world_points_conf = np.ones((S, H, W), dtype=np.float64) * 3.7

        depth_maps = np.ones((S, H, W), dtype=np.float64) * 1.8
        depth_conf = np.ones((S, H, W), dtype=np.float64) * 0.9
        intrinsics = np.tile(np.eye(3), (S, 1, 1)).astype(np.float64)

        return {
            "pred_cameras": pred_cameras,
            "world_points": world_points,
            "world_points_conf": world_points_conf,
            "image_filenames": image_filenames,
            "depth_maps": depth_maps,
            "depth_conf": depth_conf,
            "intrinsics": intrinsics,
        }

    def test_valid_adapter_dict_and_file_loading(self):
        """Test adapting dictionary, .npz, and .pt exports with alias resolution."""
        manifest = SubsetSampler.sample_subset(self.dataset, percentage=50, seed=42)
        filenames = list(manifest.selected_image_filenames)
        export_dict = self._create_synthetic_export_dict(filenames)

        # 1. Adapt in-memory dictionary
        res_dict = VGGTExportAdapter.adapt_dict(export_dict, manifest=manifest)
        self.assertIsInstance(res_dict, VGGTResult)
        self.assertEqual(res_dict.image_filenames, filenames)
        self.assertEqual(res_dict.pred_cameras.shape, (15, 4, 4))
        self.assertEqual(res_dict.world_points.shape, (15, 4, 4, 3))
        self.assertEqual(res_dict.world_points_conf.shape, (15, 4, 4))
        self.assertIsNotNone(res_dict.depth_maps)
        self.assertIsNotNone(res_dict.intrinsics)
        self.assertIsNotNone(res_dict.depth_conf)

        # 2. Test saving and adapting from .npz and .pt files
        with tempfile.TemporaryDirectory() as tmp_dir:
            npz_path = Path(tmp_dir) / "vggt_export.npz"
            pt_path = Path(tmp_dir) / "vggt_export.pt"

            create_vggt_export_package(
                pred_cameras=export_dict["pred_cameras"],
                world_points=export_dict["world_points"],
                world_points_conf=export_dict["world_points_conf"],
                image_filenames=filenames,
                output_path=npz_path,
                depth_maps=export_dict["depth_maps"],
                intrinsics=export_dict["intrinsics"],
                depth_conf=export_dict["depth_conf"],
            )
            res_npz = adapt_vggt_export(npz_path, manifest=manifest)
            self.assertEqual(res_npz.image_filenames, filenames)
            np.testing.assert_allclose(res_npz.pred_cameras, res_dict.pred_cameras)

            create_vggt_export_package(
                pred_cameras=export_dict["pred_cameras"],
                world_points=export_dict["world_points"],
                world_points_conf=export_dict["world_points_conf"],
                image_filenames=filenames,
                output_path=pt_path,
                depth_maps=export_dict["depth_maps"],
                intrinsics=export_dict["intrinsics"],
                depth_conf=export_dict["depth_conf"],
            )
            res_pt = adapt_vggt_export(pt_path, manifest=manifest)
            self.assertEqual(res_pt.image_filenames, filenames)
            np.testing.assert_allclose(res_pt.pred_cameras, res_dict.pred_cameras)

    def test_image_count_validation(self):
        """Verify view count mismatch raises ValueError."""
        manifest = SubsetSampler.sample_subset(self.dataset, percentage=50, seed=42)  # 15 images
        filenames = list(manifest.selected_image_filenames)[:14]  # 14 images (1 short)
        export_dict = self._create_synthetic_export_dict(filenames)

        with self.assertRaises(ValueError) as ctx:
            VGGTExportAdapter.adapt_dict(export_dict, manifest=manifest)
        self.assertIn("view count mismatch", str(ctx.exception))

    def test_exact_image_order_validation(self):
        """Verify out-of-order image sequence raises ValueError identifying the exact index."""
        manifest = SubsetSampler.sample_subset(self.dataset, percentage=50, seed=42)
        filenames = list(manifest.selected_image_filenames)
        # Swap index 0 and 1
        filenames[0], filenames[1] = filenames[1], filenames[0]
        export_dict = self._create_synthetic_export_dict(filenames)

        with self.assertRaises(ValueError) as ctx:
            VGGTExportAdapter.adapt_dict(export_dict, manifest=manifest)
        self.assertIn("ordering mismatch at index 0", str(ctx.exception))

    def test_missing_and_unexpected_image_detection(self):
        """Verify missing and rogue unexpected image filenames are detected."""
        manifest = SubsetSampler.sample_subset(self.dataset, percentage=50, seed=42)
        filenames = list(manifest.selected_image_filenames)
        filenames[-1] = "rogue_unknown_image.jpg"
        export_dict = self._create_synthetic_export_dict(filenames)

        with self.assertRaises(ValueError) as ctx:
            VGGTExportAdapter.adapt_dict(export_dict, manifest=manifest)
        err = str(ctx.exception)
        self.assertIn("Missing images", err)
        self.assertIn("Unexpected images", err)

    def test_finite_value_validation(self):
        """Verify NaN or Inf in any field is strictly rejected."""
        filenames = list(SubsetSampler.sample_subset(self.dataset, percentage=25, seed=42).selected_image_filenames)

        # 1. NaN in cameras
        bad_cams = self._create_synthetic_export_dict(filenames)
        bad_cams["pred_cameras"][0, 0, 0] = float("nan")
        with self.assertRaises(ValueError) as ctx:
            VGGTExportAdapter.adapt_dict(bad_cams)
        self.assertIn("Non-finite", str(ctx.exception))

        # 2. Inf in points
        bad_pts = self._create_synthetic_export_dict(filenames)
        bad_pts["world_points"][0, 0, 0, 0] = float("inf")
        with self.assertRaises(ValueError) as ctx:
            VGGTExportAdapter.adapt_dict(bad_pts)
        self.assertIn("Non-finite", str(ctx.exception))

        # 3. NaN in confidence
        bad_conf = self._create_synthetic_export_dict(filenames)
        bad_conf["world_points_conf"][0, 0, 0] = float("nan")
        with self.assertRaises(ValueError) as ctx:
            VGGTExportAdapter.adapt_dict(bad_conf)
        self.assertIn("Non-finite", str(ctx.exception))

    def test_camera_shape_and_so3_validation(self):
        """Verify invalid camera shapes and non-SO(3) rotations are rejected."""
        filenames = ["img1.jpg", "img2.jpg", "img3.jpg"]
        export_dict = self._create_synthetic_export_dict(filenames)

        # 1. Reflection matrix (det = -1) violates SO(3)
        export_dict["pred_cameras"][0, 0, 0] = -1.0  # Flips sign -> det = -1
        with self.assertRaises(ValueError) as ctx:
            VGGTExportAdapter.adapt_dict(export_dict)
        self.assertIn("violates SO(3)", str(ctx.exception))

    def test_camera_center_extraction_under_w2c_convention(self):
        """Verify camera optical center C_world = -R_w2c^T t_w2c."""
        filenames = ["img1.jpg", "img2.jpg", "img3.jpg"]
        export_dict = self._create_synthetic_export_dict(filenames)

        # Manually specify known R and t
        R = create_rotation_matrix(0, 90, 0)  # Rotates X to Z
        t = np.array([2.0, 0.0, 0.0])
        export_dict["pred_cameras"][0, :3, :3] = R
        export_dict["pred_cameras"][0, :3, 3] = t

        result = VGGTExportAdapter.adapt_dict(export_dict)
        centers = result.get_camera_centers(convention="w2c")

        # C = -R^T t
        expected_c = -np.dot(R.T, t)
        np.testing.assert_allclose(centers["img1.jpg"], expected_c, atol=1e-6)

    def test_preservation_of_raw_confidence(self):
        """Verify raw confidence values are preserved without normalization or clipping."""
        filenames = ["img1.jpg", "img2.jpg", "img3.jpg"]
        # Raw model logits can be negative or large positive
        raw_conf = np.array([
            [[-12.5, -0.2], [0.0, 4.8]],
            [[15.2, 55.4], [102.1, 850.0]],
            [[-1.0, 0.5], [2.0, 3.0]],
        ], dtype=np.float64)

        export_dict = self._create_synthetic_export_dict(filenames, H=2, W=2, raw_conf_values=raw_conf)
        result = VGGTExportAdapter.adapt_dict(export_dict)

        # Verify values preserved verbatim
        np.testing.assert_array_equal(result.world_points_conf, raw_conf)
        self.assertEqual(float(np.min(result.world_points_conf)), -12.5)
        self.assertEqual(float(np.max(result.world_points_conf)), 850.0)

    def test_manifest_subsets_compatibility(self):
        """Verify compatibility with deterministic manifests (100%, 50%, 25% across seeds 42, 123, 2024)."""
        percentages = [100, 50, 25]
        seeds = [42, 123, 2024]

        for pct in percentages:
            for seed in seeds:
                manifest = SubsetSampler.sample_subset(self.dataset, percentage=pct, seed=seed)
                filenames = list(manifest.selected_image_filenames)

                export_dict = self._create_synthetic_export_dict(filenames)
                result = adapt_vggt_export(export_dict, manifest=manifest)

                self.assertEqual(result.num_frames, manifest.selected_image_count)
                self.assertEqual(result.image_filenames, filenames)

    def test_pipeline_alignment_compatibility(self):
        """Verify adapted VGGTResult plugs directly into camera matcher, Sim(3), and Task 6A validator."""
        # 1. Synthesize VGGT cameras from COLMAP reconstruction under known Sim(3)
        s_true = 1.75
        R_true = create_rotation_matrix(20, -10, 35)
        t_true = np.array([0.5, -1.0, 1.8])
        gt_tf = Sim3Transform(scale=s_true, rotation=R_true, translation=t_true)
        inv_tf = gt_tf.inverse()

        colmap_centers = self.colmap_recon.get_camera_centers()
        mutual_names = sorted(colmap_centers.keys())
        num_cams = len(mutual_names)
        pred_cameras = np.zeros((num_cams, 4, 4), dtype=np.float64)
        colmap_images_by_name = {img.name: img for img in self.colmap_recon.images.values()}

        for i, name in enumerate(mutual_names):
            c_colmap = colmap_centers[name]
            c_vggt = inv_tf.transform_camera_center(c_colmap)

            R_colmap_c2w = colmap_images_by_name[name].R.T
            R_vggt_c2w = np.dot(R_true.T, R_colmap_c2w)
            R_vggt_w2c = R_vggt_c2w.T
            t_vggt_w2c = -np.dot(R_vggt_w2c, c_vggt)

            pred_cameras[i, :3, :3] = R_vggt_w2c
            pred_cameras[i, :3, 3] = t_vggt_w2c
            pred_cameras[i, 3, 3] = 1.0

        raw_export = {
            "pred_cameras": pred_cameras,
            "world_points": np.ones((num_cams, 2, 2, 3)),
            "world_points_conf": np.ones((num_cams, 2, 2)) * 4.5,
            "image_filenames": mutual_names,
        }

        # 2. Adapt raw export
        adapted_vggt = adapt_vggt_export(raw_export)

        # 3. Pass directly into camera matcher / Sim(3) alignment
        alignment_res = align_colmap_vggt(
            colmap_recon=self.colmap_recon,
            vggt_result=adapted_vggt,
            inlier_threshold=0.05,
            random_seed=42,
        )
        self.assertEqual(alignment_res.num_inliers, 23)
        self.assertAlmostEqual(alignment_res.transform.scale, s_true, places=5)

        # 4. Pass directly into Task 6A Alignment Validator
        validation_report = validate_alignment(alignment_res)
        self.assertTrue(validation_report.passed)
        self.assertEqual(validation_report.num_shared_cameras, 23)
        self.assertAlmostEqual(validation_report.scale, s_true, places=5)
        self.assertLess(validation_report.post_inliers_center.rmse, 1e-4)

        # 5. Pass into combined convenience function
        _, report_direct = validate_colmap_vggt(
            colmap_recon=self.colmap_recon,
            vggt_result=adapted_vggt,
            random_seed=42,
        )
        self.assertTrue(report_direct.passed)


if __name__ == "__main__":
    unittest.main()
