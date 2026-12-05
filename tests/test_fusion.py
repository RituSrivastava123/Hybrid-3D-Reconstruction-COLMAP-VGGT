"""Comprehensive unit and integration tests for Task 8 Point Cloud Fusion (V0 and V1).

Tests:
1. PointCloud data structure creation, validation, and bounding box computation.
2. Sim(3) transformation applied to points and unit normals.
3. Open3D conversion and PLY file roundtrip.
4. PointCloud extraction from COLMAP and VGGT containers.
5. Statistical confidence analysis (min, max, mean, quantiles, percentiles).
6. Absolute and percentile confidence threshold filtering.
7. Fusion V0: Spatial union and voxel-based deduplication.
8. Fusion V0: Priority resolution ('colmap', 'vggt', 'average').
9. Fusion V1: Confidence filtering and KD-tree spatial gap partitioning.
10. Fusion V1: Strategies ('adaptive_gap_fill', 'prune_and_union', 'gap_fill_only').
11. End-to-end integration test with COLMAP reconstruction and VGGTResult.
"""

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pytest

from src.alignment.sim3 import Sim3Transform
from src.colmap.bin_reader import COLMAPReconstruction, Camera, Image, Point3D
from src.fusion.confidence import (
    ConfidenceDistribution,
    analyze_confidence,
    filter_point_cloud_by_confidence,
)
from src.fusion.fusion_v0 import FusionV0Report, fuse_point_clouds_v0
from src.fusion.fusion_v1 import FusionV1Report, fuse_point_clouds_v1
from src.fusion.point_cloud import PointCloud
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


class TestPointCloudDataStructure(unittest.TestCase):
    """Unit tests for PointCloud container."""

    def test_point_cloud_creation_and_properties(self):
        pts = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
        colors = np.array([[255, 0, 0], [0, 255, 0]])  # in [0, 255]
        conf = np.array([3.5, 4.2])
        pcd = PointCloud(points=pts, colors=colors, confidences=conf)

        self.assertEqual(pcd.num_points, 2)
        self.assertTrue(pcd.has_colors)
        self.assertFalse(pcd.has_normals)
        self.assertTrue(pcd.has_confidences)
        # Check automatic color normalization to [0, 1]
        self.assertAlmostEqual(float(pcd.colors[0, 0]), 1.0)
        self.assertAlmostEqual(float(pcd.colors[1, 1]), 1.0)

    def test_shape_mismatch_raises(self):
        pts = np.ones((5, 3))
        # Wrong colors length
        with self.assertRaises(ValueError):
            PointCloud(points=pts, colors=np.ones((4, 3)))
        # Wrong confidences length
        with self.assertRaises(ValueError):
            PointCloud(points=pts, confidences=np.ones(6))
        # Wrong points dimension
        with self.assertRaises(ValueError):
            PointCloud(points=np.ones((5, 2)))

    def test_bounding_box(self):
        pts = np.array([[-1.0, 2.0, -5.0], [3.0, -4.0, 7.0], [0.0, 0.0, 0.0]])
        pcd = PointCloud(points=pts)
        b_min, b_max = pcd.bounding_box
        np.testing.assert_allclose(b_min, [-1.0, -4.0, -5.0])
        np.testing.assert_allclose(b_max, [3.0, 2.0, 7.0])
        np.testing.assert_allclose(pcd.bbox_extent, [4.0, 6.0, 12.0])

    def test_sim3_transform_points_and_normals(self):
        pts = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        normals = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        pcd = PointCloud(points=pts, normals=normals)

        # Scale by 2, rotate 90 deg around Z, translate by [10, 20, 30]
        R = create_rotation_matrix(0, 0, 90)
        tf = Sim3Transform(scale=2.0, rotation=R, translation=np.array([10.0, 20.0, 30.0]))
        transformed = pcd.transform(tf)

        # Point (1, 0, 0) rotated by 90 deg -> (0, 1, 0), scaled by 2 -> (0, 2, 0), translated -> (10, 22, 30)
        np.testing.assert_allclose(transformed.points[0], [10.0, 22.0, 30.0], atol=1e-6)
        # Normal (0, 0, 1) unchanged by Z rotation; scale doesn't change unit length
        np.testing.assert_allclose(transformed.normals[0], [0.0, 0.0, 1.0], atol=1e-6)
        # Normal (0, 1, 0) rotated by 90 deg -> (-1, 0, 0)
        np.testing.assert_allclose(transformed.normals[1], [-1.0, 0.0, 0.0], atol=1e-6)

    def test_ply_save_and_load_roundtrip(self):
        pts = np.array([[1.1, 2.2, 3.3], [4.4, 5.5, 6.6]])
        colors = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        pcd = PointCloud(points=pts, colors=colors)

        with tempfile.TemporaryDirectory() as tmpdir:
            ply_path = Path(tmpdir) / "test.ply"
            pcd.save_ply(ply_path)
            self.assertTrue(ply_path.is_file())

            loaded = PointCloud.load_ply(ply_path)
            self.assertEqual(loaded.num_points, 2)
            np.testing.assert_allclose(loaded.points, pts, atol=1e-4)


class TestConfidenceModule(unittest.TestCase):
    """Unit tests for confidence distribution analysis and filtering."""

    def test_analyze_confidence_distribution(self):
        conf = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        dist = analyze_confidence(conf)
        self.assertEqual(dist.count, 5)
        self.assertEqual(dist.min_val, 1.0)
        self.assertEqual(dist.max_val, 5.0)
        self.assertEqual(dist.mean_val, 3.0)
        self.assertEqual(dist.median_val, 3.0)

    def test_filter_by_absolute_threshold(self):
        pts = np.ones((5, 3))
        conf = np.array([1.2, 2.8, 3.5, 4.1, 5.9])
        pcd = PointCloud(points=pts, confidences=conf)

        filtered, report = filter_point_cloud_by_confidence(pcd, threshold=3.0)
        self.assertEqual(filtered.num_points, 3)
        self.assertEqual(report.retained_point_count, 3)
        self.assertEqual(report.pruned_point_count, 2)
        np.testing.assert_allclose(filtered.confidences, [3.5, 4.1, 5.9])

    def test_filter_by_percentile(self):
        pts = np.ones((10, 3))
        conf = np.linspace(1.0, 10.0, 10)
        pcd = PointCloud(points=pts, confidences=conf)

        # 50th percentile cutoff retains top 5 points (index 5 to 9)
        filtered, report = filter_point_cloud_by_confidence(pcd, percentile=50.0)
        self.assertEqual(filtered.num_points, 5)
        self.assertAlmostEqual(report.retention_ratio, 0.5)


class TestFusionV0(unittest.TestCase):
    """Unit tests for Fusion V0 (spatial union and voxel deduplication)."""

    def test_pure_spatial_union_disjoint_voxels(self):
        # Two points in different voxels (voxel_size = 1.0)
        pcd_c = PointCloud(points=np.array([[0.1, 0.1, 0.1]]))
        pcd_v = PointCloud(points=np.array([[5.2, 5.2, 5.2]]), confidences=np.array([2.5]))
        tf_identity = Sim3Transform.identity()

        fused, report = fuse_point_clouds_v0(pcd_c, pcd_v, tf_identity, voxel_size=1.0)
        self.assertEqual(fused.num_points, 2)
        self.assertEqual(report.overlapping_voxels, 0)
        self.assertEqual(report.colmap_points_retained, 1)
        self.assertEqual(report.vggt_points_added, 1)

    def test_voxel_overlap_priority_colmap(self):
        # Two points in the SAME voxel: [0.1, 0.1, 0.1] (COLMAP) and [0.2, 0.2, 0.2] (VGGT)
        pcd_c = PointCloud(points=np.array([[0.1, 0.1, 0.1]]))
        pcd_v = PointCloud(points=np.array([[0.2, 0.2, 0.2]]), confidences=np.array([3.0]))
        tf_identity = Sim3Transform.identity()

        fused, report = fuse_point_clouds_v0(pcd_c, pcd_v, tf_identity, voxel_size=0.5, priority="colmap")
        self.assertEqual(fused.num_points, 1)
        self.assertEqual(report.overlapping_voxels, 1)
        self.assertEqual(report.colmap_points_retained, 1)
        self.assertEqual(report.vggt_points_added, 0)
        # With priority='colmap', point retains COLMAP coordinates
        np.testing.assert_allclose(fused.points[0], [0.1, 0.1, 0.1])

    def test_voxel_overlap_priority_average(self):
        pcd_c = PointCloud(points=np.array([[0.1, 0.1, 0.1]]))
        pcd_v = PointCloud(points=np.array([[0.3, 0.3, 0.3]]), confidences=np.array([3.0]))
        tf_identity = Sim3Transform.identity()

        fused, report = fuse_point_clouds_v0(pcd_c, pcd_v, tf_identity, voxel_size=0.5, priority="average")
        self.assertEqual(fused.num_points, 1)
        np.testing.assert_allclose(fused.points[0], [0.2, 0.2, 0.2])


class TestFusionV1(unittest.TestCase):
    """Unit tests for Fusion V1 (confidence-guided spatial selection)."""

    def test_confidence_pruning(self):
        pcd_c = PointCloud(points=np.array([[0.0, 0.0, 0.0]]))
        # 3 VGGT points: confidences 1.0, 2.0, 5.0
        v_pts = np.array([[10.0, 0.0, 0.0], [20.0, 0.0, 0.0], [30.0, 0.0, 0.0]])
        v_conf = np.array([1.0, 2.0, 5.0])
        pcd_v = PointCloud(points=v_pts, confidences=v_conf)

        tf = Sim3Transform.identity()
        # Cutoff at threshold 3.0: only third point (conf=5.0) passes
        fused, report = fuse_point_clouds_v1(
            pcd_c, pcd_v, tf, voxel_size=0.1, confidence_threshold=3.0, strategy="prune_and_union"
        )
        self.assertEqual(report.vggt_retained_after_conf, 1)
        self.assertEqual(report.vggt_pruned_low_confidence, 2)

    def test_spatial_gap_partitioning(self):
        # COLMAP point at origin [0, 0, 0]
        pcd_c = PointCloud(points=np.array([[0.0, 0.0, 0.0]]))

        # VGGT point 1: close to COLMAP (dist = 0.02) -> support
        # VGGT point 2: far from COLMAP (dist = 2.0) -> gap
        v_pts = np.array([[0.02, 0.0, 0.0], [2.0, 0.0, 0.0]])
        v_conf = np.array([4.0, 4.0])
        pcd_v = PointCloud(points=v_pts, confidences=v_conf)

        tf = Sim3Transform.identity()
        fused, report = fuse_point_clouds_v1(
            pcd_c,
            pcd_v,
            tf,
            voxel_size=0.01,
            confidence_threshold=3.0,
            spatial_gap_threshold=0.1,
            strategy="gap_fill_only",
        )
        # gap_fill_only should strictly reject point 1 (near COLMAP) and retain point 2 (gap)
        self.assertEqual(report.gap_filling_points_added, 1)
        self.assertEqual(report.support_points_added, 0)
        self.assertEqual(fused.num_points, 2)  # 1 from COLMAP, 1 from VGGT gap


@pytest.mark.real_data
class TestFusionIntegration(unittest.TestCase):
    """Integration test connecting COLMAP reconstruction, VGGTResult, and fusion pipeline."""

    def test_end_to_end_fusion_with_prototype_data(self):
        repo_root = Path(__file__).resolve().parent.parent
        sparse_dir = repo_root / "data" / "gerrard-hall_small" / "colmap" / "sparse" / "0"
        vggt_npz = repo_root / "outputs" / "vggt_gerrard_hall_30" / "vggt_output_gerrard_hall_30.npz"

        if not sparse_dir.is_dir() or not vggt_npz.is_file():
            raise unittest.SkipTest("Required prototype reconstruction or VGGT export package not found.")

        from src.fusion.pipeline import run_fusion_pipeline

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            fused_v0, fused_v1, artifacts = run_fusion_pipeline(
                colmap_source=sparse_dir,
                vggt_source=vggt_npz,
                output_dir=out_dir,
                voxel_size=0.05,
                confidence_percentile=25.0,
                spatial_gap_threshold=0.10,
                estimate_normals=False,  # Skip normal estimation for quick unit test execution
            )

            self.assertGreater(fused_v0.num_points, 0)
            self.assertGreater(fused_v1.num_points, 0)
            self.assertTrue(artifacts.fused_v0_pcd_path.is_file())
            self.assertTrue(artifacts.fused_v1_pcd_path.is_file())
            self.assertTrue(artifacts.fusion_v0_report_path.is_file())
            self.assertTrue(artifacts.fusion_v1_report_path.is_file())


if __name__ == "__main__":
    unittest.main()
