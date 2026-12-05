"""Unit and integration tests for COLMAP sparse reconstruction runner.

Separates fast command construction / validation tests from an integration test
that executes COLMAP against the 30-image Gerrard Hall prototype.
"""

import os
from pathlib import Path
import tempfile
import unittest

import pytest

from src.colmap.colmap_runner import (
    DEFAULT_COLMAP_EXECUTABLE,
    build_feature_extractor_command,
    build_matcher_command,
    build_mapper_command,
    run_colmap_sparse,
)
from src.data.dataset import ImageDataset
from src.data.sampler import ImageManifest, SubsetSampler


class TestCOLMAPRunnerUnit(unittest.TestCase):
    """Fast unit tests: command construction and parameter validation."""

    def test_build_feature_extractor_command(self):
        cmd = build_feature_extractor_command(
            colmap_executable="colmap.exe",
            database_path="db.db",
            image_dir="images",
            image_list_path="list.txt",
            camera_model="PINHOLE",
            single_camera=False,
            use_gpu=False,
            extra_options={"--SiftExtraction.max_num_features": 4096},
        )
        self.assertIn("feature_extractor", cmd)
        self.assertIn("--database_path", cmd)
        self.assertIn("db.db", cmd)
        self.assertIn("--image_path", cmd)
        self.assertIn("images", cmd)
        self.assertIn("--image_list_path", cmd)
        self.assertIn("list.txt", cmd)
        self.assertIn("--ImageReader.camera_model", cmd)
        self.assertIn("PINHOLE", cmd)
        self.assertIn("--ImageReader.single_camera", cmd)
        self.assertIn("0", cmd)
        self.assertIn("--FeatureExtraction.use_gpu", cmd)
        self.assertIn("0", cmd)
        self.assertIn("--SiftExtraction.max_num_features", cmd)
        self.assertIn("4096", cmd)

    def test_build_matcher_command(self):
        cmd = build_matcher_command(
            colmap_executable="colmap.exe",
            database_path="db.db",
            use_gpu=False,
            extra_options={"--SiftMatching.max_ratio": 0.7},
        )
        self.assertIn("exhaustive_matcher", cmd)
        self.assertIn("--database_path", cmd)
        self.assertIn("db.db", cmd)
        self.assertIn("--FeatureMatching.use_gpu", cmd)
        self.assertIn("0", cmd)
        self.assertIn("--SiftMatching.max_ratio", cmd)
        self.assertIn("0.7", cmd)

    def test_build_mapper_command(self):
        cmd = build_mapper_command(
            colmap_executable="colmap.exe",
            database_path="db.db",
            image_dir="images",
            image_list_path="list.txt",
            output_path="sparse",
            ba_use_gpu=False,
            extra_options={"--Mapper.min_num_matches": 20},
        )
        self.assertIn("mapper", cmd)
        self.assertIn("--database_path", cmd)
        self.assertIn("--output_path", cmd)
        self.assertIn("sparse", cmd)
        self.assertIn("--Mapper.image_list_path", cmd)
        self.assertIn("list.txt", cmd)
        self.assertIn("--Mapper.ba_use_gpu", cmd)
        self.assertIn("0", cmd)
        self.assertIn("--Mapper.min_num_matches", cmd)
        self.assertIn("20", cmd)

    def test_missing_colmap_executable_raises(self):
        manifest = ImageManifest(
            dataset_id="test",
            image_dir=".",
            percentage=100.0,
            seed=None,
            total_available_images=1,
            selected_image_count=1,
            selected_image_filenames=["dummy.jpg"],
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(FileNotFoundError):
                run_colmap_sparse(
                    manifest=manifest,
                    output_dir=tmpdir,
                    colmap_executable="C:/non_existent_colmap_path/colmap.exe",
                )

    def test_missing_manifest_image_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_bin = Path(tmpdir) / "colmap.exe"
            fake_bin.write_text("stub", encoding="utf-8")

            manifest = ImageManifest(
                dataset_id="synthetic",
                image_dir=tmpdir,
                percentage=100.0,
                seed=None,
                total_available_images=1,
                selected_image_count=1,
                selected_image_filenames=["non_existent_image_12345.jpg"],
            )
            with self.assertRaises(FileNotFoundError):
                run_colmap_sparse(
                    manifest=manifest,
                    output_dir=Path(tmpdir) / "out",
                    colmap_executable=fake_bin,
                )

    def test_empty_manifest_raises(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_bin = Path(tmpdir) / "colmap.exe"
            fake_bin.write_text("stub", encoding="utf-8")

            manifest = ImageManifest(
                dataset_id="synthetic",
                image_dir=tmpdir,
                percentage=100.0,
                seed=None,
                total_available_images=30,
                selected_image_count=0,
                selected_image_filenames=[],
            )
            with self.assertRaises(ValueError):
                run_colmap_sparse(
                    manifest=manifest,
                    output_dir=Path(tmpdir) / "out",
                    colmap_executable=fake_bin,
                )


@pytest.mark.real_data
class TestCOLMAPRunnerIntegration(unittest.TestCase):
    """Integration test: runs actual COLMAP reconstruction on Gerrard Hall prototype.

    By default this test is enabled if RUN_COLMAP_INTEGRATION=1 or if colmap.exe is found.
    Can be run explicitly via:
        python tests/test_colmap_runner.py TestCOLMAPRunnerIntegration
    """

    @classmethod
    def setUpClass(cls):
        cls.repo_root = Path(__file__).resolve().parent.parent
        cls.colmap_bin = Path(DEFAULT_COLMAP_EXECUTABLE)
        cls.image_dir = cls.repo_root / "data" / "gerrard-hall_small" / "images"
        cls.existing_db = cls.repo_root / "data" / "gerrard-hall_small" / "colmap" / "database.db"

        if not cls.colmap_bin.is_file():
            raise unittest.SkipTest(f"COLMAP binary not found at {cls.colmap_bin}")
        if not cls.image_dir.is_dir():
            raise unittest.SkipTest(f"Prototype images not found at {cls.image_dir}")

    def test_colmap_sparse_reconstruction_from_manifest(self):
        # Sample 100% manifest (30 images)
        dataset = ImageDataset(self.image_dir)
        manifest = SubsetSampler.sample_subset(dataset, percentage=100.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir) / "colmap_out"

            # Run sparse reconstruction using existing prototype database for features/matches
            result = run_colmap_sparse(
                manifest=manifest,
                output_dir=out_dir,
                colmap_executable=self.colmap_bin,
                existing_database_path=self.existing_db,
                use_gpu=False,
            )

            # Verification of structured output
            self.assertEqual(result.requested_image_count, 30)
            self.assertEqual(result.manifest_percentage, 100.0)

            # Expected baseline: ~23 registered images and ~10,000 points
            self.assertGreaterEqual(result.registered_image_count, 20, "Expected at least 20 registered images.")
            self.assertLessEqual(result.registered_image_count, 30)
            self.assertGreaterEqual(result.num_points3D, 9000, "Expected approx 10,000 points.")
            self.assertLessEqual(result.num_points3D, 12000)

            # Mean reprojection error should be approximately 1.05 px
            self.assertGreater(result.mean_reprojection_error, 0.0)
            self.assertLess(result.mean_reprojection_error, 1.5)

            # Check that files were created
            self.assertTrue(result.reconstruction_path.is_dir())
            self.assertTrue((result.reconstruction_path / "cameras.bin").is_file())
            self.assertTrue((result.reconstruction_path / "images.bin").is_file())
            self.assertTrue((result.reconstruction_path / "points3D.bin").is_file())
            self.assertTrue(result.image_list_path.is_file())

            # Verify image_list.txt contents match manifest exactly
            with open(result.image_list_path, "r", encoding="utf-8") as f:
                written_lines = [line.strip() for line in f if line.strip()]
            self.assertEqual(written_lines, manifest.selected_image_filenames)

            # Test JSON summary export
            summary_json = out_dir / "summary.json"
            result.save_summary_json(summary_json)
            self.assertTrue(summary_json.is_file())


if __name__ == "__main__":
    unittest.main()
