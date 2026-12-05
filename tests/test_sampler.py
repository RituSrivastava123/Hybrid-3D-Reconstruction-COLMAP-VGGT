"""Unit tests for ImageDataset, SubsetSampler, and ImageManifest.

Verifies:
1. 100% subset selects all 30 images from data/gerrard-hall_small/images/.
2. 50% subset selects exactly 15 images.
3. 25% subset selects exactly 8 images via the ceiling rounding rule.
4. Identical percentage + identical seed produces identical manifest.
5. Different seeds (42, 123, 2024) produce different subsets.
6. All selected images physically exist and contain no duplicates.
7. Edge cases: empty directory, non-existent directory, invalid percentages/seeds.
8. Manifest JSON serialization and deserialization roundtrip.
"""

import json
from pathlib import Path
import tempfile
import unittest

import pytest

from src.data.dataset import ImageDataset
from src.data.sampler import (
    ImageManifest,
    SubsetSampler,
    compute_subset_size,
)


class TestDatasetAndSamplerSynthetic(unittest.TestCase):
    """Synthetic-fixture tests for ImageDataset, SubsetSampler, and ImageManifest."""

    def test_synthetic_discovery_sampling_and_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            img_dir = Path(tmpdir) / "scene_01" / "images"
            img_dir.mkdir(parents=True)
            for i in range(10):
                (img_dir / f"frame_{i:03d}.jpg").write_bytes(b"mock")

            dataset = ImageDataset(img_dir)
            self.assertEqual(dataset.scene_id, "scene_01")
            self.assertEqual(len(dataset), 10)
            self.assertEqual(dataset.image_filenames, [f"frame_{i:03d}.jpg" for i in range(10)])

            m50_a = SubsetSampler.sample_subset(dataset, percentage=50.0, seed=42)
            m50_b = SubsetSampler.sample_subset(dataset, percentage=50.0, seed=42)
            m25 = SubsetSampler.sample_subset(dataset, percentage=25.0, seed=123)
            self.assertEqual(m50_a.selected_image_count, 5)
            self.assertEqual(m50_a.selected_image_filenames, m50_b.selected_image_filenames)
            self.assertEqual(m25.selected_image_count, 3)

            manifest_path = Path(tmpdir) / "manifest.json"
            m50_a.to_json(manifest_path)
            loaded = ImageManifest.from_json(manifest_path)
            self.assertEqual(loaded.to_dict(), m50_a.to_dict())

            manifests = SubsetSampler.generate_pilot_manifests(dataset, output_dir=Path(tmpdir) / "manifests")
            self.assertIn("100pct", manifests)
            self.assertIn("50pct_seed42", manifests)
            self.assertTrue((Path(tmpdir) / "manifests" / "25pct_seed2024_manifest.json").is_file())


@pytest.mark.real_data
class TestDatasetAndSampler(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.repo_root = Path(__file__).resolve().parent.parent
        cls.prototype_image_dir = cls.repo_root / "data" / "gerrard-hall_small" / "images"
        if not cls.prototype_image_dir.is_dir():
            raise unittest.SkipTest(f"Prototype image directory not found: {cls.prototype_image_dir}")
        cls.dataset = ImageDataset(cls.prototype_image_dir)

    def test_dataset_discovery_and_ordering(self):
        self.assertEqual(len(self.dataset), 30, "Expected exactly 30 images in prototype.")
        filenames = self.dataset.image_filenames

        # Check lexicographical ordering
        self.assertEqual(filenames, sorted(filenames), "Filenames must be lexicographically sorted.")
        self.assertEqual(len(filenames), len(set(filenames)), "No duplicate filenames allowed.")

        # Check path resolution
        first_path = self.dataset.get_path(filenames[0])
        self.assertTrue(first_path.is_file(), f"Resolved path does not exist: {first_path}")

    def test_compute_subset_size_rounding(self):
        # 30 total images:
        # 100% -> 30
        # 50%  -> 15
        # 25%  -> ceil(7.5) = 8
        self.assertEqual(compute_subset_size(30, 100.0), 30)
        self.assertEqual(compute_subset_size(30, 50.0), 15)
        self.assertEqual(compute_subset_size(30, 25.0), 8)

        # Additional edge cases for rounding
        self.assertEqual(compute_subset_size(100, 25.0), 25)
        self.assertEqual(compute_subset_size(1, 25.0), 1)  # ceil(0.25) = 1

        # Invalid percentages
        with self.assertRaises(ValueError):
            compute_subset_size(30, 0.0)
        with self.assertRaises(ValueError):
            compute_subset_size(30, -10.0)
        with self.assertRaises(ValueError):
            compute_subset_size(30, 105.0)

    def test_100_percent_subset(self):
        manifest = SubsetSampler.sample_subset(self.dataset, percentage=100.0)

        self.assertEqual(manifest.percentage, 100.0)
        self.assertEqual(manifest.total_available_images, 30)
        self.assertEqual(manifest.selected_image_count, 30)
        self.assertEqual(len(manifest.selected_image_filenames), 30)
        self.assertEqual(manifest.selected_image_filenames, self.dataset.image_filenames)

        # Verify all selected files exist on disk
        for p in manifest.get_image_paths():
            self.assertTrue(p.is_file(), f"File {p} does not exist on disk.")

    def test_50_percent_subset(self):
        manifest_42 = SubsetSampler.sample_subset(self.dataset, percentage=50.0, seed=42)

        self.assertEqual(manifest_42.percentage, 50.0)
        self.assertEqual(manifest_42.selected_image_count, 15)
        self.assertEqual(len(manifest_42.selected_image_filenames), 15)
        self.assertEqual(len(set(manifest_42.selected_image_filenames)), 15, "Duplicates detected.")

        # Verify all selected files exist on disk
        for p in manifest_42.get_image_paths():
            self.assertTrue(p.is_file())

    def test_25_percent_subset(self):
        manifest_42 = SubsetSampler.sample_subset(self.dataset, percentage=25.0, seed=42)

        self.assertEqual(manifest_42.percentage, 25.0)
        # Expected exactly 8 images via ceiling rule
        self.assertEqual(manifest_42.selected_image_count, 8)
        self.assertEqual(len(manifest_42.selected_image_filenames), 8)
        self.assertEqual(len(set(manifest_42.selected_image_filenames)), 8, "Duplicates detected.")

        # Verify all selected files exist on disk
        for p in manifest_42.get_image_paths():
            self.assertTrue(p.is_file())

    def test_determinism_same_seed(self):
        # Running the exact same percentage and seed twice must yield identical manifests
        m1 = SubsetSampler.sample_subset(self.dataset, percentage=25.0, seed=123)
        m2 = SubsetSampler.sample_subset(self.dataset, percentage=25.0, seed=123)

        self.assertEqual(m1.selected_image_filenames, m2.selected_image_filenames)
        self.assertEqual(m1.to_dict(), m2.to_dict())

    def test_different_seeds_produce_different_subsets(self):
        m42 = SubsetSampler.sample_subset(self.dataset, percentage=25.0, seed=42)
        m123 = SubsetSampler.sample_subset(self.dataset, percentage=25.0, seed=123)
        m2024 = SubsetSampler.sample_subset(self.dataset, percentage=25.0, seed=2024)

        # Selections between seeds must not all be identical
        self.assertNotEqual(m42.selected_image_filenames, m123.selected_image_filenames)
        self.assertNotEqual(m42.selected_image_filenames, m2024.selected_image_filenames)
        self.assertNotEqual(m123.selected_image_filenames, m2024.selected_image_filenames)

    def test_ordering_preservation(self):
        # Subset sampling should preserve the canonical chronological sequence
        manifest = SubsetSampler.sample_subset(self.dataset, percentage=50.0, seed=42)
        selected = manifest.selected_image_filenames
        canonical = self.dataset.image_filenames

        # Indices in canonical list must be monotonically increasing
        indices = [canonical.index(f) for f in selected]
        self.assertEqual(indices, sorted(indices), "Sampled subset must preserve canonical ordering.")

    def test_manifest_json_roundtrip(self):
        manifest = SubsetSampler.sample_subset(self.dataset, percentage=25.0, seed=2024)

        with tempfile.TemporaryDirectory() as tmpdir:
            json_file = Path(tmpdir) / "test_manifest.json"
            manifest.to_json(json_file)

            self.assertTrue(json_file.is_file())
            loaded = ImageManifest.from_json(json_file)

            self.assertEqual(manifest.dataset_id, loaded.dataset_id)
            self.assertEqual(manifest.percentage, loaded.percentage)
            self.assertEqual(manifest.seed, loaded.seed)
            self.assertEqual(manifest.total_available_images, loaded.total_available_images)
            self.assertEqual(manifest.selected_image_count, loaded.selected_image_count)
            self.assertEqual(manifest.selected_image_filenames, loaded.selected_image_filenames)
            self.assertEqual(manifest.ordering, loaded.ordering)

    def test_edge_cases(self):
        # Non-existent directory
        with self.assertRaises(FileNotFoundError):
            ImageDataset(self.repo_root / "data" / "non_existent_dir_12345")

        # Empty directory
        with tempfile.TemporaryDirectory() as tmpdir:
            with self.assertRaises(ValueError):
                ImageDataset(tmpdir)

        # Invalid percentage in sampler
        with self.assertRaises(ValueError):
            SubsetSampler.sample_subset(self.dataset, percentage=0.0)
        with self.assertRaises(ValueError):
            SubsetSampler.sample_subset(self.dataset, percentage=150.0)

        # Missing seed for subset
        with self.assertRaises(ValueError):
            SubsetSampler.sample_subset(self.dataset, percentage=50.0, seed=None)

        # Invalid seed
        with self.assertRaises(ValueError):
            SubsetSampler.sample_subset(self.dataset, percentage=50.0, seed=-5)

    def test_generate_pilot_manifests(self):
        manifests = SubsetSampler.generate_pilot_manifests(
            self.dataset,
            percentages=(100.0, 50.0, 25.0),
            seeds=(42, 123, 2024),
        )

        expected_keys = {
            "100pct",
            "50pct_seed42",
            "50pct_seed123",
            "50pct_seed2024",
            "25pct_seed42",
            "25pct_seed123",
            "25pct_seed2024",
        }
        self.assertEqual(set(manifests.keys()), expected_keys)
        self.assertEqual(manifests["100pct"].selected_image_count, 30)
        self.assertEqual(manifests["50pct_seed42"].selected_image_count, 15)
        self.assertEqual(manifests["25pct_seed42"].selected_image_count, 8)


if __name__ == "__main__":
    unittest.main()
