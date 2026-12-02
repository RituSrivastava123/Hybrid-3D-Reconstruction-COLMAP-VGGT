"""Deterministic subset sampler and experimental manifest generator.

Enforces identical, reproducible image subsets across both COLMAP and VGGT
reconstruction modules for 100%, 50%, and 25% availability splits.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from src.data.dataset import ImageDataset


def compute_subset_size(total_images: int, percentage: float) -> int:
    """Compute number of images to sample using the ceiling rounding rule.

    Rounding Rule:
    --------------
    count = ceil(total_images * (percentage / 100.0))

    Rationale:
    - Guarantees at least 1 image for any valid percentage > 0.
    - Yields exact counts on the 30-image prototype:
      * 100%: ceil(30 * 1.00) = 30 images
      * 50%:  ceil(30 * 0.50) = 15 images
      * 25%:  ceil(30 * 0.25) = ceil(7.5) = 8 images

    Args:
        total_images: Total count of unique images in the dataset (N >= 1).
        percentage: Subset percentage in range (0, 100].

    Returns:
        Integer count of images to sample.

    Raises:
        ValueError: If percentage is not in (0, 100] or total_images < 1.
    """
    if total_images < 1:
        raise ValueError(f"total_images must be >= 1, got {total_images}")
    if percentage <= 0.0 or percentage > 100.0:
        raise ValueError(f"percentage must be in range (0, 100], got {percentage}")

    count = int(math.ceil(total_images * (float(percentage) / 100.0)))
    # Clamp to at most total_images
    return min(count, total_images)


@dataclass
class ImageManifest:
    """Immutable record of an experimental image subset.

    This manifest is consumed identically by both COLMAP and VGGT to ensure
    paired, controlled multi-view reconstruction experiments.
    """
    dataset_id: str
    image_dir: str
    percentage: float
    seed: Optional[int]
    total_available_images: int
    selected_image_count: int
    selected_image_filenames: List[str]
    ordering: str = "lexicographical_original_order"

    def to_dict(self) -> Dict[str, Any]:
        """Convert manifest to a serializable dictionary."""
        return asdict(self)

    def to_json(self, path: Union[str, Path], indent: int = 2) -> None:
        """Write manifest to a JSON file.

        Args:
            path: Target file path.
            indent: JSON indentation.
        """
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=indent)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ImageManifest:
        """Construct ImageManifest from a dictionary."""
        return cls(
            dataset_id=data["dataset_id"],
            image_dir=data["image_dir"],
            percentage=float(data["percentage"]),
            seed=data.get("seed"),
            total_available_images=int(data["total_available_images"]),
            selected_image_count=int(data["selected_image_count"]),
            selected_image_filenames=list(data["selected_image_filenames"]),
            ordering=data.get("ordering", "lexicographical_original_order"),
        )

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> ImageManifest:
        """Load ImageManifest from a JSON file.

        Args:
            path: Path to the JSON manifest.

        Returns:
            ImageManifest instance.
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)

    def get_image_paths(self) -> List[Path]:
        """Resolve full Path objects for all selected images."""
        base_dir = Path(self.image_dir)
        return [base_dir / name for name in self.selected_image_filenames]


class SubsetSampler:
    """Deterministic sampler generating reproducible image subsets."""

    SUPPORTED_PERCENTAGES: Tuple[float, ...] = (100.0, 50.0, 25.0)
    SUPPORTED_SEEDS: Tuple[int, ...] = (42, 123, 2024)

    @staticmethod
    def sample_subset(
        dataset: ImageDataset,
        percentage: float,
        seed: Optional[int] = None,
    ) -> ImageManifest:
        """Deterministically sample a subset of images from an ImageDataset.

        Sampling Procedure:
        -------------------
        1. All available unique images are sorted lexicographically to establish
           a canonical baseline sequence independent of OS filesystem ordering.
        2. Subset size k is computed using the documented ceiling rule:
           k = ceil(N * (percentage / 100.0)).
        3. If percentage == 100%:
           All N images are selected in their canonical sorted order (seed is recorded
           for traceability).
        4. If percentage < 100%:
           A dedicated random generator `np.random.RandomState(seed)` selects k
           distinct indices without replacement.
           The chosen indices are then sorted in ascending order so the sampled
           images preserve the original sequential/capture order of the scene.

        Args:
            dataset: Validated ImageDataset instance.
            percentage: Image availability percentage (0, 100].
            seed: Non-negative integer random seed. Mandatory for percentage < 100%.

        Returns:
            ImageManifest instance containing exact subset metadata and filenames.

        Raises:
            ValueError: If percentage or seed is invalid.
        """
        if percentage <= 0.0 or percentage > 100.0:
            raise ValueError(f"percentage must be in range (0, 100], got {percentage}")

        if percentage < 100.0:
            if seed is None:
                raise ValueError("Seed is required for subset sampling when percentage < 100%")
            if not isinstance(seed, int) or seed < 0:
                raise ValueError(f"Seed must be a non-negative integer, got {seed}")

        total_images = len(dataset)
        k = compute_subset_size(total_images, percentage)

        canonical_filenames = dataset.image_filenames

        if percentage == 100.0 or k >= total_images:
            selected_filenames = list(canonical_filenames)
        else:
            rng = np.random.RandomState(seed)
            selected_indices = rng.choice(total_images, size=k, replace=False)
            # Sort indices to preserve original sequential order
            sorted_indices = sorted(selected_indices.tolist())
            selected_filenames = [canonical_filenames[i] for i in sorted_indices]

        # Verify no duplicate selections
        if len(selected_filenames) != len(set(selected_filenames)):
            raise RuntimeError("Duplicate filenames encountered in sampling.")

        # Verify all selected files exist in dataset
        dataset.validate_manifest_files(selected_filenames)

        return ImageManifest(
            dataset_id=dataset.scene_id,
            image_dir=str(dataset.image_dir),
            percentage=float(percentage),
            seed=seed,
            total_available_images=total_images,
            selected_image_count=len(selected_filenames),
            selected_image_filenames=selected_filenames,
            ordering="lexicographical_original_order",
        )

    @classmethod
    def generate_pilot_manifests(
        cls,
        dataset: ImageDataset,
        percentages: Tuple[float, ...] = SUPPORTED_PERCENTAGES,
        seeds: Tuple[int, ...] = SUPPORTED_SEEDS,
        output_dir: Optional[Union[str, Path]] = None,
    ) -> Dict[str, ImageManifest]:
        """Generate all experimental subset manifests defined in pilot configuration.

        Generates 1 manifest for 100% and (len(percentages)-1) * len(seeds) for <100%.

        Args:
            dataset: Validated ImageDataset.
            percentages: Tuple of percentage values.
            seeds: Tuple of integer random seeds.
            output_dir: Optional directory to serialize JSON manifests.

        Returns:
            Dict mapping key (e.g. '100pct', '50pct_seed42') to ImageManifest.
        """
        manifests: Dict[str, ImageManifest] = {}

        for p in percentages:
            if p == 100.0:
                key = "100pct"
                manifest = cls.sample_subset(dataset, percentage=100.0, seed=None)
                manifests[key] = manifest
                if output_dir:
                    manifest.to_json(Path(output_dir) / f"{key}_manifest.json")
            else:
                for s in seeds:
                    key = f"{int(p)}pct_seed{s}"
                    manifest = cls.sample_subset(dataset, percentage=p, seed=s)
                    manifests[key] = manifest
                    if output_dir:
                        manifest.to_json(Path(output_dir) / f"{key}_manifest.json")

        return manifests
