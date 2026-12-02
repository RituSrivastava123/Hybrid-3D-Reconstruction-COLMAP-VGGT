"""Image dataset loader and directory validator.

Supports both ScanNet++ DSLR image folders and local prototype directories
(e.g., `data/gerrard-hall_small/images/`).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Set, Union


SUPPORTED_EXTENSIONS: Set[str] = {".jpg", ".jpeg", ".png"}


class ImageDataset:
    """Represents a validated collection of RGB images from a directory.

    Guarantees deterministic, platform-independent ordering by sorting
    image filenames lexicographically upon initialization.
    """

    def __init__(
        self,
        image_dir: Union[str, Path],
        scene_id: Optional[str] = None,
    ) -> None:
        """Initialize and validate an ImageDataset.

        Args:
            image_dir: Path to directory containing RGB image files.
            scene_id: Optional dataset/scene identifier. If None, derived from
                      directory hierarchy (e.g., parent folder if dir is named
                      'images' or 'dslr', else the dir name).

        Raises:
            FileNotFoundError: If image_dir does not exist.
            NotADirectoryError: If image_dir is not a directory.
            ValueError: If image_dir contains no supported image files or contains duplicates.
        """
        self.image_dir = Path(image_dir).resolve()

        if not self.image_dir.exists():
            raise FileNotFoundError(f"Image directory does not exist: {self.image_dir}")
        if not self.image_dir.is_dir():
            raise NotADirectoryError(f"Provided path is not a directory: {self.image_dir}")

        if scene_id is not None and scene_id.strip():
            self.scene_id = scene_id.strip()
        else:
            # Automatic scene_id inference
            if self.image_dir.name.lower() in ("images", "dslr"):
                self.scene_id = self.image_dir.parent.name
            else:
                self.scene_id = self.image_dir.name

        self._image_filenames: List[str] = self._discover_images()

    def _discover_images(self) -> List[str]:
        """Scan directory and return lexicographically sorted unique image filenames.

        Raises:
            ValueError: If no valid images are found.
        """
        found_files: List[str] = []
        seen_lower: Set[str] = set()

        for entry in os.scandir(self.image_dir):
            if not entry.is_file():
                continue
            ext = os.path.splitext(entry.name)[1].lower()
            if ext in SUPPORTED_EXTENSIONS:
                lower_name = entry.name.lower()
                if lower_name in seen_lower:
                    raise ValueError(f"Duplicate filename (case-insensitive collision) detected: {entry.name}")
                seen_lower.add(lower_name)
                found_files.append(entry.name)

        if not found_files:
            raise ValueError(f"No supported images ({', '.join(sorted(SUPPORTED_EXTENSIONS))}) found in: {self.image_dir}")

        # Deterministic lexicographical sort
        found_files.sort()
        return found_files

    @property
    def image_filenames(self) -> List[str]:
        """List of lexicographically sorted image filenames."""
        return list(self._image_filenames)

    @property
    def image_paths(self) -> List[Path]:
        """List of full Path objects to all images in sorted order."""
        return [self.image_dir / name for name in self._image_filenames]

    def __len__(self) -> int:
        return len(self._image_filenames)

    def __getitem__(self, idx: int) -> Path:
        return self.image_dir / self._image_filenames[idx]

    def get_path(self, filename: str) -> Path:
        """Resolve full path for an image filename, verifying its existence.

        Args:
            filename: Name of the image file.

        Returns:
            Resolved Path.

        Raises:
            FileNotFoundError: If the file is not in this dataset.
        """
        if filename not in self._image_filenames:
            raise FileNotFoundError(f"Image '{filename}' not found in dataset: {self.image_dir}")
        return self.image_dir / filename

    def validate_manifest_files(self, filenames: List[str]) -> bool:
        """Verify that every filename in the list exists in this dataset.

        Args:
            filenames: List of image filenames to verify.

        Returns:
            True if all exist.

        Raises:
            FileNotFoundError: If any filename is missing.
        """
        available = set(self._image_filenames)
        missing = [f for f in filenames if f not in available]
        if missing:
            raise FileNotFoundError(f"{len(missing)} images missing from dataset (e.g. {missing[:3]})")
        return True
