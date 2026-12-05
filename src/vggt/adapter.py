"""VGGT Inference / Export Adapter.

Bridges official VGGT model predictions (from GPU execution on Google Colab,
college cluster, or precomputed serialization) into the project's standardized
VGGTResult data structure.

Pipeline Role:
--------------
Official VGGT Output (remote GPU / .npz / .pt / in-memory dict)
        ↓
VGGTExportAdapter (standardizes keys, validates w2c convention, enforces manifest ordering)
        ↓
standardized VGGTResult
        ↓
Camera Matcher / Sim(3) Alignment / Task 6A Validator

Official Camera Extrinsic Convention:
-------------------------------------
Following OpenCV camera-from-world (world-to-camera, w2c) convention:
    X_cam = R_w2c * X_world + t_w2c
Camera optical center:
    C_world = -R_w2c^T * t_w2c
Camera orientation in world reference frame:
    R_c2w = R_w2c^T

Ground-Truth Rule:
------------------
ScanNet++ ground-truth poses, GT depth, or GT geometry must NEVER be used to
construct or correct VGGT output. GT remains strictly an offline benchmark diagnostic.
"""

from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", message=".*Failed to initialize NumPy.*")

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from src.data.sampler import ImageManifest
from src.vggt.base import VGGTResult
from src.vggt.loader import (
    _safe_numpy_to_torch,
    _safe_torch_to_numpy,
    _torch_load_cpu,
    load_vggt_output,
    save_vggt_output,
)


# Canonical key mappings for official and export variant names
_KEY_ALIASES: Dict[str, List[str]] = {
    "pred_cameras": ["pred_cameras", "cameras", "extrinsic", "extrinsics", "camera_poses"],
    "world_points": ["world_points", "points", "point_map", "point_maps", "pts3d"],
    "world_points_conf": ["world_points_conf", "confidence", "conf", "points_conf", "pts3d_conf"],
    "depth_maps": ["depth_maps", "depth_map", "depth", "depths", "pred_depth"],
    "depth_conf": ["depth_conf", "depth_confidence", "pred_depth_conf"],
    "intrinsics": ["intrinsics", "intrinsic", "pred_intrinsics", "K"],
    "image_filenames": ["image_filenames", "filenames", "images", "image_names", "names"],
}


def _extract_aliased_field(data: Dict[str, Any], canonical_key: str) -> Optional[Any]:
    """Find a field in a dictionary using canonical key or any known alias."""
    aliases = _KEY_ALIASES.get(canonical_key, [canonical_key])
    for alias in aliases:
        if alias in data and data[alias] is not None:
            return data[alias]
    return None


def _to_numpy_array(val: Any) -> np.ndarray:
    """Safely convert tensor, array, or list to contiguous numpy array."""
    if isinstance(val, torch.Tensor):
        return _safe_torch_to_numpy(val)
    if isinstance(val, np.ndarray):
        return np.ascontiguousarray(val)
    return np.asarray(val)


class VGGTExportAdapter:
    """Adapter bridging raw VGGT inference outputs into standardized VGGTResult.

    Enforces:
    1. Strict OpenCV w2c extrinsic convention ([R_w2c | t_w2c], C = -R^T t).
    2. Strict ImageManifest sequence ordering and image count validation.
    3. Finiteness of all numerical fields (no NaN or Inf).
    4. Preservation of raw, unnormalized confidence scores.
    5. Clean decoupling of GPU inference from CPU downstream processing.
    """

    @classmethod
    def validate_manifest_alignment(
        cls,
        manifest: ImageManifest,
        image_filenames: List[str],
    ) -> None:
        """Strictly validate image count, correspondence, and sequence ordering against manifest.

        Args:
            manifest: Ground-truth ImageManifest for the experiment.
            image_filenames: List of image filenames from the VGGT output.

        Raises:
            ValueError: If counts mismatch, filenames are missing/unexpected, or ordering differs.
        """
        expected_names = list(manifest.selected_image_filenames)
        actual_names = [Path(f).name for f in image_filenames]

        # 1. Image count check
        if len(actual_names) != manifest.selected_image_count:
            raise ValueError(
                f"VGGT output view count mismatch: manifest requires {manifest.selected_image_count} images, "
                f"but VGGT output contains {len(actual_names)} images."
            )

        # 2. Missing and unexpected images check
        expected_set = set(expected_names)
        actual_set = set(actual_names)
        missing = expected_set - actual_set
        unexpected = actual_set - expected_set

        if missing or unexpected:
            err_msg = ["Image correspondence mismatch between VGGT output and ImageManifest:"]
            if missing:
                err_msg.append(f"  Missing images ({len(missing)}): {sorted(list(missing))[:5]}...")
            if unexpected:
                err_msg.append(f"  Unexpected images ({len(unexpected)}): {sorted(list(unexpected))[:5]}...")
            raise ValueError("\n".join(err_msg))

        # 3. Exact index-by-index sequence order check
        for idx, (expected, actual) in enumerate(zip(expected_names, actual_names)):
            if expected != actual:
                raise ValueError(
                    f"Image sequence ordering mismatch at index {idx}: "
                    f"manifest expects '{expected}', but VGGT output contains '{actual}'. "
                    f"VGGT view sequence must strictly preserve the deterministic manifest ordering."
                )

    @classmethod
    def verify_opencv_w2c_convention(cls, pred_cameras: np.ndarray) -> None:
        """Validate camera extrinsic dimensions and SO(3) rotation validity under OpenCV w2c convention.

        Convention:
            X_cam = R_w2c * X_world + t_w2c
            C_world = -R_w2c^T * t_w2c

        Args:
            pred_cameras: Extrinsic matrices of shape (S, 4, 4) or (S, 3, 4).

        Raises:
            ValueError: If shape is invalid or rotation matrices violate SO(3) properties.
        """
        if pred_cameras.ndim != 3 or pred_cameras.shape[1:] not in ((4, 4), (3, 4)):
            raise ValueError(
                f"Invalid pred_cameras shape: {pred_cameras.shape}. "
                f"Expected shape (S, 4, 4) or (S, 3, 4) following OpenCV w2c [R_w2c | t_w2c]."
            )

        num_cameras = pred_cameras.shape[0]
        for i in range(num_cameras):
            R = pred_cameras[i, :3, :3]
            det = float(np.linalg.det(R))

            # Must be a proper rotation with det(R) ≈ +1 (reject reflections / invalid matrices)
            if abs(det - 1.0) > 1e-2:
                raise ValueError(
                    f"Camera extrinsic at index {i} violates SO(3) rotation property: "
                    f"det(R) = {det:.4f} (expected +1.0). "
                    f"Ensure extrinsics follow OpenCV camera-from-world convention."
                )

            # Check approximate orthonormality: R * R^T ≈ I
            ortho_err = float(np.linalg.norm(np.dot(R, R.T) - np.eye(3)))
            if ortho_err > 1e-2:
                raise ValueError(
                    f"Camera rotation at index {i} is not orthonormal: "
                    f"||R R^T - I|| = {ortho_err:.4f} > 0.01."
                )

    @classmethod
    def adapt_dict(
        cls,
        raw_export: Dict[str, Any],
        manifest: Optional[ImageManifest] = None,
    ) -> VGGTResult:
        """Convert a raw VGGT prediction dictionary into a standardized VGGTResult.

        Args:
            raw_export: Dictionary containing VGGT predictions (from model forward pass or file).
            manifest: Optional ImageManifest to enforce strict ordering and view counts.

        Returns:
            Standardized VGGTResult instance.

        Raises:
            ValueError: If required fields are missing, shapes mismatch, non-finite values are
                        detected, or ordering disagrees with manifest.
        """
        # 1. Extract required fields (with alias resolution)
        raw_cams = _extract_aliased_field(raw_export, "pred_cameras")
        raw_pts = _extract_aliased_field(raw_export, "world_points")
        raw_conf = _extract_aliased_field(raw_export, "world_points_conf")
        raw_filenames = _extract_aliased_field(raw_export, "image_filenames")
        raw_depth = _extract_aliased_field(raw_export, "depth_maps")
        raw_depth_conf = _extract_aliased_field(raw_export, "depth_conf")
        raw_rgb = _extract_aliased_field(raw_export, "rgb")
        raw_intrinsics = _extract_aliased_field(raw_export, "intrinsics")

        if raw_cams is None:
            raise ValueError("VGGT export is missing 'pred_cameras'.")
        if raw_pts is None:
            raise ValueError("VGGT export is missing 'world_points'.")
        if raw_conf is None:
            raise ValueError("VGGT export is missing 'world_points_conf'.")

        # 2. Convert to numpy arrays
        pred_cameras = _to_numpy_array(raw_cams).astype(np.float64)
        world_points = _to_numpy_array(raw_pts).astype(np.float64)
        world_points_conf = _to_numpy_array(raw_conf).astype(np.float64)

        depth_maps: Optional[np.ndarray] = None
        if raw_depth is not None:
            depth_maps = _to_numpy_array(raw_depth).astype(np.float64)

        depth_conf: Optional[np.ndarray] = None
        if raw_depth_conf is not None:
            depth_conf = _to_numpy_array(raw_depth_conf).astype(np.float64)

        intrinsics: Optional[np.ndarray] = None
        if raw_intrinsics is not None:
            intrinsics = _to_numpy_array(raw_intrinsics).astype(np.float64)

        # 3. Squeeze potential batch dimension if present (e.g. (1, S, ...))
        if pred_cameras.ndim == 4 and pred_cameras.shape[0] == 1:
            pred_cameras = pred_cameras[0]
        if world_points.ndim == 5 and world_points.shape[0] == 1:
            world_points = world_points[0]
        if world_points_conf.ndim == 4 and world_points_conf.shape[0] == 1:
            world_points_conf = world_points_conf[0]
        if depth_maps is not None and depth_maps.ndim == 4 and depth_maps.shape[0] == 1 and (
            world_points.shape[0] != 1 or depth_maps.shape[-1] != 1
        ):
            depth_maps = depth_maps[0]
        if depth_maps is not None and depth_maps.ndim == 4 and depth_maps.shape[-1] == 1:
            depth_maps = depth_maps[..., 0]
        if depth_conf is not None and depth_conf.ndim == 4 and depth_conf.shape[0] == 1:
            depth_conf = depth_conf[0]
        if intrinsics is not None and intrinsics.ndim == 4 and intrinsics.shape[0] == 1:
            intrinsics = intrinsics[0]

        # 4. Resolve image filenames
        if raw_filenames is not None:
            if isinstance(raw_filenames, np.ndarray):
                image_filenames = [Path(str(f)).name for f in raw_filenames.tolist()]
            elif isinstance(raw_filenames, (list, tuple)):
                image_filenames = [Path(str(f)).name for f in raw_filenames]
            else:
                image_filenames = [Path(str(raw_filenames)).name]
        elif manifest is not None:
            image_filenames = list(manifest.selected_image_filenames)
        else:
            raise ValueError(
                "VGGT export does not include 'image_filenames' and no ImageManifest was provided. "
                "Explicit image filenames and sequence ordering are strictly required."
            )

        num_images = len(image_filenames)

        # 5. Validate against ImageManifest if provided
        if manifest is not None:
            cls.validate_manifest_alignment(manifest, image_filenames)

        # 6. Numerical finiteness check (no NaN / Inf)
        if not np.all(np.isfinite(pred_cameras)):
            raise ValueError("Non-finite values (NaN or Inf) detected in pred_cameras.")
        if not np.all(np.isfinite(world_points)):
            raise ValueError("Non-finite values (NaN or Inf) detected in world_points.")
        if not np.all(np.isfinite(world_points_conf)):
            raise ValueError("Non-finite values (NaN or Inf) detected in world_points_conf.")
        if depth_maps is not None and not np.all(np.isfinite(depth_maps)):
            raise ValueError("Non-finite values (NaN or Inf) detected in depth_maps.")

        # 7. Verify camera dimensions and OpenCV w2c convention
        if pred_cameras.shape[0] != num_images:
            raise ValueError(
                f"Camera count mismatch: {num_images} images but {pred_cameras.shape[0]} camera matrices."
            )
        cls.verify_opencv_w2c_convention(pred_cameras)

        # 8. Validate point map and confidence dimensions
        if world_points.shape[0] != num_images:
            raise ValueError(
                f"Point map view count mismatch: {num_images} images but {world_points.shape[0]} views in points."
            )
        if world_points_conf.shape[0] != num_images:
            raise ValueError(
                f"Confidence view count mismatch: {num_images} images but {world_points_conf.shape[0]} views in conf."
            )

        if world_points.ndim == 4:
            if world_points.shape[-1] != 3:
                raise ValueError(f"Expected 3 channels (X, Y, Z) in world_points, got {world_points.shape[-1]}")
            expected_conf_shape = world_points.shape[:3]
            if world_points_conf.shape != expected_conf_shape:
                raise ValueError(
                    f"Confidence shape {world_points_conf.shape} does not match point map spatial shape {expected_conf_shape}."
                )

        rgb = None

        if raw_rgb is not None:
            rgb = _to_numpy_array(raw_rgb)

            if (
                rgb.ndim == world_points.ndim + 1
                and rgb.shape[0] == 1
            ):
                rgb = rgb[0]

            if rgb.shape != world_points.shape:
                raise ValueError(
                    "RGB shape does not match world_points"
                )

        # 9. Return standardized VGGTResult
        return VGGTResult(
            image_filenames=image_filenames,
            pred_cameras=pred_cameras,
            world_points=world_points,
            world_points_conf=world_points_conf,
            depth_maps=depth_maps,
            intrinsics=intrinsics,
            depth_conf=depth_conf,
            rgb=rgb,
        )

    @classmethod
    def adapt_file(
        cls,
        file_path: Union[str, Path],
        manifest: Optional[ImageManifest] = None,
    ) -> VGGTResult:
        """Load and adapt a serialized VGGT output file (.npz or .pt).

        Args:
            file_path: Path to serialized VGGT output.
            manifest: Optional ImageManifest to enforce strict ordering.

        Returns:
            Standardized VGGTResult instance.
        """
        path = Path(file_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"VGGT export file not found: {path}")

        ext = path.suffix.lower()
        if ext == ".npz":
            with np.load(path, allow_pickle=True) as npz:
                raw_dict = dict(npz)
                return cls.adapt_dict(raw_dict, manifest=manifest)
        elif ext == ".pt":
            loaded = _torch_load_cpu(path)
            if not isinstance(loaded, dict):
                raise ValueError(f"Expected dict in {path}, got {type(loaded)}")
            return cls.adapt_dict(loaded, manifest=manifest)
        else:
            raise ValueError(f"Unsupported VGGT export format '{ext}'. Must be '.npz' or '.pt'.")

    @classmethod
    def adapt(
        cls,
        export_source: Union[str, Path, Dict[str, Any], VGGTResult],
        manifest: Optional[ImageManifest] = None,
    ) -> VGGTResult:
        """Universal adapter entrypoint for VGGT prediction artifacts.

        Accepts:
            - File path (.npz or .pt)
            - In-memory dictionary
            - Pre-existing VGGTResult (validates manifest alignment if manifest provided)

        Args:
            export_source: Export file path, dictionary, or VGGTResult.
            manifest: Optional ImageManifest.

        Returns:
            Standardized VGGTResult instance.
        """
        if isinstance(export_source, (str, Path)):
            return cls.adapt_file(export_source, manifest=manifest)
        if isinstance(export_source, dict):
            return cls.adapt_dict(export_source, manifest=manifest)
        if isinstance(export_source, VGGTResult):
            if manifest is not None:
                cls.validate_manifest_alignment(manifest, export_source.image_filenames)
            return export_source
        raise TypeError(f"Unsupported export_source type: {type(export_source)}")


def adapt_vggt_export(
    export_source: Union[str, Path, Dict[str, Any], VGGTResult],
    manifest: Optional[ImageManifest] = None,
) -> VGGTResult:
    """Convenience function to adapt a VGGT export into a standardized VGGTResult.

    Args:
        export_source: File path (.npz, .pt), prediction dict, or VGGTResult.
        manifest: Optional ImageManifest to enforce strict ordering.

    Returns:
        Standardized VGGTResult instance.
    """
    return VGGTExportAdapter.adapt(export_source, manifest=manifest)


def create_vggt_export_package(
    pred_cameras: Union[np.ndarray, torch.Tensor],
    world_points: Union[np.ndarray, torch.Tensor],
    world_points_conf: Union[np.ndarray, torch.Tensor],
    image_filenames: List[str],
    output_path: Union[str, Path],
    depth_maps: Optional[Union[np.ndarray, torch.Tensor]] = None,
    intrinsics: Optional[Union[np.ndarray, torch.Tensor]] = None,
    depth_conf: Optional[Union[np.ndarray, torch.Tensor]] = None,
    rgb: Optional[Union[np.ndarray, torch.Tensor]] = None,
) -> Path:
    """Helper for remote GPU / Google Colab scripts to save outputs in project format.

    Serializes tensors directly into a standardized `.npz` or `.pt` package that can
    be cleanly ingested locally on CPU via VGGTExportAdapter.

    Args:
        pred_cameras: Extrinsic matrices (S, 4, 4) following OpenCV w2c [R_w2c | t_w2c].
        world_points: 3D point maps (S, H, W, 3).
        world_points_conf: Raw unnormalized confidence scores (S, H, W).
        image_filenames: Ordered image filenames exactly matching the ImageManifest.
        output_path: Destination path (.npz or .pt).
        depth_maps: Optional dense depth maps (S, H, W).
        intrinsics: Optional intrinsics (S, 3, 3).
        depth_conf: Optional depth confidence (S, H, W).

    Returns:
        Path to the saved export package.
    """
    res = VGGTResult(
        image_filenames=[Path(f).name for f in image_filenames],
        pred_cameras=_to_numpy_array(pred_cameras),
        world_points=_to_numpy_array(world_points),
        world_points_conf=_to_numpy_array(world_points_conf),
        depth_maps=_to_numpy_array(depth_maps) if depth_maps is not None else None,
        intrinsics=_to_numpy_array(intrinsics) if intrinsics is not None else None,
        depth_conf=_to_numpy_array(depth_conf) if depth_conf is not None else None,
        rgb=_to_numpy_array(rgb) if rgb is not None else None,
    )
    return save_vggt_output(res, output_path)
