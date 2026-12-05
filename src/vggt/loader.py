"""Loader and serializer for precomputed VGGT outputs (.npz and .pt formats).

Enables CPU-side downstream pipeline processing of GPU-generated VGGT
reconstructions without requiring an active GPU or local CUDA installation.
"""

from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", message=".*Failed to initialize NumPy.*")

import ctypes
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch

from src.data.sampler import ImageManifest
from src.vggt.base import VGGTResult


def _safe_numpy_to_torch(arr: np.ndarray, default_dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Convert numpy array to PyTorch tensor via buffer to bypass NumPy 2.x / PyTorch 1.x ABI mismatches."""
    arr_c = np.ascontiguousarray(arr)
    if arr_c.size == 0:
        return torch.empty(arr_c.shape, dtype=default_dtype)
    buf = (ctypes.c_char * arr_c.nbytes).from_address(arr_c.ctypes.data)
    dtype_map = {
        np.dtype(np.float64): torch.float64,
        np.dtype(np.float32): torch.float32,
        np.dtype(np.int64): torch.int64,
        np.dtype(np.int32): torch.int32,
        np.dtype(np.uint8): torch.uint8,
    }
    target_dtype = dtype_map.get(arr_c.dtype, default_dtype)
    return torch.frombuffer(buf, dtype=target_dtype).reshape(arr_c.shape).clone()


def _safe_torch_to_numpy(t: torch.Tensor) -> np.ndarray:
    """Convert PyTorch tensor to numpy array via buffer to bypass NumPy 2.x / PyTorch 1.x ABI mismatches."""
    t_c = t.detach().cpu().contiguous()
    if t_c.numel() == 0:
        return np.empty(t_c.shape, dtype=np.float64)
    buf = (ctypes.c_char * (t_c.element_size() * t_c.numel())).from_address(t_c.data_ptr())
    dtype_map = {
        torch.float64: np.float64,
        torch.float32: np.float32,
        torch.int64: np.int64,
        torch.int32: np.int32,
        torch.uint8: np.uint8,
    }
    target_dtype = dtype_map.get(t_c.dtype, np.float64)
    return np.frombuffer(buf, dtype=target_dtype).reshape(t_c.shape).copy()


def _torch_load_cpu(path: Path) -> Any:
    """Load a PyTorch serialized archive onto CPU safely across PyTorch 1.x and 2.x."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def save_vggt_output(result: VGGTResult, file_path: Union[str, Path]) -> Path:
    """Serialize a VGGTResult to disk in .npz or .pt format.

    Args:
        result: VGGTResult instance to save.
        file_path: Destination path (.npz or .pt).

    Returns:
        Path to the saved file.

    Raises:
        ValueError: If file extension is neither .npz nor .pt.
    """
    out_path = Path(file_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ext = out_path.suffix.lower()
    if ext == ".npz":
        data: Dict[str, Any] = {
            "image_filenames": np.array(result.image_filenames, dtype=str),
            "pred_cameras": result.pred_cameras,
            "world_points": result.world_points,
            "world_points_conf": result.world_points_conf,
        }
        if result.depth_maps is not None:
            data["depth_maps"] = result.depth_maps
        if result.intrinsics is not None:
            data["intrinsics"] = result.intrinsics
        if result.depth_conf is not None:
            data["depth_conf"] = result.depth_conf
        if result.rgb is not None:
            data["rgb"] = result.rgb
        np.savez_compressed(out_path, **data)
    elif ext == ".pt":
        # Convert numpy arrays to torch tensors safely
        torch_data: Dict[str, Any] = {
            "image_filenames": result.image_filenames,
            "pred_cameras": _safe_numpy_to_torch(result.pred_cameras),
            "world_points": _safe_numpy_to_torch(result.world_points),
            "world_points_conf": _safe_numpy_to_torch(result.world_points_conf),
        }
        if result.depth_maps is not None:
            torch_data["depth_maps"] = _safe_numpy_to_torch(result.depth_maps)
        if result.intrinsics is not None:
            torch_data["intrinsics"] = _safe_numpy_to_torch(result.intrinsics)
        if result.depth_conf is not None:
            torch_data["depth_conf"] = _safe_numpy_to_torch(result.depth_conf)
        if result.rgb is not None:
            torch_data["rgb"] = _safe_numpy_to_torch(result.rgb)
        torch.save(torch_data, out_path)
    else:
        raise ValueError(f"Unsupported file format '{ext}'. Must be '.npz' or '.pt'.")

    return out_path


def load_vggt_output(
    file_path: Union[str, Path],
    manifest: Optional[ImageManifest] = None,
) -> VGGTResult:
    """Load and validate precomputed VGGT outputs from a .npz or .pt file.

    Validation Rules:
    -----------------
    1. File existence and supported format (.npz or .pt).
    2. Presence of required fields: `pred_cameras`, `world_points`, `world_points_conf`, `image_filenames`.
    3. Structural consistency: S = len(image_filenames) matches camera and point map batch dimensions.
    4. Dense map spatial alignment: (S, H, W, 3) for points and (S, H, W) for confidence.
    5. Finite numerical check: Rejects arrays containing NaN or Inf.
    6. Strict manifest validation (if provided): Image count, names, and sequence order must match exactly.
    7. Confidence preservation: Raw confidence values are preserved verbatim without normalization.

    Args:
        file_path: Path to precomputed .npz or .pt file.
        manifest: Optional ImageManifest to validate filenames and sequence order against.

    Returns:
        Validated VGGTResult in native coordinate convention.

    Raises:
        FileNotFoundError: If file_path does not exist.
        ValueError: If file format is invalid, required fields are missing, shapes mismatch,
                    NaN/Inf is detected, or image count/ordering disagrees with manifest.
    """
    path = Path(file_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"VGGT precomputed file not found: {path}")

    ext = path.suffix.lower()
    if ext == ".npz":
        with np.load(path, allow_pickle=True) as npz:
            raw_dict = dict(npz)
            raw_filenames = raw_dict.get("image_filenames")
            if raw_filenames is not None:
                image_filenames = [str(x) for x in raw_filenames.tolist()]
            else:
                image_filenames = []
            pred_cameras = raw_dict.get("pred_cameras")
            world_points = raw_dict.get("world_points")
            world_points_conf = raw_dict.get("world_points_conf")
            depth_maps = raw_dict.get("depth_maps", None)
            if depth_maps is None:
                depth_maps = raw_dict.get("depth_map", None)
            if depth_maps is None:
                depth_maps = raw_dict.get("depth", None)
            intrinsics = raw_dict.get("intrinsics", None)
            depth_conf = raw_dict.get("depth_conf", None)
            rgb = raw_dict.get("rgb", None)
    elif ext == ".pt":
        loaded = _torch_load_cpu(path)
        if not isinstance(loaded, dict):
            raise ValueError(f"Expected dict in {path}, got {type(loaded)}")
        raw_filenames = loaded.get("image_filenames")
        image_filenames = [str(x) for x in raw_filenames] if raw_filenames is not None else []
        pred_cameras = loaded.get("pred_cameras")
        world_points = loaded.get("world_points")
        world_points_conf = loaded.get("world_points_conf")
        depth_maps = loaded.get("depth_maps", None)
        if depth_maps is None:
            depth_maps = loaded.get("depth_map", None)
        if depth_maps is None:
            depth_maps = loaded.get("depth", None)
        intrinsics = loaded.get("intrinsics", None)
        depth_conf = loaded.get("depth_conf", None)
        rgb = loaded.get("rgb", None)

        if isinstance(rgb, torch.Tensor):
            rgb = _safe_torch_to_numpy(rgb)

        if isinstance(pred_cameras, torch.Tensor):
            pred_cameras = _safe_torch_to_numpy(pred_cameras)
        if isinstance(world_points, torch.Tensor):
            world_points = _safe_torch_to_numpy(world_points)
        if isinstance(world_points_conf, torch.Tensor):
            world_points_conf = _safe_torch_to_numpy(world_points_conf)
        if isinstance(depth_maps, torch.Tensor):
            depth_maps = _safe_torch_to_numpy(depth_maps)
        if isinstance(intrinsics, torch.Tensor):
            intrinsics = _safe_torch_to_numpy(intrinsics)
        if isinstance(depth_conf, torch.Tensor):
            depth_conf = _safe_torch_to_numpy(depth_conf)
    else:
        raise ValueError(f"Unsupported format '{ext}'. Must be '.npz' or '.pt'.")

    if rgb is not None:
        rgb = np.asarray(rgb)
        if rgb.ndim == 5 and rgb.shape[0] == 1:
            rgb = rgb[0]

    # 1. Required keys presence
    if pred_cameras is None:
        raise ValueError(f"Missing 'pred_cameras' in {path}")
    if world_points is None:
        raise ValueError(f"Missing 'world_points' in {path}")
    if world_points_conf is None:
        raise ValueError(f"Missing 'world_points_conf' in {path}")
    if not image_filenames:
        raise ValueError(f"Missing or empty 'image_filenames' in {path}")

    num_images = len(image_filenames)

    # Squeeze extra leading batch dimension if present (e.g. (1, S, ...))
    if pred_cameras.ndim == 4 and pred_cameras.shape[0] == 1:
        pred_cameras = pred_cameras[0]
    if world_points.ndim == 5 and world_points.shape[0] == 1:
        world_points = world_points[0]
    if world_points_conf.ndim == 4 and world_points_conf.shape[0] == 1:
        world_points_conf = world_points_conf[0]
    if depth_maps is not None and depth_maps.ndim == 4 and depth_maps.shape[0] == 1 and num_images > 1:
        depth_maps = depth_maps[0]
    if depth_maps is not None and depth_maps.ndim == 4 and depth_maps.shape[-1] == 1:
        depth_maps = depth_maps[..., 0]
    if depth_conf is not None and depth_conf.ndim == 4 and depth_conf.shape[0] == 1:
        depth_conf = depth_conf[0]
    if intrinsics is not None and intrinsics.ndim == 4 and intrinsics.shape[0] == 1:
        intrinsics = intrinsics[0]

    # 2. Camera shape validation: (S, 4, 4) or (S, 3, 4)
    if pred_cameras.shape[0] != num_images:
        raise ValueError(
            f"Camera count mismatch: {num_images} image filenames but {pred_cameras.shape[0]} cameras."
        )
    if pred_cameras.ndim != 3 or pred_cameras.shape[1:] not in ((4, 4), (3, 4)):
        raise ValueError(
            f"Invalid pred_cameras shape: {pred_cameras.shape}. Expected (S, 4, 4) or (S, 3, 4)."
        )

    # 3. Point map and confidence shape validation
    if world_points.shape[0] != num_images:
        raise ValueError(
            f"Point map view count mismatch: {num_images} images but {world_points.shape[0]} views in points."
        )
    if world_points_conf.shape[0] != num_images:
        raise ValueError(
            f"Confidence view count mismatch: {num_images} images but {world_points_conf.shape[0]} views in conf."
        )

    # If dense maps (S, H, W, 3), check spatial dimensions match confidence (S, H, W)
    if world_points.ndim == 4:
        if world_points.shape[-1] != 3:
            raise ValueError(f"Expected 3 channels (X, Y, Z) in world_points, got {world_points.shape[-1]}")
        expected_conf_shape = world_points.shape[:3]
        if world_points_conf.shape != expected_conf_shape:
            raise ValueError(
                f"Confidence shape {world_points_conf.shape} does not match point map spatial shape {expected_conf_shape}"
            )

    # 4. Finite numerical validation (NaN / Inf checks)
    if not np.all(np.isfinite(pred_cameras)):
        raise ValueError("Non-finite values (NaN or Inf) detected in pred_cameras.")
    if not np.all(np.isfinite(world_points)):
        raise ValueError("Non-finite values (NaN or Inf) detected in world_points.")
    if not np.all(np.isfinite(world_points_conf)):
        raise ValueError("Non-finite values (NaN or Inf) detected in world_points_conf.")

    # 5. Manifest correspondence verification (if provided)
    if manifest is not None:
        if manifest.selected_image_count != num_images:
            raise ValueError(
                f"Manifest image count mismatch: manifest specifies {manifest.selected_image_count} images, "
                f"but VGGT output contains {num_images} images."
            )
        if list(manifest.selected_image_filenames) != list(image_filenames):
            raise ValueError(
                "Image filenames or ordering in VGGT output do not match the provided ImageManifest."
            )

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
