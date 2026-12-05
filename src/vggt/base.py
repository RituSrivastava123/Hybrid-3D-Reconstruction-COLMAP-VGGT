"""VGGT (Visual Geometry Grounded Transformer) data structures and inference interface.

Architecture & Output Specifications:
--------------------------------------
Reference:
    "VGGT: Visual Geometry Grounded Transformer" (Meta FAIR, arXiv:2503.11651)
    Official Repository: https://github.com/facebookresearch/vggt

Official Camera Extrinsic Convention:
-------------------------------------
    The official VGGT implementation obtains camera poses via:
        extrinsic, intrinsic = pose_encoding_to_extri_intri(...)
    and explicitly documents the extrinsic matrices as:
        "following OpenCV convention (camera from world)"
    
    Therefore, the RAW official VGGT extrinsic matrices are world-to-camera (w2c):
        X_cam = R_w2c * X_world + t_w2c
    
    The camera optical center in world coordinates is:
        C_world = -R_w2c^T * t_w2c
    
    The camera-to-world rotation matrix is:
        R_c2w = R_w2c^T

Outputs produced by official VGGT forward pass:
    - `pred_cameras`: Extrinsic transformation matrices of shape (S, 4, 4) or (S, 3, 4)
      following the OpenCV world-to-camera [R_w2c | t_w2c] convention.
    - `world_points`: 3D point maps of shape (S, H, W, 3) representing the dense 3D
      coordinates (X, Y, Z) predicted for each pixel of each input view in native VGGT world space.
    - `world_points_conf`: Per-pixel confidence map of shape (S, H, W).
      * CRITICAL: Raw VGGT confidence values are model-internal log-likelihood / confidence
        logits. They are NOT normalized to [0, 1] and MUST NOT be assumed to follow any
        arbitrary bounded distribution or thresholded prematurely.
    - `depth`: Dense depth maps of shape (S, H, W) or (S, H, W, 1).

Coordinate Conventions:
-----------------------
    - VGGT coordinates are expressed in an internal feed-forward coordinate frame rooted
      in the canonical reference view (typically the first view in the sequence).
    - In this stage, all VGGT outputs remain strictly in their native coordinate system.
    - No Sim(3) alignment, coordinate transformation, or fusion is applied at this stage.
    - Ground-truth poses must NEVER be used for reconstruction alignment.
"""

from __future__ import annotations

import warnings
warnings.filterwarnings("ignore", message=".*Failed to initialize NumPy.*")

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch


@dataclass
class VGGTResult:
    """Encapsulates raw, un-aligned predictions from VGGT for a sequence of views."""

    image_filenames: List[str]
    pred_cameras: np.ndarray          # Shape: (S, 4, 4) or (S, 3, 4) - OpenCV w2c [R | t]
    world_points: np.ndarray          # Shape: (S, H, W, 3) or (P, 3)
    world_points_conf: np.ndarray     # Shape: (S, H, W) or (P,) - RAW UNNORMALIZED
    depth_maps: Optional[np.ndarray] = None  # Shape: (S, H, W)
    intrinsics: Optional[np.ndarray] = None  # Shape: (S, 3, 3) or (3, 3)
    depth_conf: Optional[np.ndarray] = None  # Shape: (S, H, W) or (P,)

    rgb: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.image_filenames = list(self.image_filenames)
        self.pred_cameras = np.asarray(self.pred_cameras, dtype=np.float64)
        self.world_points = np.asarray(self.world_points, dtype=np.float64)
        self.world_points_conf = np.asarray(self.world_points_conf, dtype=np.float64)
        if self.depth_maps is not None:
            self.depth_maps = np.asarray(self.depth_maps, dtype=np.float64)
        if self.intrinsics is not None:
            self.intrinsics = np.asarray(self.intrinsics, dtype=np.float64)
        if self.depth_conf is not None:
            self.depth_conf = np.asarray(self.depth_conf, dtype=np.float64)

        if self.rgb is not None:
            rgb = np.asarray(self.rgb)

            if rgb.shape != self.world_points.shape:
                raise ValueError(
                    "RGB shape must match world_points"
                )

            if rgb.dtype == np.uint8:
                rgb = rgb.astype(np.float32) / 255.0
            elif np.issubdtype(rgb.dtype, np.floating):
                rgb = rgb.astype(np.float32)
            else:
                raise ValueError(
                    "RGB must be uint8 or normalized float"
                )

            if not np.isfinite(rgb).all():
                raise ValueError("RGB contains non-finite values")

            if np.any(rgb < 0) or np.any(rgb > 1):
                raise ValueError("RGB must be in [0, 1]")

            self.rgb = rgb

    @property
    def has_rgb(self) -> bool:
        return self.rgb is not None

    @property
    def num_frames(self) -> int:
        """Sequence length S (number of processed views)."""
        return len(self.image_filenames)

    @property
    def has_dense_maps(self) -> bool:
        """True if points are organized as 2D spatial maps (S, H, W, 3)."""
        return self.world_points.ndim == 4 and self.world_points.shape[-1] == 3

    @property
    def image_height(self) -> Optional[int]:
        return self.world_points.shape[1] if self.has_dense_maps else None

    @property
    def image_width(self) -> Optional[int]:
        return self.world_points.shape[2] if self.has_dense_maps else None

    @property
    def total_points(self) -> int:
        """Total count of 3D point predictions across all views."""
        if self.has_dense_maps:
            return int(np.prod(self.world_points.shape[:3]))
        return self.world_points.shape[0]

    def get_camera_poses(self) -> Dict[str, np.ndarray]:
        """Map image filenames to their 4x4 or 3x4 camera extrinsic matrices."""
        return {name: self.pred_cameras[i] for i, name in enumerate(self.image_filenames)}

    def get_camera_centers(
        self,
        convention: str = "w2c",
        assume_c2w: Optional[bool] = None,
    ) -> Dict[str, np.ndarray]:
        """Extract camera optical centers for each registered image in world coordinates.

        Official VGGT Convention:
            Following OpenCV camera-from-world convention (world-to-camera, w2c):
                X_cam = R_w2c * X_world + t_w2c
            The camera optical center in world coordinates is:
                C_world = -R_w2c^T * t_w2c

        Args:
            convention: 'w2c' (official OpenCV camera-from-world convention, C = -R^T * t)
                        or 'c2w' (camera-to-world, C = t). Default: 'w2c'.
            assume_c2w: Optional legacy boolean flag. If provided, overrides convention.

        Returns:
            Dict mapping filename to 3-element optical center array C_world.
        """
        if assume_c2w is not None:
            convention = "c2w" if assume_c2w else "w2c"

        centers: Dict[str, np.ndarray] = {}
        for i, name in enumerate(self.image_filenames):
            mat = self.pred_cameras[i]
            if convention == "w2c":
                R = mat[:3, :3]
                t = mat[:3, 3]
                centers[name] = -np.dot(R.T, t)
            else:
                centers[name] = mat[:3, 3].copy()
        return centers

    def get_point_cloud(self, flatten: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """Extract 3D points and their corresponding raw confidence values.

        CRITICAL: Raw confidence values are returned strictly without normalization
        or thresholding.

        Args:
            flatten: If True, flattens dense (S, H, W, 3) maps to (P, 3) and (P,).

        Returns:
            Tuple of (points, confidence) arrays.
        """
        if flatten and self.has_dense_maps:
            pts = self.world_points.reshape(-1, 3)
            conf = self.world_points_conf.reshape(-1)
            return pts, conf
        return self.world_points, self.world_points_conf

    def summary(self) -> Dict[str, Any]:
        """Compute structural and statistical summary of VGGT predictions."""
        conf_flat = self.world_points_conf.flatten()
        return {
            "num_views": self.num_frames,
            "has_dense_maps": self.has_dense_maps,
            "has_intrinsics": self.intrinsics is not None,
            "has_depth_maps": self.depth_maps is not None,
            "has_depth_conf": self.depth_conf is not None,
            "image_height": self.image_height,
            "image_width": self.image_width,
            "total_points": self.total_points,
            "camera_matrix_shape": list(self.pred_cameras.shape),
            "point_map_shape": list(self.world_points.shape),
            "confidence_shape": list(self.world_points_conf.shape),
            "raw_confidence_min": float(np.min(conf_flat)) if len(conf_flat) > 0 else 0.0,
            "raw_confidence_max": float(np.max(conf_flat)) if len(conf_flat) > 0 else 0.0,
            "raw_confidence_mean": float(np.mean(conf_flat)) if len(conf_flat) > 0 else 0.0,
            "raw_confidence_median": float(np.median(conf_flat)) if len(conf_flat) > 0 else 0.0,
        }


def run_vggt_inference(
    image_paths: List[Union[str, Path]],
    device: str = "cuda",
    model_name_or_path: str = "facebook/VGGT-1B",
    dtype: str = "bfloat16",
) -> VGGTResult:
    """Interface / entrypoint for VGGT model inference on an NVIDIA GPU.

    This function represents the GPU-side inference worker. In the local CPU
    environment, this stub cleanly documents requirements and rejects execution
    if CUDA is unavailable.

    When running in an NVIDIA GPU environment (Colab / GPU cluster):
        1. Installs official `vggt`: `pip install git+https://github.com/facebookresearch/vggt.git`
        2. Loads pre-trained model:
           `from vggt.models.vggt import VGGT`
           `model = VGGT.from_pretrained(model_name_or_path).to(device)`
        3. Preprocesses input views via `vggt.utils.load_fn.load_and_preprocess_images`.
        4. Runs forward pass:
           `with torch.no_grad(): predictions = model(images)`
        5. Packages tensors into a `VGGTResult` instance where `pred_cameras` follows
           the official OpenCV world-to-camera [R_w2c | t_w2c] convention.

    Args:
        image_paths: Ordered list of input image paths from ImageManifest.
        device: Target torch device ('cuda' or 'cpu').
        model_name_or_path: Hugging Face hub ID or local weights path.
        dtype: PyTorch precision ('float32', 'float16', 'bfloat16').

    Returns:
        VGGTResult containing predicted cameras, point maps, and raw confidence.

    Raises:
        RuntimeError: If device='cuda' is requested on a system without CUDA.
        ImportError: If official `vggt` package is not installed.
    """
    _DTYPE_MAP = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if dtype not in _DTYPE_MAP:
        raise ValueError(f"Unsupported dtype '{dtype}'. Expected one of {sorted(_DTYPE_MAP)}.")

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is not available on this local system. "
            "VGGT feed-forward inference requires an NVIDIA GPU (e.g., Google Colab, "
            "university cluster, or dedicated GPU workstation). "
            "For local testing and downstream development on CPU, use the precomputed loader "
            "`load_vggt_output` with pre-generated .npz or .pt output files, or pass device='cpu'."
        )

    try:
        from vggt.models.vggt import VGGT  # type: ignore
        from vggt.utils.load_fn import load_and_preprocess_images  # type: ignore
    except ImportError as err:
        raise ImportError(
            "The official `vggt` package is not installed. "
            "In your GPU/HPC environment, install it via: "
            "pip install git+https://github.com/facebookresearch/vggt.git"
        ) from err

    torch_device = torch.device(device)
    target_dtype = torch.float32 if torch_device.type == "cpu" and dtype == "float16" else _DTYPE_MAP[dtype]
    model = VGGT.from_pretrained(model_name_or_path).eval().to(device=torch_device, dtype=target_dtype)

    str_paths = [str(p) for p in image_paths]
    images = load_and_preprocess_images(str_paths).to(device=torch_device, dtype=target_dtype)

    with torch.no_grad():
        predictions = model(images)

    # Extract official output tensors
    pred_cameras = predictions["pred_cameras"].detach().cpu().numpy()
    world_points = predictions["world_points"].detach().cpu().numpy()
    world_points_conf = predictions["world_points_conf"].detach().cpu().numpy()
    depth_maps = predictions.get("depth", None)
    if depth_maps is not None:
        depth_maps = depth_maps.detach().cpu().numpy()

    # Squeeze potential batch dimension
    if pred_cameras.ndim == 4 and pred_cameras.shape[0] == 1:
        pred_cameras = pred_cameras[0]
    if world_points.ndim == 5 and world_points.shape[0] == 1:
        world_points = world_points[0]
    if world_points_conf.ndim == 4 and world_points_conf.shape[0] == 1:
        world_points_conf = world_points_conf[0]
    if depth_maps is not None and depth_maps.ndim == 4 and depth_maps.shape[0] == 1:
        depth_maps = depth_maps[0]

    filenames = [Path(p).name for p in image_paths]

    return VGGTResult(
        image_filenames=filenames,
        pred_cameras=pred_cameras,
        world_points=world_points,
        world_points_conf=world_points_conf,
        depth_maps=depth_maps,
    )
