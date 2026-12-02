"""Binary parser and data structures for COLMAP sparse reconstruction models.

COLMAP Binary File Format Specifications:
-----------------------------------------
This module provides a pure Python reader for binary-formatted COLMAP sparse
reconstructions (typically stored in a sparse model directory as `cameras.bin`,
`images.bin`, and `points3D.bin`).

Coordinate System & Transformation Conventions:
-----------------------------------------------
1. Camera Coordinate System:
   - COLMAP adheres to the standard computer vision pinhole camera coordinate convention:
     * +X points right
     * +Y points down
     * +Z points forward (along the camera viewing direction / optical axis)
2. World-to-Camera Rigid Transformation:
   - A 3D point in world coordinates X_world = [X, Y, Z]^T is mapped to camera
     coordinates X_cam = [x, y, z]^T via:
         X_cam = R * X_world + t
     where:
       * R is a 3x3 orthonormal rotation matrix represented by a unit Hamilton
         quaternion qvec = [qw, qx, qy, qz]
       * t is a 3x1 translation vector tvec = [tx, ty, tz]^T
3. Camera Optical Center in World Coordinates:
   - The camera optical center C is the point where X_cam = [0, 0, 0]^T:
         0 = R * C + t  =>  C = -R^T * t
4. 3D Points:
   - Points are expressed in the arbitrary gauge-freedom world coordinate frame of the SfM model.
   - Each point contains:
     * xyz: [X, Y, Z] world coordinates
     * rgb: [R, G, B] color values in range [0, 255]
     * error: Mean reprojection error across all observing registered images in pixels
     * track: List of (image_id, point2D_idx) pairs indicating the 2D feature observations
              producing the triangulated 3D point.
"""

from __future__ import annotations

import collections
from dataclasses import dataclass
from pathlib import Path
import struct
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

# Camera model mapping in COLMAP (id -> (model_name, num_params))
CameraModel = collections.namedtuple("CameraModel", ["model_id", "model_name", "num_params"])

CAMERA_MODELS: Dict[int, CameraModel] = {
    0: CameraModel(model_id=0, model_name="SIMPLE_PINHOLE", num_params=3),       # f, cx, cy
    1: CameraModel(model_id=1, model_name="PINHOLE", num_params=4),              # fx, fy, cx, cy
    2: CameraModel(model_id=2, model_name="SIMPLE_RADIAL", num_params=4),        # f, cx, cy, k
    3: CameraModel(model_id=3, model_name="RADIAL", num_params=5),               # f, cx, cy, k1, k2
    4: CameraModel(model_id=4, model_name="OPENCV", num_params=8),               # fx, fy, cx, cy, k1, k2, p1, p2
    5: CameraModel(model_id=5, model_name="OPENCV_FISHEYE", num_params=8),       # fx, fy, cx, cy, k1, k2, k3, k4
    6: CameraModel(model_id=6, model_name="FULL_OPENCV", num_params=12),         # fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6
    7: CameraModel(model_id=7, model_name="FOV", num_params=5),                  # fx, fy, cx, cy, omega
    8: CameraModel(model_id=8, model_name="SIMPLE_RADIAL_FISHEYE", num_params=4),# f, cx, cy, k
    9: CameraModel(model_id=9, model_name="RADIAL_FISHEYE", num_params=5),        # f, cx, cy, k1, k2
    10: CameraModel(model_id=10, model_name="THIN_PRISM_FISHEYE", num_params=12),# fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, sx1, sy1
}


def qvec2rotmat(qvec: np.ndarray) -> np.ndarray:
    """Convert a Hamilton unit quaternion [qw, qx, qy, qz] to a 3x3 rotation matrix.

    Args:
        qvec: 4-element array [qw, qx, qy, qz].

    Returns:
        3x3 rotation matrix R such that X_cam = R * X_world + t.
    """
    qw, qx, qy, qz = qvec
    return np.array([
        [1.0 - 2.0 * (qy**2 + qz**2), 2.0 * (qx * qy - qw * qz), 2.0 * (qx * qz + qw * qy)],
        [2.0 * (qx * qy + qw * qz), 1.0 - 2.0 * (qx**2 + qz**2), 2.0 * (qy * qz - qw * qx)],
        [2.0 * (qx * qz - qw * qy), 2.0 * (qy * qz + qw * qx), 1.0 - 2.0 * (qx**2 + qy**2)]
    ], dtype=np.float64)


def rotmat2qvec(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to a Hamilton unit quaternion [qw, qx, qy, qz].

    Args:
        R: 3x3 rotation matrix.

    Returns:
        4-element unit quaternion array [qw, qx, qy, qz].
    """
    Rxx, Ryx, Rzx = R[0, 0], R[1, 0], R[2, 0]
    Rxy, Ryy, Rzy = R[0, 1], R[1, 1], R[2, 1]
    Rxz, Ryz, Rzz = R[0, 2], R[1, 2], R[2, 2]
    trace = Rxx + Ryy + Rzz
    if trace > 0.0:
        s = 0.5 / np.sqrt(trace + 1.0)
        qw = 0.25 / s
        qx = (Rzy - Ryz) * s
        qy = (Rxz - Rzx) * s
        qz = (Ryx - Rxy) * s
    elif (Rxx > Ryy) and (Rxx > Rzz):
        s = 2.0 * np.sqrt(1.0 + Rxx - Ryy - Rzz)
        qw = (Rzy - Ryz) / s
        qx = 0.25 * s
        qy = (Rxy + Ryx) / s
        qz = (Rxz + Rzx) / s
    elif Ryy > Rzz:
        s = 2.0 * np.sqrt(1.0 + Ryy - Rxx - Rzz)
        qw = (Rxz - Rzx) / s
        qx = (Rxy + Ryx) / s
        qy = 0.25 * s
        qz = (Ryz + Rzy) / s
    else:
        s = 2.0 * np.sqrt(1.0 + Rzz - Rxx - Ryy)
        qw = (Ryx - Rxy) / s
        qx = (Rxz + Rzx) / s
        qy = (Ryz + Rzy) / s
        qz = 0.25 * s
    return np.array([qw, qx, qy, qz], dtype=np.float64)


@dataclass
class Camera:
    """Represents a pinhole/radial/fisheye camera calibration model in COLMAP."""
    id: int
    model_id: int
    model_name: str
    width: int
    height: int
    params: np.ndarray

    @property
    def K(self) -> np.ndarray:
        """Construct the 3x3 intrinsic calibration matrix K."""
        K = np.eye(3, dtype=np.float64)
        if self.model_id in (0, 2, 3, 8, 9):  # SIMPLE models (f, cx, cy, ...)
            f = self.params[0]
            cx = self.params[1]
            cy = self.params[2]
            K[0, 0] = f
            K[1, 1] = f
            K[0, 2] = cx
            K[1, 2] = cy
        else:  # PINHOLE, OPENCV, etc. (fx, fy, cx, cy, ...)
            fx = self.params[0]
            fy = self.params[1]
            cx = self.params[2]
            cy = self.params[3]
            K[0, 0] = fx
            K[1, 1] = fy
            K[0, 2] = cx
            K[1, 2] = cy
        return K


@dataclass
class Image:
    """Represents a registered image in the COLMAP SfM model."""
    id: int
    qvec: np.ndarray
    tvec: np.ndarray
    camera_id: int
    name: str
    xys: np.ndarray
    point3D_ids: np.ndarray

    @property
    def R(self) -> np.ndarray:
        """3x3 rotation matrix mapping world to camera frame: X_cam = R * X_world + t."""
        return qvec2rotmat(self.qvec)

    @property
    def center(self) -> np.ndarray:
        """Camera optical center in world coordinates: C = -R^T * t."""
        return -np.dot(self.R.T, self.tvec)

    def world_to_cam_transform(self) -> np.ndarray:
        """4x4 homogeneous transformation matrix [R | t; 0 1]."""
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self.R
        T[:3, 3] = self.tvec
        return T

    def cam_to_world_transform(self) -> np.ndarray:
        """4x4 homogeneous transformation matrix [R^T | -R^T * t; 0 1]."""
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self.R.T
        T[:3, 3] = self.center
        return T


@dataclass
class Point3D:
    """Represents a triangulated 3D point in the COLMAP model."""
    id: int
    xyz: np.ndarray
    rgb: np.ndarray
    error: float
    image_ids: np.ndarray
    point2D_idxs: np.ndarray

    @property
    def track_length(self) -> int:
        """Number of 2D image observations contributing to this 3D point."""
        return len(self.image_ids)


class COLMAPReconstruction:
    """Container holding a parsed COLMAP sparse reconstruction model."""

    def __init__(
        self,
        cameras: Dict[int, Camera],
        images: Dict[int, Image],
        points3D: Dict[int, Point3D]
    ) -> None:
        self.cameras: Dict[int, Camera] = cameras
        self.images: Dict[int, Image] = images
        self.points3D: Dict[int, Point3D] = points3D

    @property
    def num_cameras(self) -> int:
        return len(self.cameras)

    @property
    def num_images(self) -> int:
        return len(self.images)

    @property
    def num_points3D(self) -> int:
        return len(self.points3D)

    def get_camera_centers(self) -> Dict[str, np.ndarray]:
        """Map registered image filenames to their 3D optical centers C in world coordinates.

        Returns:
            Dict mapping image filename (e.g. 'IMG_2331.JPG') to 3-element float64 array.
        """
        return {img.name: img.center for img in self.images.values()}

    def get_xyz(self) -> np.ndarray:
        """Get all 3D point coordinates as an (N, 3) float64 array."""
        if not self.points3D:
            return np.empty((0, 3), dtype=np.float64)
        return np.array([p.xyz for p in self.points3D.values()], dtype=np.float64)

    def get_rgb(self) -> np.ndarray:
        """Get all 3D point RGB color values as an (N, 3) uint8 array."""
        if not self.points3D:
            return np.empty((0, 3), dtype=np.uint8)
        return np.array([p.rgb for p in self.points3D.values()], dtype=np.uint8)

    def get_errors(self) -> np.ndarray:
        """Get mean reprojection errors for all 3D points as an (N,) float64 array."""
        if not self.points3D:
            return np.empty((0,), dtype=np.float64)
        return np.array([p.error for p in self.points3D.values()], dtype=np.float64)

    def get_track_lengths(self) -> np.ndarray:
        """Get track lengths (observation counts) for all 3D points as an (N,) int64 array."""
        if not self.points3D:
            return np.empty((0,), dtype=np.int64)
        return np.array([p.track_length for p in self.points3D.values()], dtype=np.int64)

    def summary(self) -> Dict[str, Any]:
        """Compute key summary statistics of the reconstruction."""
        errors = self.get_errors()
        tracks = self.get_track_lengths()
        return {
            "num_cameras": self.num_cameras,
            "num_registered_images": self.num_images,
            "num_points3D": self.num_points3D,
            "mean_reprojection_error": float(np.mean(errors)) if len(errors) > 0 else 0.0,
            "median_reprojection_error": float(np.median(errors)) if len(errors) > 0 else 0.0,
            "mean_track_length": float(np.mean(tracks)) if len(tracks) > 0 else 0.0,
            "median_track_length": float(np.median(tracks)) if len(tracks) > 0 else 0.0,
        }


def read_cameras_binary(path: Union[str, Path]) -> Dict[int, Camera]:
    """Parse a COLMAP cameras.bin file.

    Format:
        num_cameras (uint64)
        for each camera:
            camera_id (int32)
            model_id (int32)
            width (uint64)
            height (uint64)
            params (num_params x float64)

    Args:
        path: Path to cameras.bin.

    Returns:
        Dict mapping camera_id to Camera object.
    """
    cameras: Dict[int, Camera] = {}
    with open(path, "rb") as fid:
        num_cameras = struct.unpack("<Q", fid.read(8))[0]
        for _ in range(num_cameras):
            cam_id, model_id, width, height = struct.unpack("<iiQQ", fid.read(24))
            if model_id not in CAMERA_MODELS:
                raise ValueError(f"Unknown COLMAP camera model_id {model_id}")
            model = CAMERA_MODELS[model_id]
            params = np.array(
                struct.unpack(f"<{model.num_params}d", fid.read(8 * model.num_params)),
                dtype=np.float64
            )
            cameras[cam_id] = Camera(
                id=cam_id,
                model_id=model_id,
                model_name=model.model_name,
                width=width,
                height=height,
                params=params,
            )
    return cameras


def read_images_binary(path: Union[str, Path]) -> Dict[int, Image]:
    """Parse a COLMAP images.bin file.

    Format:
        num_reg_images (uint64)
        for each image:
            image_id (int32)
            qvec (4 x float64: qw, qx, qy, qz)
            tvec (3 x float64: tx, ty, tz)
            camera_id (int32)
            name (null-terminated string)
            num_points2D (uint64)
            for each point2D:
                x (float64)
                y (float64)
                point3D_id (int64, -1 if untriangulated)

    Args:
        path: Path to images.bin.

    Returns:
        Dict mapping image_id to Image object.
    """
    images: Dict[int, Image] = {}
    with open(path, "rb") as fid:
        num_reg_images = struct.unpack("<Q", fid.read(8))[0]
        for _ in range(num_reg_images):
            header = struct.unpack("<idddddddi", fid.read(64))
            image_id = header[0]
            qvec = np.array(header[1:5], dtype=np.float64)
            tvec = np.array(header[5:8], dtype=np.float64)
            camera_id = header[8]

            name_bytes = bytearray()
            while True:
                b = fid.read(1)
                if not b or b == b"\x00":
                    break
                name_bytes.extend(b)
            name = name_bytes.decode("utf-8")

            num_points2D = struct.unpack("<Q", fid.read(8))[0]
            if num_points2D > 0:
                raw_points = fid.read(24 * num_points2D)
                # Unpack x (f64), y (f64), point3D_id (i64)
                points_arr = np.frombuffer(raw_points, dtype=[("x", "<f8"), ("y", "<f8"), ("id", "<i8")])
                xys = np.column_stack((points_arr["x"], points_arr["y"]))
                point3D_ids = points_arr["id"]
            else:
                xys = np.empty((0, 2), dtype=np.float64)
                point3D_ids = np.empty((0,), dtype=np.int64)

            images[image_id] = Image(
                id=image_id,
                qvec=qvec,
                tvec=tvec,
                camera_id=camera_id,
                name=name,
                xys=xys,
                point3D_ids=point3D_ids,
            )
    return images


def read_points3D_binary(path: Union[str, Path]) -> Dict[int, Point3D]:
    """Parse a COLMAP points3D.bin file.

    Format:
        num_points3D (uint64)
        for each point3D:
            point3D_id (uint64)
            xyz (3 x float64: X, Y, Z)
            rgb (3 x uint8: R, G, B)
            error (float64: mean reprojection error in px)
            track_length (uint64)
            for each observation in track:
                image_id (int32)
                point2D_idx (int32)

    Args:
        path: Path to points3D.bin.

    Returns:
        Dict mapping point3D_id to Point3D object.
    """
    points3D: Dict[int, Point3D] = {}
    with open(path, "rb") as fid:
        num_points3D = struct.unpack("<Q", fid.read(8))[0]
        for _ in range(num_points3D):
            point3D_id = struct.unpack("<Q", fid.read(8))[0]
            xyz = np.array(struct.unpack("<3d", fid.read(24)), dtype=np.float64)
            rgb = np.array(struct.unpack("<3B", fid.read(3)), dtype=np.uint8)
            error = struct.unpack("<d", fid.read(8))[0]
            track_length = struct.unpack("<Q", fid.read(8))[0]

            if track_length > 0:
                raw_track = fid.read(8 * track_length)
                track_arr = np.frombuffer(raw_track, dtype=[("image_id", "<i4"), ("point2D_idx", "<i4")])
                image_ids = track_arr["image_id"]
                point2D_idxs = track_arr["point2D_idx"]
            else:
                image_ids = np.empty((0,), dtype=np.int32)
                point2D_idxs = np.empty((0,), dtype=np.int32)

            points3D[point3D_id] = Point3D(
                id=point3D_id,
                xyz=xyz,
                rgb=rgb,
                error=error,
                image_ids=image_ids,
                point2D_idxs=point2D_idxs,
            )
    return points3D


def read_colmap_reconstruction(model_dir: Union[str, Path]) -> COLMAPReconstruction:
    """Load a complete COLMAP sparse reconstruction directory containing .bin files.

    Args:
        model_dir: Directory containing cameras.bin, images.bin, and points3D.bin.

    Returns:
        COLMAPReconstruction instance.
    """
    model_path = Path(model_dir)
    cameras_path = model_path / "cameras.bin"
    images_path = model_path / "images.bin"
    points3D_path = model_path / "points3D.bin"

    if not cameras_path.is_file():
        raise FileNotFoundError(f"Missing {cameras_path}")
    if not images_path.is_file():
        raise FileNotFoundError(f"Missing {images_path}")
    if not points3D_path.is_file():
        raise FileNotFoundError(f"Missing {points3D_path}")

    cameras = read_cameras_binary(cameras_path)
    images = read_images_binary(images_path)
    points3D = read_points3D_binary(points3D_path)

    return COLMAPReconstruction(cameras=cameras, images=images, points3D=points3D)
