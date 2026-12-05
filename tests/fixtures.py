"""Synthetic fixture helpers for unit tests (explicitly non-empirical)."""

from __future__ import annotations

from pathlib import Path
import struct
from typing import Dict, List, Tuple

import numpy as np

from src.colmap.bin_reader import (
    COLMAPReconstruction,
    Camera,
    Image,
    Point3D,
    rotmat2qvec,
)
from src.vggt.base import VGGTResult


def write_synthetic_colmap_sparse_dir(
    sparse_dir: Path,
    num_images: int = 8,
    num_points: int = 120,
    seed: int = 42,
) -> Tuple[Path, COLMAPReconstruction]:
    """Write valid binary COLMAP files (`cameras.bin`, `images.bin`, `points3D.bin`)."""
    sparse_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(seed)

    # 1. cameras.bin: 1 SIMPLE_RADIAL camera (model_id=2, 4 params: f, cx, cy, k)
    cam_params = np.array([1000.0, 320.0, 240.0, 0.01], dtype=np.float64)
    with open(sparse_dir / "cameras.bin", "wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<iiQQ", 1, 2, 640, 480))
        f.write(struct.pack("<4d", *cam_params))

    cameras: Dict[int, Camera] = {
        1: Camera(
            id=1,
            model_id=2,
            model_name="SIMPLE_RADIAL",
            width=640,
            height=480,
            params=cam_params,
        )
    }

    # 2. points3D.bin: synthetic cube/room surface points
    pts_xyz = rng.uniform(-1.5, 1.5, size=(num_points, 3)).astype(np.float64)
    pts_rgb = rng.randint(40, 220, size=(num_points, 3), dtype=np.uint8)
    points3D: Dict[int, Point3D] = {}

    with open(sparse_dir / "points3D.bin", "wb") as f:
        f.write(struct.pack("<Q", num_points))
        for pid in range(1, num_points + 1):
            xyz = pts_xyz[pid - 1]
            rgb = pts_rgb[pid - 1]
            err = 0.8
            img_ids = np.array([1, 2, 3], dtype=np.int32)
            p2d_idxs = np.array([0, 0, 0], dtype=np.uint64)
            f.write(struct.pack("<Q", pid))
            f.write(struct.pack("<3d", *xyz))
            f.write(struct.pack("<3B", int(rgb[0]), int(rgb[1]), int(rgb[2])))
            f.write(struct.pack("<d", err))
            f.write(struct.pack("<Q", len(img_ids)))
            for iid, p2idx in zip(img_ids, p2d_idxs):
                f.write(struct.pack("<ii", int(iid), int(p2idx)))
            points3D[pid] = Point3D(
                id=pid,
                xyz=xyz,
                rgb=rgb,
                error=err,
                image_ids=img_ids,
                point2D_idxs=np.array([0, 0, 0], dtype=np.int32),
            )

    # 3. images.bin: cameras arranged in a 3D ring looking roughly inward
    images: Dict[int, Image] = {}
    with open(sparse_dir / "images.bin", "wb") as f:
        f.write(struct.pack("<Q", num_images))
        for i in range(num_images):
            angle = 2.0 * np.pi * i / num_images
            R = np.array([
                [np.cos(angle), -np.sin(angle), 0.0],
                [np.sin(angle), np.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ], dtype=np.float64)
            center = np.array([3.0 * np.cos(angle), 3.0 * np.sin(angle), 0.3 * (i % 3 - 1)], dtype=np.float64)
            tvec = -R @ center
            qvec = rotmat2qvec(R)
            img_id = i + 1
            name = f"IMG_{1000 + i:04d}.JPG"
            f.write(struct.pack("<idddddddi", img_id, *qvec, *tvec, 1))
            f.write(name.encode("utf-8") + b"\x00")
            f.write(struct.pack("<Q", 1))
            f.write(struct.pack("<ddq", 100.0, 120.0, 1))
            images[img_id] = Image(
                id=img_id,
                qvec=qvec,
                tvec=tvec,
                camera_id=1,
                name=name,
                xys=np.array([[100.0, 120.0]], dtype=np.float64),
                point3D_ids=np.array([1], dtype=np.int64),
            )

    return sparse_dir, COLMAPReconstruction(cameras=cameras, images=images, points3D=points3D)


def make_synthetic_vggt_matching_colmap(
    colmap_recon: COLMAPReconstruction,
    scale: float = 1.8,
    seed: int = 42,
    height: int = 8,
    width: int = 8,
) -> VGGTResult:
    """Create a synthetic VGGTResult aligned via a known Sim(3) transform to a COLMAP model."""
    rng = np.random.RandomState(seed)
    theta = 0.25
    R_true = np.array([
        [np.cos(theta), -np.sin(theta), 0.0],
        [np.sin(theta), np.cos(theta), 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    t_true = np.array([0.5, -0.4, 0.8], dtype=np.float64)

    names = sorted(img.name for img in colmap_recon.images.values())
    by_name = {img.name: img for img in colmap_recon.images.values()}
    S = len(names)
    pred_cameras = np.zeros((S, 3, 4), dtype=np.float32)

    for i, name in enumerate(names):
        c_colmap = by_name[name].center
        c_vggt = (R_true.T @ (c_colmap - t_true)) / scale
        R_vggt_c2w = R_true.T @ by_name[name].R.T
        R_vggt_w2c = R_vggt_c2w.T
        t_vggt_w2c = -R_vggt_w2c @ c_vggt
        pred_cameras[i, :3, :3] = R_vggt_w2c
        pred_cameras[i, :3, 3] = t_vggt_w2c

    # Transform synthetic points back into VGGT native frame
    colmap_pts = colmap_recon.get_xyz()
    vggt_flat = (colmap_pts - t_true) @ R_true / scale
    repeats = int(np.ceil((S * height * width) / len(vggt_flat)))
    tiled = np.tile(vggt_flat, (repeats, 1))[: S * height * width]
    world_points = tiled.reshape(S, height, width, 3).astype(np.float32)
    world_points_conf = rng.uniform(1.0, 10.0, size=(S, height, width)).astype(np.float32)
    rgb = rng.randint(50, 230, size=(S, height, width, 3), dtype=np.uint8)

    return VGGTResult(
        image_filenames=names,
        pred_cameras=pred_cameras,
        world_points=world_points,
        world_points_conf=world_points_conf,
        rgb=rgb,
    )
