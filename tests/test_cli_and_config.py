"""Unit and integration tests for pipeline configuration, unified CLI, and bug fixes."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import open3d as o3d
import pytest

from src.cli import main as cli_main
from src.colmap.colmap_runner import resolve_colmap_executable
from src.config import load_pipeline_config
from src.vggt.adapter import VGGTExportAdapter
from src.vggt.base import run_vggt_inference
from src.vggt.loader import load_vggt_output
from tests.fixtures import make_synthetic_vggt_matching_colmap, write_synthetic_colmap_sparse_dir


def test_load_pipeline_configs():
    repo_root = Path(__file__).resolve().parent.parent
    cfg_cpu50 = load_pipeline_config(repo_root / "configs" / "hybrid_cpu50.yaml")
    assert cfg_cpu50.model_name == "CPU50 Hybrid D08"
    assert cfg_cpu50.fusion.voxel_size == pytest.approx(0.04)
    assert cfg_cpu50.fusion.confidence_percentile == pytest.approx(75.0)
    assert cfg_cpu50.meshing.poisson_depth == 8
    assert cfg_cpu50.meshing.point_support_threshold == pytest.approx(0.08)

    cfg_pilot = load_pipeline_config(repo_root / "configs" / "pilot.yaml")
    assert "Indoor Environments" in cfg_pilot.project_name


def test_resolve_colmap_executable_from_env_and_explicit(tmp_path, monkeypatch):
    fake_bin = tmp_path / "colmap"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    assert resolve_colmap_executable(fake_bin) == fake_bin.resolve()

    monkeypatch.setenv("COLMAP_EXECUTABLE", str(fake_bin))
    assert resolve_colmap_executable(None) == fake_bin.resolve()

    with pytest.raises(FileNotFoundError):
        resolve_colmap_executable(tmp_path / "does_not_exist")


def test_vggt_depth_map_benchmark_alias_and_dtype_validation(tmp_path):
    """Verify loader and adapter handle HPC CPU benchmark keys (`depth_map` with shape (S, H, W, 1))."""
    npz_path = tmp_path / "cpu_benchmark_format.npz"
    np.savez_compressed(
        npz_path,
        pred_cameras=np.eye(4, dtype=np.float32)[None, :3, :],
        world_points=np.ones((1, 4, 4, 3), dtype=np.float32),
        world_points_conf=np.full((1, 4, 4), 2.5, dtype=np.float32),
        image_filenames=np.array(["IMG_0001.JPG"]),
        depth_map=np.ones((1, 4, 4, 1), dtype=np.float32) * 3.0,
        rgb=np.full((1, 4, 4, 3), 128, dtype=np.uint8),
    )

    loaded = load_vggt_output(npz_path)
    assert loaded.depth_maps is not None
    assert loaded.depth_maps.shape == (1, 4, 4)

    adapted = VGGTExportAdapter.adapt_file(npz_path)
    assert adapted.depth_maps is not None
    assert adapted.depth_maps.shape == (1, 4, 4)

    with pytest.raises(ValueError, match="Unsupported dtype"):
        run_vggt_inference([], device="cpu", dtype="int8")


def test_cli_end_to_end_synthetic_workflow(tmp_path, capsys):
    # 1. prepare-data
    img_dir = tmp_path / "scene" / "images"
    img_dir.mkdir(parents=True)
    for i in range(8):
        (img_dir / f"IMG_{1000 + i:04d}.JPG").write_bytes(b"img")

    manifest_dir = tmp_path / "manifests"
    assert cli_main([
        "prepare-data",
        "--image-dir", str(img_dir),
        "--output-dir", str(manifest_dir),
        "--percentage", "50",
        "--seed", "42",
    ]) == 0
    manifest_file = manifest_dir / "50pct_seed42_manifest.json"
    assert manifest_file.is_file()

    # 2. Synthetic COLMAP + VGGT export
    sparse_dir, colmap_recon = write_synthetic_colmap_sparse_dir(
        tmp_path / "colmap" / "sparse" / "0",
        num_images=8,
        num_points=400,
    )
    vggt_res = make_synthetic_vggt_matching_colmap(colmap_recon, scale=1.5, height=8, width=8)
    vggt_npz = tmp_path / "vggt_export.npz"
    from src.vggt.loader import save_vggt_output
    save_vggt_output(vggt_res, vggt_npz)

    # 3. colmap --inspect and vggt --inspect
    assert cli_main(["colmap", "--inspect", str(sparse_dir)]) == 0
    assert cli_main(["vggt", "--inspect", str(vggt_npz)]) == 0

    # 4. align
    align_dir = tmp_path / "align_out"
    assert cli_main([
        "align",
        "--colmap-dir", str(sparse_dir),
        "--vggt-export", str(vggt_npz),
        "--output-dir", str(align_dir),
        "--inlier-threshold", "0.05",
    ]) == 0
    assert (align_dir / "validation_report.json").is_file()

    # 5. fuse
    fuse_dir = tmp_path / "fuse_out"
    assert cli_main([
        "fuse",
        "--colmap-dir", str(sparse_dir),
        "--vggt-export", str(vggt_npz),
        "--output-dir", str(fuse_dir),
        "--stride", "1",
        "--voxel-size", "0.1",
        "--confidence-percentile", "25",
    ]) == 0
    assert (fuse_dir / "fused_v1_confidence_guided.ply").is_file()

    # 6. mesh + evaluate + visualize --headless on a dense synthetic sphere PLY
    rng = np.random.RandomState(42)
    pts = rng.normal(size=(600, 3))
    pts = pts / np.linalg.norm(pts, axis=1, keepdims=True)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(np.clip((pts + 1.0) / 2.0, 0.0, 1.0))
    sphere_ply = tmp_path / "sphere.ply"
    o3d.io.write_point_cloud(str(sphere_ply), pcd)

    mesh_dir = tmp_path / "mesh_out"
    assert cli_main([
        "mesh",
        "--input-ply", str(sphere_ply),
        "--output-dir", str(mesh_dir),
        "--depth", "5",
        "--normal-radius", "0.4",
        "--normal-orientation-k", "20",
        "--support-threshold", "0.25",
        "--min-component-triangles", "10",
    ]) == 0
    final_mesh_ply = mesh_dir / "final_refined_mesh.ply"
    assert final_mesh_ply.is_file()

    eval_json = tmp_path / "eval_out.json"
    assert cli_main([
        "evaluate",
        "--target", str(final_mesh_ply),
        "--reference", str(sphere_ply),
        "--samples", "2000",
        "--output-json", str(eval_json),
    ]) == 0
    eval_data = json.loads(eval_json.read_text(encoding="utf-8"))
    assert eval_data["independent_ground_truth"] is False

    assert cli_main(["visualize", str(final_mesh_ply), "--headless"]) == 0
    capsys.readouterr()
