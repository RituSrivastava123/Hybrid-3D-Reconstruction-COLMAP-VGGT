"""Unified command-line interface for the Hybrid 3D Reconstruction pipeline.

Connects the repository's tested components across dataset preparation, COLMAP
sparse inspection/execution, VGGT export validation/inference, Sim(3) camera
alignment, confidence-guided RGB fusion, Screened Poisson surface meshing,
point-supported refinement, connected-component cleaning, reference-consistency
evaluation, and 3D visualization.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import open3d as o3d

from src.alignment.validator import validate_colmap_vggt
from src.colmap.bin_reader import read_colmap_reconstruction
from src.colmap.colmap_runner import run_colmap_sparse
from src.config import PipelineConfig, load_pipeline_config
from src.data.dataset import ImageDataset
from src.data.sampler import ImageManifest, SubsetSampler
from src.evaluation.geometry import evaluate_mesh_geometry, evaluate_point_cloud_geometry
from src.fusion.pipeline import run_fusion_pipeline
from src.fusion.point_cloud import PointCloud
from src.meshing.poisson import (
    reconstruct_poisson_mesh,
    refine_and_clean_mesh,
    remove_statistical_outliers,
    transfer_rgb_to_mesh,
)
from src.vggt.adapter import VGGTExportAdapter
from src.vggt.base import run_vggt_inference
from src.vggt.loader import save_vggt_output

logger = logging.getLogger(__name__)


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def _load_optional_manifest(path: Optional[str]) -> Optional[ImageManifest]:
    if not path:
        return None
    return ImageManifest.from_json(path)


def _cmd_prepare_data(args: argparse.Namespace) -> int:
    dataset = ImageDataset(args.image_dir, scene_id=args.scene_id)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.pilot:
        manifests = SubsetSampler.generate_pilot_manifests(
            dataset=dataset,
            percentages=tuple(args.percentages),
            seeds=tuple(args.seeds),
            output_dir=out_dir,
        )
        summary = {
            k: {
                "selected_image_count": m.selected_image_count,
                "percentage": m.percentage,
                "seed": m.seed,
            }
            for k, m in manifests.items()
        }
        print(json.dumps({"scene_id": dataset.scene_id, "manifests": summary}, indent=2))
        return 0

    manifest = SubsetSampler.sample_subset(
        dataset=dataset,
        percentage=args.percentage,
        seed=args.seed,
    )
    tag = "100pct" if args.percentage == 100.0 else f"{int(args.percentage)}pct_seed{args.seed}"
    out_file = out_dir / f"{tag}_manifest.json"
    manifest.to_json(out_file)
    print(json.dumps({"manifest_path": str(out_file), **manifest.to_dict()}, indent=2))
    return 0


def _cmd_colmap(args: argparse.Namespace) -> int:
    if args.inspect:
        recon = read_colmap_reconstruction(args.inspect)
        print(json.dumps(recon.summary(), indent=2))
        return 0

    if not args.manifest or not args.output_dir:
        raise ValueError("Either --inspect or both --manifest and --output-dir are required.")

    manifest = ImageManifest.from_json(args.manifest)
    result = run_colmap_sparse(
        manifest=manifest,
        output_dir=args.output_dir,
        colmap_executable=args.colmap_bin,
        camera_model=args.camera_model,
        single_camera=not args.per_image_camera,
        use_gpu=args.use_gpu,
        existing_database_path=args.existing_db,
    )
    summary_path = Path(args.output_dir) / "colmap_run_summary.json"
    result.save_summary_json(summary_path)
    print(json.dumps(result.to_dict(), indent=2))
    return 0


def _cmd_vggt(args: argparse.Namespace) -> int:
    manifest = _load_optional_manifest(args.manifest)
    if args.inspect:
        vggt_res = VGGTExportAdapter.adapt_file(args.inspect, manifest=manifest)
        summary = vggt_res.summary()
        summary["has_rgb"] = vggt_res.has_rgb
        print(json.dumps(summary, indent=2))
        return 0

    if args.run:
        if not args.output_path:
            raise ValueError("--output-path is required with --run.")
        if manifest is not None:
            image_paths = manifest.get_image_paths()
        elif args.image_dir:
            image_paths = ImageDataset(args.image_dir).image_paths
        else:
            raise ValueError("Provide either --manifest or --image-dir for --run.")

        vggt_res = run_vggt_inference(
            image_paths=image_paths,
            device=args.device,
            model_name_or_path=args.model_name,
            dtype=args.dtype,
        )
        saved_path = save_vggt_output(vggt_res, args.output_path)
        print(json.dumps({"saved_path": str(saved_path), **vggt_res.summary()}, indent=2))
        return 0

    raise ValueError("Specify either --inspect <file> or --run.")


def _cmd_align(args: argparse.Namespace) -> int:
    colmap_recon = read_colmap_reconstruction(args.colmap_dir)
    manifest = _load_optional_manifest(args.manifest)
    vggt_result = VGGTExportAdapter.adapt_file(args.vggt_export, manifest=manifest)

    align_res, report = validate_colmap_vggt(
        colmap_recon=colmap_recon,
        vggt_result=vggt_result,
        inlier_threshold=args.inlier_threshold,
        max_iterations=args.max_iterations,
        random_seed=args.seed,
        vggt_camera_convention=args.convention,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    align_res.save_json(out_dir / "alignment_result.json")
    report.save_json(out_dir / "validation_report.json")
    (out_dir / "alignment_summary.txt").write_text(report.format_text_summary(), encoding="utf-8")
    print(report.format_text_summary())
    return 0


def _cmd_fuse(args: argparse.Namespace) -> int:
    manifest = _load_optional_manifest(args.manifest)
    _, _, artifacts = run_fusion_pipeline(
        colmap_source=args.colmap_dir,
        vggt_source=args.vggt_export,
        output_dir=args.output_dir,
        manifest=manifest,
        voxel_size=args.voxel_size,
        confidence_percentile=args.confidence_percentile,
        spatial_gap_threshold=args.gap_threshold,
        estimate_normals=not args.skip_normals,
        vggt_subsample_stride=args.stride,
    )
    payload = {
        "colmap_pcd": str(artifacts.colmap_pcd_path),
        "vggt_pcd": str(artifacts.vggt_pcd_path),
        "fused_v0_pcd": str(artifacts.fused_v0_pcd_path),
        "fused_v1_pcd": str(artifacts.fused_v1_pcd_path),
        "fusion_v0_report": str(artifacts.fusion_v0_report_path),
        "fusion_v1_report": str(artifacts.fusion_v1_report_path),
        "alignment_result": str(artifacts.alignment_result_path) if artifacts.alignment_result_path else None,
    }
    print(json.dumps(payload, indent=2))
    return 0


def _run_meshing_stage(
    pcd: o3d.geometry.PointCloud,
    output_dir: Path,
    outlier_nb_neighbors: int,
    outlier_std_ratio: float,
    poisson_depth: int,
    poisson_scale: float,
    poisson_linear_fit: bool,
    poisson_threads: int,
    density_trim_quantile: float,
    crop_to_bbox: bool,
    normal_radius: float,
    normal_max_nn: int,
    normal_orientation_k: int,
    point_support_threshold: Optional[float],
    min_component_triangles: int,
    skip_outlier_removal: bool = False,
) -> Dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    orig_points = np.asarray(pcd.points, dtype=np.float64).copy()

    outlier_report = None
    if skip_outlier_removal:
        work_pcd = pcd
    else:
        work_pcd, _, outlier_report = remove_statistical_outliers(
            pcd,
            nb_neighbors=outlier_nb_neighbors,
            std_ratio=outlier_std_ratio,
        )
        o3d.io.write_point_cloud(str(output_dir / "cleaned_point_cloud.ply"), work_pcd)

    raw_mesh, poisson_report = reconstruct_poisson_mesh(
        work_pcd,
        depth=poisson_depth,
        scale=poisson_scale,
        linear_fit=poisson_linear_fit,
        n_threads=poisson_threads,
        density_trim_quantile=density_trim_quantile,
        crop_to_bbox=crop_to_bbox,
        normal_radius=normal_radius,
        normal_max_nn=normal_max_nn,
        normal_orientation_k=normal_orientation_k,
    )
    raw_mesh_path = output_dir / "poisson_mesh.ply"
    o3d.io.write_triangle_mesh(str(raw_mesh_path), raw_mesh)
    poisson_report.save_json(output_dir / "poisson_report.json")

    support_pts = np.asarray(work_pcd.points, dtype=np.float64) if point_support_threshold is not None else orig_points
    refined_mesh, refine_report = refine_and_clean_mesh(
        raw_mesh,
        support_points=support_pts,
        point_support_threshold=point_support_threshold,
        min_component_triangles=min_component_triangles,
    )
    final_mesh_path = output_dir / "final_refined_mesh.ply"
    o3d.io.write_triangle_mesh(str(final_mesh_path), refined_mesh)
    refine_report.save_json(output_dir / "refinement_report.json")

    return {
        "outlier_removal": outlier_report.to_dict() if outlier_report else None,
        "poisson": poisson_report.to_dict(),
        "refinement": refine_report.to_dict(),
        "poisson_mesh_path": str(raw_mesh_path),
        "final_mesh_path": str(final_mesh_path),
    }


def _cmd_mesh(args: argparse.Namespace) -> int:
    pcd = o3d.io.read_point_cloud(str(args.input_ply))
    if len(pcd.points) == 0:
        raise ValueError(f"Point cloud is empty or unreadable: {args.input_ply}")

    result = _run_meshing_stage(
        pcd=pcd,
        output_dir=Path(args.output_dir),
        outlier_nb_neighbors=args.outlier_neighbors,
        outlier_std_ratio=args.outlier_std_ratio,
        poisson_depth=args.depth,
        poisson_scale=args.scale,
        poisson_linear_fit=args.linear_fit,
        poisson_threads=args.threads,
        density_trim_quantile=args.density_trim_quantile,
        crop_to_bbox=args.crop_to_bbox,
        normal_radius=args.normal_radius,
        normal_max_nn=args.normal_max_nn,
        normal_orientation_k=args.normal_orientation_k,
        point_support_threshold=None if args.no_support_refinement else args.support_threshold,
        min_component_triangles=args.min_component_triangles,
        skip_outlier_removal=args.skip_outlier_removal,
    )

    if args.transfer_rgb_from:
        color_pcd = o3d.io.read_point_cloud(str(args.transfer_rgb_from))
        final_mesh = o3d.io.read_triangle_mesh(result["final_mesh_path"])
        colored = transfer_rgb_to_mesh(
            final_mesh,
            points=np.asarray(color_pcd.points),
            colors=np.asarray(color_pcd.colors),
        )
        colored_path = Path(args.output_dir) / "final_refined_rgb_mesh.ply"
        o3d.io.write_triangle_mesh(str(colored_path), colored)
        result["colored_mesh_path"] = str(colored_path)

    print(json.dumps(result, indent=2))
    return 0


def _load_points_from_source(path_str: str) -> np.ndarray:
    p = Path(path_str)
    if p.is_dir():
        recon = read_colmap_reconstruction(p)
        return recon.get_xyz()
    cloud = o3d.io.read_point_cloud(str(p))
    if len(cloud.points) == 0:
        raise ValueError(f"No points loaded from {p}")
    return np.asarray(cloud.points, dtype=np.float64)


def _cmd_evaluate(args: argparse.Namespace) -> int:
    ref_points = _load_points_from_source(args.reference)
    target_path = Path(args.target)

    mesh = o3d.io.read_triangle_mesh(str(target_path))
    if len(mesh.triangles) > 0:
        input_pts = _load_points_from_source(args.input_cloud) if args.input_cloud else None
        heldout_pts = _load_points_from_source(args.heldout) if args.heldout else None
        report = evaluate_mesh_geometry(
            mesh=mesh,
            reference_points=ref_points,
            model_name=args.model_name or target_path.stem,
            input_points=input_pts,
            heldout_points=heldout_pts,
            sample_count=args.samples,
            seed=args.seed,
            thresholds=args.thresholds,
            support_threshold=args.support_threshold,
        )
        payload = report.to_dict()
        if args.output_json:
            report.save_json(args.output_json)
    else:
        pts = _load_points_from_source(str(target_path))
        payload = {
            "model_name": args.model_name or target_path.stem,
            "independent_ground_truth": False,
            "distance_units": "COLMAP coordinate units",
            "evaluation_type": "reference_consistency_proxy",
            **evaluate_point_cloud_geometry(pts, ref_points, thresholds=args.thresholds),
        }
        if args.output_json:
            out = Path(args.output_json)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(json.dumps(payload, indent=2))
    return 0


def _cmd_run_pipeline(args: argparse.Namespace) -> int:
    cfg = load_pipeline_config(args.config) if args.config else PipelineConfig()

    colmap_dir = args.colmap_dir or cfg.paths.colmap_sparse_dir
    vggt_export = args.vggt_export or cfg.paths.vggt_export_path
    manifest_path = args.manifest or cfg.paths.manifest_path
    output_dir = Path(args.output_dir or cfg.paths.output_dir)

    if not colmap_dir or not vggt_export:
        raise ValueError("Both colmap_dir and vggt_export are required (via CLI flags or YAML config).")

    manifest = _load_optional_manifest(manifest_path)
    fusion_dir = output_dir / "fusion"
    mesh_dir = output_dir / "meshing"

    _, fused_v1_pcd, fusion_artifacts = run_fusion_pipeline(
        colmap_source=colmap_dir,
        vggt_source=vggt_export,
        output_dir=fusion_dir,
        manifest=manifest,
        voxel_size=args.voxel_size if args.voxel_size is not None else cfg.fusion.voxel_size,
        confidence_percentile=(
            args.confidence_percentile
            if args.confidence_percentile is not None
            else (cfg.fusion.confidence_percentile or 75.0)
        ),
        spatial_gap_threshold=(
            args.gap_threshold if args.gap_threshold is not None else cfg.fusion.spatial_gap_threshold
        ),
        estimate_normals=True,
        vggt_subsample_stride=args.stride if args.stride is not None else cfg.fusion.subsample_stride,
    )

    meshing_summary = _run_meshing_stage(
        pcd=fused_v1_pcd.to_open3d(),
        output_dir=mesh_dir,
        outlier_nb_neighbors=cfg.meshing.outlier_nb_neighbors,
        outlier_std_ratio=cfg.meshing.outlier_std_ratio,
        poisson_depth=args.depth if args.depth is not None else cfg.meshing.poisson_depth,
        poisson_scale=cfg.meshing.poisson_scale,
        poisson_linear_fit=cfg.meshing.poisson_linear_fit,
        poisson_threads=cfg.meshing.poisson_threads,
        density_trim_quantile=cfg.meshing.density_trim_quantile,
        crop_to_bbox=cfg.meshing.crop_to_bbox,
        normal_radius=cfg.meshing.normal_radius,
        normal_max_nn=cfg.meshing.normal_max_nn,
        normal_orientation_k=cfg.meshing.normal_orientation_k,
        point_support_threshold=(
            args.support_threshold
            if args.support_threshold is not None
            else cfg.meshing.point_support_threshold
        ),
        min_component_triangles=cfg.meshing.min_component_triangles,
    )

    colmap_recon = read_colmap_reconstruction(colmap_dir)
    final_mesh = o3d.io.read_triangle_mesh(meshing_summary["final_mesh_path"])
    eval_report = evaluate_mesh_geometry(
        mesh=final_mesh,
        reference_points=colmap_recon.get_xyz(),
        model_name=cfg.model_name,
        input_points=fused_v1_pcd.points,
        sample_count=args.eval_samples if args.eval_samples is not None else cfg.evaluation.sample_count,
        seed=cfg.evaluation.seed,
        thresholds=cfg.evaluation.thresholds,
        support_threshold=cfg.evaluation.support_threshold,
    )
    eval_path = output_dir / "evaluation_report.json"
    eval_report.save_json(eval_path)

    summary = {
        "fusion": {
            "fused_v1_ply": str(fusion_artifacts.fused_v1_pcd_path),
            "fusion_v1_report": str(fusion_artifacts.fusion_v1_report_path),
            "alignment_result": str(fusion_artifacts.alignment_result_path) if fusion_artifacts.alignment_result_path else None,
        },
        "meshing": meshing_summary,
        "evaluation_report_path": str(eval_path),
        "evaluation": eval_report.to_dict(),
    }
    (output_dir / "pipeline_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_visualize(args: argparse.Namespace) -> int:
    path = Path(args.ply_path)
    if not path.is_file():
        raise FileNotFoundError(f"Geometry file not found: {path}")

    mesh = o3d.io.read_triangle_mesh(str(path))
    is_mesh = len(mesh.triangles) > 0
    if is_mesh:
        mesh.compute_vertex_normals()
        _, counts, _ = mesh.cluster_connected_triangles()
        info = {
            "type": "triangle_mesh",
            "path": str(path),
            "vertices": len(mesh.vertices),
            "triangles": len(mesh.triangles),
            "has_vertex_colors": bool(mesh.has_vertex_colors()),
            "watertight": bool(mesh.is_watertight()),
            "connected_components": len(counts),
            "surface_area": float(mesh.get_surface_area()),
        }
        geom = [mesh]
    else:
        pcd = PointCloud.load_ply(path)
        b_min, b_max = pcd.bounding_box
        info = {
            "type": "point_cloud",
            "path": str(path),
            "points": pcd.num_points,
            "has_colors": pcd.has_colors,
            "has_normals": pcd.has_normals,
            "bbox_min": b_min.tolist(),
            "bbox_max": b_max.tolist(),
        }
        geom = [pcd.to_open3d()]

    print(json.dumps(info, indent=2))
    if not args.headless:
        o3d.visualization.draw_geometries(
            geom,
            window_name=args.window_name or f"Hybrid 3D Viewer - {path.name}",
            width=1400,
            height=900,
            mesh_show_back_face=True,
        )
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    demo_app = Path(__file__).resolve().parent.parent / "demo" / "app.py"
    if not demo_app.is_file():
        raise FileNotFoundError(f"Demo app not found at {demo_app}")

    cmd = [sys.executable, "-m", "streamlit", "run", str(demo_app)]
    if args.port:
        cmd.extend(["--server.port", str(args.port)])
    try:
        return subprocess.call(cmd)
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Streamlit is not available. Install demo dependencies with: pip install streamlit plotly"
        ) from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hybrid3d",
        description="Unified CLI for Confidence-Guided Hybrid 3D Reconstruction (COLMAP + VGGT).",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable verbose debug logging.")
    sub = parser.add_subparsers(dest="command", required=True)

    # prepare-data
    p_data = sub.add_parser("prepare-data", help="Discover RGB images and generate deterministic ImageManifest files.")
    p_data.add_argument("--image-dir", required=True, help="Directory of input RGB images.")
    p_data.add_argument("--output-dir", required=True, help="Directory to write manifest JSON files.")
    p_data.add_argument("--scene-id", default=None, help="Optional scene/dataset identifier.")
    p_data.add_argument("--percentage", type=float, default=100.0, help="Subset percentage in (0, 100].")
    p_data.add_argument("--seed", type=int, default=42, help="Random seed for <100%% subset sampling.")
    p_data.add_argument("--pilot", action="store_true", help="Generate full pilot manifest suite.")
    p_data.add_argument("--percentages", type=float, nargs="+", default=[100.0, 50.0, 25.0])
    p_data.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024])
    p_data.set_defaults(func=_cmd_prepare_data)

    # colmap
    p_colmap = sub.add_parser("colmap", help="Inspect a COLMAP sparse model or run COLMAP SfM.")
    p_colmap.add_argument("--inspect", default=None, help="Path to existing COLMAP sparse binary dir (e.g. sparse/0).")
    p_colmap.add_argument("--manifest", default=None, help="Path to ImageManifest JSON for running COLMAP.")
    p_colmap.add_argument("--output-dir", default=None, help="Output directory for COLMAP reconstruction.")
    p_colmap.add_argument("--colmap-bin", default=None, help="Path to COLMAP executable (defaults to PATH/env).")
    p_colmap.add_argument("--camera-model", default="SIMPLE_RADIAL")
    p_colmap.add_argument("--per-image-camera", action="store_true", help="Disable shared single camera assumption.")
    p_colmap.add_argument("--use-gpu", action="store_true", help="Enable GPU in COLMAP feature extraction/matching/BA.")
    p_colmap.add_argument("--existing-db", default=None, help="Optional precomputed COLMAP database.db.")
    p_colmap.set_defaults(func=_cmd_colmap)

    # vggt
    p_vggt = sub.add_parser("vggt", help="Validate precomputed VGGT exports or run VGGT inference.")
    p_vggt.add_argument("--inspect", default=None, help="Path to precomputed .npz or .pt VGGT export.")
    p_vggt.add_argument("--run", action="store_true", help="Run VGGT forward inference (requires official vggt package).")
    p_vggt.add_argument("--manifest", default=None, help="Optional ImageManifest JSON.")
    p_vggt.add_argument("--image-dir", default=None, help="Image directory when running inference without manifest.")
    p_vggt.add_argument("--output-path", default=None, help="Destination .npz or .pt path for --run.")
    p_vggt.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p_vggt.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    p_vggt.add_argument("--model-name", default="facebook/VGGT-1B")
    p_vggt.set_defaults(func=_cmd_vggt)

    # align
    p_align = sub.add_parser("align", help="Estimate and validate camera-correspondence Sim(3) alignment.")
    p_align.add_argument("--colmap-dir", required=True, help="Path to COLMAP sparse binary directory.")
    p_align.add_argument("--vggt-export", required=True, help="Path to VGGT .npz or .pt export.")
    p_align.add_argument("--output-dir", required=True, help="Directory to write alignment and validation reports.")
    p_align.add_argument("--manifest", default=None, help="Optional ImageManifest JSON.")
    p_align.add_argument("--inlier-threshold", type=float, default=0.1)
    p_align.add_argument("--max-iterations", type=int, default=1000)
    p_align.add_argument("--seed", type=int, default=42)
    p_align.add_argument("--convention", default="w2c", choices=["w2c", "c2w"])
    p_align.set_defaults(func=_cmd_align)

    # fuse
    p_fuse = sub.add_parser("fuse", help="Run Fusion V0 and confidence-guided Fusion V1.")
    p_fuse.add_argument("--colmap-dir", required=True, help="Path to COLMAP sparse binary directory.")
    p_fuse.add_argument("--vggt-export", required=True, help="Path to VGGT .npz or .pt export.")
    p_fuse.add_argument("--output-dir", required=True, help="Directory to save fused point clouds and JSON reports.")
    p_fuse.add_argument("--manifest", default=None, help="Optional ImageManifest JSON.")
    p_fuse.add_argument("--voxel-size", type=float, default=0.04)
    p_fuse.add_argument("--confidence-percentile", type=float, default=75.0)
    p_fuse.add_argument("--gap-threshold", type=float, default=0.08)
    p_fuse.add_argument("--stride", type=int, default=4)
    p_fuse.add_argument("--skip-normals", action="store_true")
    p_fuse.set_defaults(func=_cmd_fuse)

    # mesh
    p_mesh = sub.add_parser("mesh", help="Outlier removal, Screened Poisson meshing, refinement, and cleaning.")
    p_mesh.add_argument("--input-ply", required=True, help="Input fused RGB point cloud (.ply).")
    p_mesh.add_argument("--output-dir", required=True, help="Output directory for meshes and reports.")
    p_mesh.add_argument("--outlier-neighbors", type=int, default=20)
    p_mesh.add_argument("--outlier-std-ratio", type=float, default=1.5)
    p_mesh.add_argument("--skip-outlier-removal", action="store_true")
    p_mesh.add_argument("--depth", type=int, default=8)
    p_mesh.add_argument("--scale", type=float, default=1.1)
    p_mesh.add_argument("--linear-fit", action="store_true")
    p_mesh.add_argument("--threads", type=int, default=4)
    p_mesh.add_argument("--density-trim-quantile", type=float, default=0.01)
    p_mesh.add_argument("--crop-to-bbox", action="store_true")
    p_mesh.add_argument("--normal-radius", type=float, default=0.10)
    p_mesh.add_argument("--normal-max-nn", type=int, default=30)
    p_mesh.add_argument("--normal-orientation-k", type=int, default=30)
    p_mesh.add_argument("--support-threshold", type=float, default=0.08)
    p_mesh.add_argument("--no-support-refinement", action="store_true")
    p_mesh.add_argument("--min-component-triangles", type=int, default=50)
    p_mesh.add_argument("--transfer-rgb-from", default=None, help="Optional PLY point cloud for RGB color transfer.")
    p_mesh.set_defaults(func=_cmd_mesh)

    # evaluate
    p_eval = sub.add_parser("evaluate", help="Run reference-consistency geometric evaluation.")
    p_eval.add_argument("--target", required=True, help="Reconstructed mesh or point cloud (.ply).")
    p_eval.add_argument("--reference", required=True, help="Reference PLY point cloud or COLMAP sparse dir.")
    p_eval.add_argument("--input-cloud", default=None, help="Optional input point cloud for support/coverage.")
    p_eval.add_argument("--heldout", default=None, help="Optional held-out reference points PLY.")
    p_eval.add_argument("--model-name", default=None)
    p_eval.add_argument("--samples", type=int, default=100000)
    p_eval.add_argument("--seed", type=int, default=42)
    p_eval.add_argument("--support-threshold", type=float, default=0.08)
    p_eval.add_argument("--thresholds", type=float, nargs="+", default=[0.04, 0.08, 0.10, 0.20])
    p_eval.add_argument("--output-json", default=None)
    p_eval.set_defaults(func=_cmd_evaluate)

    # run-pipeline
    p_run = sub.add_parser("run-pipeline", help="Run end-to-end alignment, fusion, Poisson meshing, refinement, and evaluation.")
    p_run.add_argument("--config", default=None, help="Optional YAML pipeline config (e.g., configs/hybrid_cpu50.yaml).")
    p_run.add_argument("--colmap-dir", default=None, help="Path to COLMAP sparse binary directory.")
    p_run.add_argument("--vggt-export", default=None, help="Path to precomputed VGGT .npz or .pt file.")
    p_run.add_argument("--manifest", default=None, help="Optional ImageManifest JSON.")
    p_run.add_argument("--output-dir", default=None, help="Output directory for pipeline artifacts.")
    p_run.add_argument("--voxel-size", type=float, default=None)
    p_run.add_argument("--confidence-percentile", type=float, default=None)
    p_run.add_argument("--gap-threshold", type=float, default=None)
    p_run.add_argument("--stride", type=int, default=None)
    p_run.add_argument("--depth", type=int, default=None)
    p_run.add_argument("--support-threshold", type=float, default=None)
    p_run.add_argument("--eval-samples", type=int, default=None)
    p_run.set_defaults(func=_cmd_run_pipeline)

    # visualize
    p_vis = sub.add_parser("visualize", help="Inspect or interactively view a PLY mesh or point cloud.")
    p_vis.add_argument("ply_path", help="Path to .ply mesh or point cloud.")
    p_vis.add_argument("--headless", action="store_true", help="Print geometry summary without opening GUI window.")
    p_vis.add_argument("--window-name", default=None)
    p_vis.set_defaults(func=_cmd_visualize)

    # demo
    p_demo = sub.add_parser("demo", help="Launch the lightweight interactive Streamlit demonstration app.")
    p_demo.add_argument("--port", type=int, default=None)
    p_demo.set_defaults(func=_cmd_demo)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
