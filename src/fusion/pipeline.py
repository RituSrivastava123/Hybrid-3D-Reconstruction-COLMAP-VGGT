"""End-to-end point cloud fusion pipeline orchestrator.

Coordinates:
1. Ingesting reference COLMAP model and VGGT prediction package.
2. Estimating or applying mutual camera Sim(3) alignment.
3. Generating COLMAP-only baseline point cloud.
4. Generating VGGT-only (aligned) baseline point cloud.
5. Executing Fusion V0 (spatial union + voxel deduplication).
6. Executing Fusion V1 (confidence-guided spatial selection and gap filling).
7. Normal estimation for downstream Poisson meshing.
8. Saving point cloud PLY artifacts and JSON diagnostic reports.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np

from src.alignment.matcher import AlignmentResult, align_colmap_vggt
from src.alignment.sim3 import Sim3Transform
from src.colmap.bin_reader import COLMAPReconstruction, read_colmap_reconstruction
from src.data.sampler import ImageManifest
from src.fusion.confidence import ConfidenceDistribution, analyze_confidence
from src.fusion.fusion_v0 import FusionV0Report, fuse_point_clouds_v0
from src.fusion.fusion_v1 import FusionV1Report, fuse_point_clouds_v1
from src.fusion.point_cloud import PointCloud
from src.vggt.adapter import VGGTExportAdapter
from src.vggt.base import VGGTResult


@dataclass
class PipelineArtifacts:
    """Paths to all generated point clouds and diagnostic reports."""

    colmap_pcd_path: Path
    vggt_pcd_path: Path
    fused_v0_pcd_path: Path
    fused_v1_pcd_path: Path
    fusion_v0_report_path: Path
    fusion_v1_report_path: Path
    alignment_result_path: Optional[Path] = None


def run_fusion_pipeline(
    colmap_source: Union[str, Path, COLMAPReconstruction],
    vggt_source: Union[str, Path, VGGTResult],
    output_dir: Union[str, Path],
    manifest: Optional[ImageManifest] = None,
    sim3_transform: Optional[Sim3Transform] = None,
    voxel_size: float = 0.05,
    confidence_percentile: float = 30.0,
    spatial_gap_threshold: float = 0.10,
    estimate_normals: bool = True,
    vggt_subsample_stride: Optional[int] = None,
) -> Tuple[PointCloud, PointCloud, PipelineArtifacts]:
    """Execute end-to-end 3-way reconstruction preparation (COLMAP, VGGT, Fusion).

    Args:
        colmap_source: COLMAP sparse dir path or COLMAPReconstruction instance.
        vggt_source: VGGT export path (.npz) or VGGTResult instance.
        output_dir: Directory where PLYs and JSON reports are saved.
        manifest: Optional ImageManifest to enforce strict sequence alignment.
        sim3_transform: Optional precomputed Sim(3) transform; if None, estimated via mutual cameras.
        voxel_size: Voxel grid size in COLMAP units.
        confidence_percentile: Cutoff percentile for Fusion V1 (e.g. 30 drops lowest 30%).
        spatial_gap_threshold: Distance d_gap defining a surface gap missed by COLMAP.
        estimate_normals: If True, computes consistent surface normals for downstream meshing.
        vggt_subsample_stride: Optional spatial subsampling stride for large VGGT dense maps.

    Returns:
        Tuple of (fused_v0_pcd, fused_v1_pcd, artifacts).
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Ingest COLMAP
    if isinstance(colmap_source, (str, Path)):
        colmap_recon = read_colmap_reconstruction(colmap_source)
    else:
        colmap_recon = colmap_source

    colmap_pcd = PointCloud.from_colmap(colmap_recon)

    # 2. Ingest VGGT
    if isinstance(vggt_source, (str, Path)):
        vggt_result = VGGTExportAdapter.adapt_file(vggt_source, manifest=manifest)
    else:
        vggt_result = vggt_source
        if manifest is not None:
            VGGTExportAdapter.validate_manifest_alignment(manifest, vggt_result.image_filenames)

    vggt_pcd = PointCloud.from_vggt(vggt_result, subsample_stride=vggt_subsample_stride)

    # 3. Establish Sim(3) alignment if not explicitly provided
    align_json_path = None
    if sim3_transform is None:
        alignment_res: AlignmentResult = align_colmap_vggt(
            colmap_recon=colmap_recon,
            vggt_result=vggt_result,
            inlier_threshold=0.1,
            random_seed=42,
            vggt_camera_convention="w2c",
        )
        sim3_transform = alignment_res.transform
        align_json_path = out_path / "alignment_result.json"
        alignment_res.save_json(align_json_path)

    # 4. Generate Aligned VGGT baseline
    vggt_aligned_pcd = vggt_pcd.transform(sim3_transform)

    # 5. Execute Fusion V0 (Spatial Union + Voxel Deduplication)
    fused_v0_pcd, report_v0 = fuse_point_clouds_v0(
        colmap_pcd=colmap_pcd,
        vggt_pcd=vggt_pcd,
        transform=sim3_transform,
        voxel_size=voxel_size,
        priority="colmap",
    )

    # 6. Execute Fusion V1 (Confidence-Guided Selection + Gap Filling)
    fused_v1_pcd, report_v1 = fuse_point_clouds_v1(
        colmap_pcd=colmap_pcd,
        vggt_pcd=vggt_pcd,
        transform=sim3_transform,
        voxel_size=voxel_size,
        confidence_percentile=confidence_percentile,
        spatial_gap_threshold=spatial_gap_threshold,
        strategy="adaptive_gap_fill",
    )

    # 7. Surface Normal Estimation (Required for Screened Poisson Meshing)
    if estimate_normals:
        colmap_pcd.estimate_normals(search_radius=voxel_size * 2.5)
        vggt_aligned_pcd.estimate_normals(search_radius=voxel_size * 2.5)
        fused_v0_pcd.estimate_normals(search_radius=voxel_size * 2.5)
        fused_v1_pcd.estimate_normals(search_radius=voxel_size * 2.5)

    # 8. Save artifacts
    colmap_ply = out_path / "baseline_colmap.ply"
    vggt_ply = out_path / "baseline_vggt_aligned.ply"
    v0_ply = out_path / "fused_v0_spatial_union.ply"
    v1_ply = out_path / "fused_v1_confidence_guided.ply"

    colmap_pcd.save_ply(colmap_ply)
    vggt_aligned_pcd.save_ply(vggt_ply)
    fused_v0_pcd.save_ply(v0_ply)
    fused_v1_pcd.save_ply(v1_ply)

    v0_json = out_path / "fusion_v0_report.json"
    v1_json = out_path / "fusion_v1_report.json"
    report_v0.save_json(v0_json)
    report_v1.save_json(v1_json)

    artifacts = PipelineArtifacts(
        colmap_pcd_path=colmap_ply,
        vggt_pcd_path=vggt_ply,
        fused_v0_pcd_path=v0_ply,
        fused_v1_pcd_path=v1_ply,
        fusion_v0_report_path=v0_json,
        fusion_v1_report_path=v1_json,
        alignment_result_path=align_json_path,
    )

    return fused_v0_pcd, fused_v1_pcd, artifacts
