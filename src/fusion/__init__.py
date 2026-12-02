"""Point Cloud Fusion module for classical (COLMAP) and learned (VGGT) geometry."""

from src.fusion.confidence import (
    ConfidenceDistribution,
    ConfidenceFilteringReport,
    analyze_confidence,
    filter_point_cloud_by_confidence,
)
from src.fusion.fusion_v0 import FusionV0Report, fuse_point_clouds_v0
from src.fusion.fusion_v1 import FusionV1Report, fuse_point_clouds_v1
from src.fusion.pipeline import PipelineArtifacts, run_fusion_pipeline
from src.fusion.point_cloud import PointCloud

__all__ = [
    "PointCloud",
    "ConfidenceDistribution",
    "ConfidenceFilteringReport",
    "analyze_confidence",
    "filter_point_cloud_by_confidence",
    "FusionV0Report",
    "fuse_point_clouds_v0",
    "FusionV1Report",
    "fuse_point_clouds_v1",
    "PipelineArtifacts",
    "run_fusion_pipeline",
]
