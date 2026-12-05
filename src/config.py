"""Configuration loader for reproducible hybrid 3D reconstruction runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml


@dataclass
class PathsConfig:
    """Configurable filesystem paths for pipeline inputs and outputs."""

    image_dir: Optional[str] = None
    colmap_sparse_dir: Optional[str] = None
    vggt_export_path: Optional[str] = None
    manifest_path: Optional[str] = None
    output_dir: str = "outputs/pipeline_run"
    colmap_executable: Optional[str] = None


@dataclass
class AlignmentConfig:
    """Sim(3) camera-correspondence alignment settings."""

    inlier_threshold: float = 0.1
    max_iterations: int = 1000
    random_seed: Optional[int] = 42
    camera_convention: str = "w2c"


@dataclass
class FusionConfig:
    """Confidence-guided adaptive point-cloud fusion settings."""

    strategy: str = "adaptive_gap_fill"
    voxel_size: float = 0.04
    confidence_percentile: Optional[float] = 75.0
    confidence_threshold: Optional[float] = None
    spatial_gap_threshold: float = 0.08
    support_confidence_multiplier: float = 1.25
    subsample_stride: Optional[int] = 4


@dataclass
class MeshingConfig:
    """Outlier filtering, Screened Poisson, and point-supported refinement settings."""

    outlier_nb_neighbors: int = 20
    outlier_std_ratio: float = 1.5
    normal_radius: float = 0.10
    normal_max_nn: int = 30
    normal_orientation_k: int = 30
    poisson_depth: int = 8
    poisson_scale: float = 1.1
    poisson_linear_fit: bool = False
    poisson_threads: int = 4
    density_trim_quantile: float = 0.01
    crop_to_bbox: bool = False
    point_support_threshold: Optional[float] = 0.08
    min_component_triangles: int = 50


@dataclass
class EvaluationConfig:
    """Reference-consistency geometric evaluation settings."""

    sample_count: int = 100000
    seed: int = 42
    support_threshold: float = 0.08
    thresholds: List[float] = field(default_factory=lambda: [0.04, 0.08, 0.10, 0.20])


@dataclass
class PipelineConfig:
    """Top-level configuration container for the hybrid 3D reconstruction pipeline."""

    project_name: str = "RGB-Based 3D Reconstruction and Mesh Generation for Indoor Environments"
    model_name: str = "CPU50 Hybrid D08"
    paths: PathsConfig = field(default_factory=PathsConfig)
    alignment: AlignmentConfig = field(default_factory=AlignmentConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    meshing: MeshingConfig = field(default_factory=MeshingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    raw: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "project_name": self.project_name,
            "model_name": self.model_name,
            "paths": asdict(self.paths),
            "alignment": asdict(self.alignment),
            "fusion": asdict(self.fusion),
            "meshing": asdict(self.meshing),
            "evaluation": asdict(self.evaluation),
        }


def load_pipeline_config(config_path: Union[str, Path]) -> PipelineConfig:
    """Load a YAML pipeline configuration into a typed ``PipelineConfig`` object."""
    path = Path(config_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(data).__name__}")

    proj = data.get("project", {}) or {}
    paths_raw = data.get("paths", {}) or {}
    vggt_raw = data.get("vggt", {}) or {}
    align_raw = data.get("alignment", {}) or {}
    fusion_raw = data.get("fusion", {}) or {}
    mesh_raw = data.get("meshing", {}) or {}
    eval_raw = data.get("evaluation", {}) or {}

    paths_cfg = PathsConfig(
        image_dir=paths_raw.get("image_dir"),
        colmap_sparse_dir=paths_raw.get("colmap_sparse_dir"),
        vggt_export_path=paths_raw.get("vggt_export_path"),
        manifest_path=paths_raw.get("manifest_path"),
        output_dir=str(paths_raw.get("output_dir", "outputs/pipeline_run")),
        colmap_executable=paths_raw.get("colmap_executable"),
    )

    alignment_cfg = AlignmentConfig(
        inlier_threshold=float(align_raw.get("inlier_threshold", 0.1)),
        max_iterations=int(align_raw.get("max_iterations", 1000)),
        random_seed=align_raw.get("random_seed", 42),
        camera_convention=str(align_raw.get("camera_convention", "w2c")),
    )

    stride_val = fusion_raw.get("subsample_stride", vggt_raw.get("subsample_stride", 4))
    fusion_cfg = FusionConfig(
        strategy=str(fusion_raw.get("strategy", "adaptive_gap_fill")),
        voxel_size=float(fusion_raw.get("voxel_size", 0.04)),
        confidence_percentile=(
            float(fusion_raw["confidence_percentile"])
            if fusion_raw.get("confidence_percentile") is not None
            else (75.0 if fusion_raw.get("confidence_threshold") is None else None)
        ),
        confidence_threshold=(
            float(fusion_raw["confidence_threshold"])
            if fusion_raw.get("confidence_threshold") is not None
            else None
        ),
        spatial_gap_threshold=float(fusion_raw.get("spatial_gap_threshold", 0.08)),
        support_confidence_multiplier=float(fusion_raw.get("support_confidence_multiplier", 1.25)),
        subsample_stride=int(stride_val) if stride_val is not None else None,
    )

    support_thresh = mesh_raw.get("point_support_threshold", 0.08)
    meshing_cfg = MeshingConfig(
        outlier_nb_neighbors=int(mesh_raw.get("outlier_nb_neighbors", 20)),
        outlier_std_ratio=float(mesh_raw.get("outlier_std_ratio", 1.5)),
        normal_radius=float(mesh_raw.get("normal_radius", 0.10)),
        normal_max_nn=int(mesh_raw.get("normal_max_nn", 30)),
        normal_orientation_k=int(mesh_raw.get("normal_orientation_k", 30)),
        poisson_depth=int(mesh_raw.get("poisson_depth", 8)),
        poisson_scale=float(mesh_raw.get("poisson_scale", 1.1)),
        poisson_linear_fit=bool(mesh_raw.get("poisson_linear_fit", False)),
        poisson_threads=int(mesh_raw.get("poisson_threads", 4)),
        density_trim_quantile=float(mesh_raw.get("density_trim_quantile", 0.01)),
        crop_to_bbox=bool(mesh_raw.get("crop_to_bbox", False)),
        point_support_threshold=float(support_thresh) if support_thresh is not None else None,
        min_component_triangles=int(mesh_raw.get("min_component_triangles", 50)),
    )

    thresholds_raw = eval_raw.get("thresholds", [0.04, 0.08, 0.10, 0.20])
    # configs/pilot.yaml uses evaluation.metrics (list of metric names), not numeric thresholds
    if thresholds_raw and not isinstance(thresholds_raw[0], (int, float)):
        thresholds_raw = [0.04, 0.08, 0.10, 0.20]

    eval_cfg = EvaluationConfig(
        sample_count=int(eval_raw.get("sample_count", 100000)),
        seed=int(eval_raw.get("seed", 42)),
        support_threshold=float(eval_raw.get("support_threshold", 0.08)),
        thresholds=[float(t) for t in thresholds_raw],
    )

    return PipelineConfig(
        project_name=str(proj.get("name", PipelineConfig.project_name)),
        model_name=str(proj.get("model_name", PipelineConfig.model_name)),
        paths=paths_cfg,
        alignment=alignment_cfg,
        fusion=fusion_cfg,
        meshing=meshing_cfg,
        evaluation=eval_cfg,
        raw=data,
    )
