"""Camera-correspondence Sim(3) alignment between COLMAP and VGGT coordinate systems."""

from src.alignment.sim3 import (
    Sim3Transform,
    umeyama_sim3,
    ransac_umeyama_sim3,
    so3_geodesic_distance,
)
from src.alignment.matcher import (
    AlignmentResult,
    align_colmap_vggt,
)
from src.alignment.validator import (
    AlignmentValidationReport,
    CameraCenterMetrics,
    DiagnosticCheck,
    RotationMetrics,
    ValidationCriteria,
    validate_alignment,
    validate_colmap_vggt,
)

__all__ = [
    "Sim3Transform",
    "umeyama_sim3",
    "ransac_umeyama_sim3",
    "so3_geodesic_distance",
    "AlignmentResult",
    "align_colmap_vggt",
    "ValidationCriteria",
    "AlignmentValidationReport",
    "CameraCenterMetrics",
    "RotationMetrics",
    "DiagnosticCheck",
    "validate_alignment",
    "validate_colmap_vggt",
]

