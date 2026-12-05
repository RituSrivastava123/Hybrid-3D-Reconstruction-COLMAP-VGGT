"""Surface meshing, outlier filtering, refinement, and RGB color transfer."""

from src.meshing.poisson import (
    MeshRefinementReport,
    OutlierRemovalReport,
    PoissonReconstructionReport,
    clean_mesh_components,
    clean_triangle_mesh,
    reconstruct_poisson_mesh,
    refine_and_clean_mesh,
    refine_mesh_point_support,
    remove_statistical_outliers,
    transfer_rgb_to_mesh,
)

__all__ = [
    "OutlierRemovalReport",
    "PoissonReconstructionReport",
    "MeshRefinementReport",
    "clean_triangle_mesh",
    "remove_statistical_outliers",
    "reconstruct_poisson_mesh",
    "refine_mesh_point_support",
    "clean_mesh_components",
    "refine_and_clean_mesh",
    "transfer_rgb_to_mesh",
]
