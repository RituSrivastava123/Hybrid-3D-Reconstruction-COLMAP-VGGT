"""Command-line script to execute Point Cloud Fusion (V0 and V1) on the prototype dataset.

Consumes:
- COLMAP sparse reconstruction (data/gerrard-hall_small/colmap/sparse/0)
- VGGT prediction package (outputs/vggt_gerrard_hall_30/vggt_output_gerrard_hall_30.npz)
- ImageManifest (outputs/vggt_gerrard_hall_30/manifest.json)

Outputs:
- baseline_colmap.ply
- baseline_vggt_aligned.ply
- fused_v0_spatial_union.ply
- fused_v1_confidence_guided.ply
- fusion_v0_report.json
- fusion_v1_report.json
"""

import argparse
from pathlib import Path
import sys

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.data.sampler import ImageManifest
from src.fusion.pipeline import run_fusion_pipeline


def main():
    default_export = repo_root / "outputs" / "vggt_gerrard_hall_30" / "vggt_output_gerrard_hall_30.npz"
    default_manifest = repo_root / "outputs" / "vggt_gerrard_hall_30" / "manifest.json"
    default_colmap = repo_root / "data" / "gerrard-hall_small" / "colmap" / "sparse" / "0"
    default_out = repo_root / "outputs" / "fusion_prototype"

    parser = argparse.ArgumentParser(description="Run Point Cloud Fusion V0 and V1.")
    parser.add_argument("--export", type=Path, default=default_export, help="Path to VGGT export .npz")
    parser.add_argument("--manifest", type=Path, default=default_manifest, help="Path to ImageManifest JSON")
    parser.add_argument("--colmap_dir", type=Path, default=default_colmap, help="Path to COLMAP sparse directory")
    parser.add_argument("--output_dir", type=Path, default=default_out, help="Output directory for fused point clouds")
    parser.add_argument("--voxel_size", type=float, default=0.04, help="Voxel grid size in COLMAP units")
    parser.add_argument("--conf_percentile", type=float, default=25.0, help="Confidence cutoff percentile for VGGT")
    parser.add_argument("--gap_thresh", type=float, default=0.08, help="Spatial gap threshold in COLMAP units")
    args = parser.parse_args()

    print("============================================================")
    print("  POINT CLOUD FUSION (V0 & V1) EXECUTION")
    print("============================================================")
    print(f"  COLMAP Model:       {args.colmap_dir}")
    print(f"  VGGT Package:       {args.export}")
    print(f"  Manifest:           {args.manifest}")
    print(f"  Output Directory:   {args.output_dir}")
    print(f"  Voxel Size:         {args.voxel_size}")
    print(f"  Conf Percentile:    {args.conf_percentile}%")
    print(f"  Spatial Gap Thresh: {args.gap_thresh}")

    manifest = ImageManifest.from_json(args.manifest) if args.manifest.is_file() else None

    fused_v0, fused_v1, artifacts = run_fusion_pipeline(
        colmap_source=args.colmap_dir,
        vggt_source=args.export,
        output_dir=args.output_dir,
        manifest=manifest,
        voxel_size=args.voxel_size,
        confidence_percentile=args.conf_percentile,
        spatial_gap_threshold=args.gap_thresh,
        estimate_normals=True,
    )

    print("\n  ARTIFACTS GENERATED:")
    print(f"    [1] COLMAP Baseline PLY:        {artifacts.colmap_pcd_path.name}")
    print(f"    [2] Aligned VGGT Baseline PLY:  {artifacts.vggt_pcd_path.name}")
    print(f"    [3] Fused V0 Point Cloud PLY:   {artifacts.fused_v0_pcd_path.name} ({fused_v0.num_points} points)")
    print(f"    [4] Fused V1 Point Cloud PLY:   {artifacts.fused_v1_pcd_path.name} ({fused_v1.num_points} points)")
    print(f"    [5] Fusion V0 Report JSON:      {artifacts.fusion_v0_report_path.name}")
    print(f"    [6] Fusion V1 Report JSON:      {artifacts.fusion_v1_report_path.name}")
    print("============================================================")
    print("  FUSION EXECUTION COMPLETED SUCCESSFULLY.")
    print("============================================================")


if __name__ == "__main__":
    main()
