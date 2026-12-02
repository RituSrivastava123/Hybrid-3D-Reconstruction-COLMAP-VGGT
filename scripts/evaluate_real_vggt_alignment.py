"""Evaluation script for real VGGT inference export and COLMAP-VGGT Sim(3) alignment.

Consumes the real VGGT export package (`vggt_output_gerrard_hall_30.npz`),
validates against the experiment manifest, matches cameras with the 30-image
COLMAP prototype reconstruction, performs Sim(3) alignment, and runs Task 6A
validation diagnostics.
"""

import argparse
import json
from pathlib import Path
import sys

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import numpy as np

from src.alignment.matcher import align_colmap_vggt
from src.alignment.validator import validate_alignment
from src.colmap.bin_reader import read_colmap_reconstruction
from src.data.sampler import ImageManifest
from src.vggt.adapter import VGGTExportAdapter


def run_evaluation(
    export_path: Path,
    manifest_path: Path,
    sparse_colmap_dir: Path,
    output_dir: Path,
    inlier_threshold: float = 0.1,
    random_seed: int = 42,
) -> None:
    print("============================================================")
    print("  REAL VGGT INFERENCE & COLMAP-VGGT ALIGNMENT EVALUATION")
    print("============================================================")

    if not export_path.is_file():
        raise FileNotFoundError(
            f"VGGT export package not found at: {export_path}\n"
            "Please run the GPU inference script on Google Colab or university workstation\n"
            f"and place the resulting .npz file at: {export_path}"
        )

    if not manifest_path.is_file():
        raise FileNotFoundError(f"ImageManifest not found at: {manifest_path}")

    if not sparse_colmap_dir.is_dir():
        raise FileNotFoundError(f"COLMAP sparse model directory not found at: {sparse_colmap_dir}")

    # 1. Load manifest
    print(f"  Loading ImageManifest: {manifest_path.name}...")
    manifest = ImageManifest.from_json(manifest_path)
    print(f"    Manifest views:     {manifest.selected_image_count}")
    print(f"    Dataset identifier: {manifest.dataset_id}")

    # 2. Ingest through Task 6B VGGTExportAdapter
    print(f"\n  Ingesting and adapting VGGT export: {export_path.name}...")
    vggt_result = VGGTExportAdapter.adapt_file(export_path, manifest=manifest)
    print("    Adapter validation: SUCCESS (all 30 views strictly match manifest ordering).")
    print(f"    Camera poses shape: {vggt_result.pred_cameras.shape} (OpenCV w2c)")
    print(f"    World points shape: {vggt_result.world_points.shape}")
    print(f"    Raw conf range:     [{np.min(vggt_result.world_points_conf):.2f}, {np.max(vggt_result.world_points_conf):.2f}]")

    # 3. Load reference COLMAP reconstruction
    print(f"\n  Loading reference COLMAP model: {sparse_colmap_dir}...")
    colmap_recon = read_colmap_reconstruction(sparse_colmap_dir)
    print(f"    COLMAP registered:  {len(colmap_recon.images)} cameras")

    # 4. Perform camera-correspondence Sim(3) alignment
    print("\n  Estimating 7-DoF Sim(3) alignment via RANSAC Umeyama...")
    alignment_res = align_colmap_vggt(
        colmap_recon=colmap_recon,
        vggt_result=vggt_result,
        inlier_threshold=inlier_threshold,
        random_seed=random_seed,
        vggt_camera_convention="w2c",
    )
    print(f"    Mutual cameras:     {alignment_res.num_correspondences}")
    print(f"    RANSAC inliers:     {alignment_res.num_inliers} ({alignment_res.inlier_ratio * 100:.1f}%)")
    print(f"    RANSAC outliers:    {alignment_res.num_outliers}")
    print(f"    Recovered Scale:    {alignment_res.transform.scale:.6f}")
    print(f"    Translation norm:   {float(np.linalg.norm(alignment_res.transform.translation)):.4f}")

    # 5. Execute Task 6A Alignment Validation
    print("\n  Running Task 6A Alignment Validation Gate...")
    report = validate_alignment(alignment_res)

    # 6. Save artifacts
    output_dir.mkdir(parents=True, exist_ok=True)
    align_json = output_dir / "alignment_result.json"
    val_json = output_dir / "validation_report.json"
    summary_txt = output_dir / "summary.txt"

    alignment_res.save_json(align_json)
    report.save_json(val_json)

    formatted_summary = report.format_text_summary()
    with open(summary_txt, "w", encoding="utf-8") as f:
        f.write(formatted_summary)

    print(f"    Saved alignment JSON:  {align_json.name}")
    print(f"    Saved validation JSON: {val_json.name}")
    print(f"    Saved summary text:    {summary_txt.name}")

    print("\n" + formatted_summary)


def main():
    repo_root = Path(__file__).resolve().parent.parent
    default_export = repo_root / "outputs" / "vggt_gerrard_hall_30" / "vggt_output_gerrard_hall_30.npz"
    default_manifest = repo_root / "outputs" / "vggt_gerrard_hall_30" / "manifest.json"
    default_colmap = repo_root / "data" / "gerrard-hall_small" / "colmap" / "sparse" / "0"
    default_out = repo_root / "outputs" / "vggt_gerrard_hall_30"

    parser = argparse.ArgumentParser(description="Evaluate real VGGT inference and COLMAP alignment.")
    parser.add_argument("--export", type=Path, default=default_export, help="Path to VGGT export .npz")
    parser.add_argument("--manifest", type=Path, default=default_manifest, help="Path to ImageManifest JSON")
    parser.add_argument("--colmap_dir", type=Path, default=default_colmap, help="Path to COLMAP sparse directory")
    parser.add_argument("--output_dir", type=Path, default=default_out, help="Output directory")
    parser.add_argument("--threshold", type=float, default=0.1, help="RANSAC inlier threshold in COLMAP units")
    args = parser.parse_args()

    run_evaluation(
        export_path=args.export,
        manifest_path=args.manifest,
        sparse_colmap_dir=args.colmap_dir,
        output_dir=args.output_dir,
        inlier_threshold=args.threshold,
    )


if __name__ == "__main__":
    main()
