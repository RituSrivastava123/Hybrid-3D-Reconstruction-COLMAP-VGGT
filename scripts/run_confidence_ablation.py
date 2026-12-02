import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.alignment.sim3 import Sim3Transform
from src.colmap.bin_reader import read_colmap_reconstruction
from src.data.sampler import ImageManifest
from src.vggt.adapter import VGGTExportAdapter
from src.fusion.point_cloud import PointCloud
from src.fusion.fusion_v1 import fuse_point_clouds_v1
from src.fusion.confidence import analyze_confidence

real_dir = ROOT / "outputs/vggt_gerrard_hall_30_real"
output_dir = ROOT / "outputs/confidence_ablation_stride4"

alignment = json.loads(
    (real_dir / "alignment_result.json").read_text()
)

params = alignment["transform"]

transform = Sim3Transform(
    scale=params["scale"],
    rotation=np.asarray(params["rotation"]),
    translation=np.asarray(params["translation"]),
)

manifest = ImageManifest.from_json(
    real_dir / "manifest.json"
)

colmap = read_colmap_reconstruction(
    ROOT / "outputs/colmap_prototype_100pct/sparse/0"
)

vggt = VGGTExportAdapter.adapt_file(
    real_dir / "vggt_output_real.npz",
    manifest=manifest
)

colmap_pcd = PointCloud.from_colmap(colmap)

vggt_pcd = PointCloud.from_vggt(
    vggt,
    subsample_stride=4
)

output_dir.mkdir(parents=True, exist_ok=False)

results = []

for percentile in [25, 50, 75, 90]:

    print(f"\n===== FUSION V1 P{percentile} =====", flush=True)

    start = time.perf_counter()

    fused, report = fuse_point_clouds_v1(
        colmap_pcd=colmap_pcd,
        vggt_pcd=vggt_pcd,
        transform=transform,
        voxel_size=0.04,
        confidence_percentile=percentile,
        spatial_gap_threshold=0.08,
        strategy="adaptive_gap_fill",
        support_confidence_multiplier=1.25
    )

    cutoff = report.confidence_cutoff_used

    base_retained = int(
        np.sum(vggt_pcd.confidences >= cutoff)
    )

    vggt_only = fused.confidences[
        fused.source_ids == 1
    ]

    result = report.to_dict()

    result["percentile"] = percentile
    result["base_confidence_retained"] = base_retained

    result["base_confidence_pruned"] = (
        vggt_pcd.num_points - base_retained
    )

    result["additional_adaptive_rejections"] = (
        base_retained - report.vggt_retained_after_conf
    )

    result["vggt_only_fused_confidence"] = (
        analyze_confidence(vggt_only).to_dict()
    )

    result["runtime_seconds"] = (
        time.perf_counter() - start
    )

    result["spatial_stride"] = 4
    result["support_confidence_multiplier"] = 1.25

    fused.save_ply(
        output_dir / f"fusion_v1_p{percentile}.ply"
    )

    np.savez_compressed(
        output_dir / f"fusion_v1_p{percentile}_attributes.npz",
        points=fused.points,
        confidences=fused.confidences,
        source_ids=fused.source_ids
    )

    (output_dir / f"report_p{percentile}.json").write_text(
        json.dumps(result, indent=2)
    )

    results.append(result)

    print("Confidence cutoff:", cutoff)
    print("Base retained:", base_retained)
    print("After adaptive selection:", report.vggt_retained_after_conf)
    print("Final fused points:", fused.num_points)
    print("Runtime:", result["runtime_seconds"])

(output_dir / "ablation_summary.json").write_text(
    json.dumps(results, indent=2)
)

print("\nCONFIDENCE ABLATION: COMPLETED")
