
"""Extend camera alignment evaluation to 100 images."""

from pathlib import Path
import shutil

import pandas as pd

import evaluate_vggt_image_count_alignment as base

ROOT = Path(__file__).resolve().parent.parent

PREVIOUS = ROOT / "outputs/vggt_image_count_alignment"

OUTPUT = ROOT / "outputs/vggt_image_count_alignment_100"

COUNTS = [5, 10, 20, 30, 50, 75, 100]

assert not OUTPUT.exists(), OUTPUT

previous = pd.read_csv(
    PREVIOUS / "image_count_alignment_metrics.csv"
)

assert previous["image_count"].tolist() == COUNTS[:-1]

assert (previous["status"] == "evaluated").all()

reference = base.read_colmap_reconstruction(
    base.REFERENCE
)

assert len(reference.images) == 100

base.OUTPUT = OUTPUT
base.COUNTS = COUNTS

print("===== CPU100 CAMERA ALIGNMENT =====")

row = base.evaluate(100, reference)

assert row["matched_cameras"] == 100

assert row["status"] == "evaluated"

assert set(previous.columns) == set(row)

for n in COUNTS[:-1]:

    shutil.copytree(
        PREVIOUS / f"cpu{n}",
        OUTPUT / f"cpu{n}"
    )

df = pd.concat(
    [previous, pd.DataFrame([row])],
    ignore_index=True
)

assert df["image_count"].tolist() == COUNTS

df.to_csv(
    OUTPUT / "image_count_alignment_metrics.csv",
    index=False
)

base.plot_metric(
    df,
    "inlier_ratio",
    "RANSAC inlier ratio",
    "inlier_ratio.png"
)

base.plot_metric(
    df,
    "position_rmse_all",
    "Camera position RMSE (COLMAP units)",
    "position_rmse.png"
)

base.plot_metric(
    df,
    "rotation_rmse_all_deg",
    "Camera rotation RMSE (degrees)",
    "rotation_rmse.png"
)

print("\n===== CPU100 ALIGNMENT RESULTS =====")

for key, value in row.items():
    print(key, ":", value)

print("\n===== ALL SEVEN CONFIGURATIONS =====")

print(df[[
    "image_count",
    "matched_cameras",
    "inliers",
    "inlier_ratio",
    "position_rmse_all",
    "rotation_rmse_all_deg",
    "validation_passed"
]].to_string(index=False))

print("\nIMAGE COUNT ALIGNMENT: 7/7 EVALUATED")
print("Saved:", OUTPUT)

if not row["validation_passed"]:
    raise SystemExit(
        "CPU100 ALIGNMENT VALIDATION FAILED: REVIEW BEFORE FUSION"
    )

print("CPU100 ALIGNMENT VALIDATION: PASSED")
