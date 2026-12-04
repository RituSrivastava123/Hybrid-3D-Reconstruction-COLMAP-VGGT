
"""Memory-efficient VGGT image-count camera alignment evaluation."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.colmap.bin_reader import read_colmap_reconstruction
from src.alignment.matcher import align_colmap_vggt
from src.alignment.validator import validate_alignment


SOURCE = ROOT / "outputs/vggt_cpu_experiments/test_scenes"

OUTPUT = ROOT / "outputs/vggt_image_count_alignment"

REFERENCE = ROOT / "data/gerrard-hall/sparse_bin"

COUNTS = [5, 10, 20, 30, 50, 75]

THRESHOLD = 0.1
SEED = 42


class CameraOnlyResult:
    """Camera-only interface for the existing alignment matcher."""

    def __init__(self, names, cameras):
        self.image_filenames = list(names)
        self.pred_cameras = np.asarray(
            cameras, dtype=np.float64
        )

    def get_camera_poses(self):
        return {
            name: self.pred_cameras[i]
            for i, name in enumerate(
                self.image_filenames
            )
        }

    def get_camera_centers(self, convention="w2c"):
        if convention != "w2c":
            raise ValueError("Expected w2c convention")

        return {
            name: -pose[:3, :3].T @ pose[:3, 3]
            for name, pose in
            self.get_camera_poses().items()
        }


def load_cameras(n):
    scene = (
        "gerrard_hall_50_real"
        if n == 50
        else f"gerrard_hall_cpu{n}"
    )

    folder = SOURCE / scene

    manifest = json.loads(
        (folder / "manifest.json").read_text(
            encoding="utf-8-sig"
        )
    )

    names = manifest["selected_image_filenames"]

    assert len(names) == n
    assert len(set(names)) == n

    with np.load(
        folder / "vggt_output_real.npz",
        allow_pickle=False
    ) as data:

        cameras = data["pred_cameras"]
        filenames = data["image_filenames"].tolist()

        assert filenames == names
        assert cameras.shape == (n, 3, 4)
        assert np.isfinite(cameras).all()

        assert data["camera_convention"].item() == "w2c"
        assert data["seed"].item() == SEED

    for camera in cameras:
        rotation = camera[:3, :3].astype(np.float64)

        assert abs(
            np.linalg.det(rotation) - 1
        ) <= 1e-2

        assert np.linalg.norm(
            rotation @ rotation.T - np.eye(3)
        ) <= 1e-2

    return CameraOnlyResult(names, cameras)


def rmse(values):
    values = np.asarray(values, dtype=np.float64)

    if values.size == 0:
        return np.nan

    return float(np.sqrt(np.mean(values ** 2)))


def mean(values):
    return float(np.mean(values)) if len(values) else np.nan


def evaluate(n, reference):
    result = load_cameras(n)

    alignment = align_colmap_vggt(
        colmap_recon=reference,
        vggt_result=result,
        inlier_threshold=THRESHOLD,
        max_iterations=1000,
        random_seed=SEED,
        vggt_camera_convention="w2c",
    )

    assert alignment.num_correspondences == n

    report = validate_alignment(alignment)

    matched = alignment.matched_image_names
    inliers = alignment.inlier_image_names

    all_position = [
        alignment.post_alignment_position_errors[name]
        for name in matched
    ]

    inlier_position = [
        alignment.post_alignment_position_errors[name]
        for name in inliers
    ]

    all_rotation = [
        alignment.camera_rotation_errors_deg[name]
        for name in matched
    ]

    inlier_rotation = [
        alignment.camera_rotation_errors_deg[name]
        for name in inliers
    ]

    scene_out = OUTPUT / f"cpu{n}"
    scene_out.mkdir(parents=True)

    alignment.save_json(
        scene_out / "alignment_result.json"
    )

    report.save_json(
        scene_out / "validation_report.json"
    )

    (scene_out / "summary.txt").write_text(
        report.format_text_summary(),
        encoding="utf-8"
    )

    camera_rows = []

    for name in matched:
        camera_rows.append({
            "image_count": n,
            "filename": name,
            "is_inlier": name in inliers,
            "position_error":
                alignment.post_alignment_position_errors[name],
            "rotation_error_deg":
                alignment.camera_rotation_errors_deg[name],
        })

    pd.DataFrame(camera_rows).to_csv(
        scene_out / "per_camera_errors.csv",
        index=False
    )

    return {
        "image_count": n,
        "matched_cameras": len(matched),
        "inliers": alignment.num_inliers,
        "outliers": alignment.num_outliers,
        "inlier_ratio": alignment.inlier_ratio,
        "scale": alignment.transform.scale,
        "position_rmse_all": rmse(all_position),
        "position_rmse_inliers": rmse(inlier_position),
        "rotation_rmse_all_deg": rmse(all_rotation),
        "rotation_rmse_inliers_deg": rmse(inlier_rotation),
        "rotation_mean_all_deg": mean(all_rotation),
        "rotation_mean_inliers_deg": mean(inlier_rotation),
        "fallback_used": alignment.diagnostics.get(
            "fallback_used", False
        ),
        "validation_passed": bool(report.passed),
        "ransac_threshold": THRESHOLD,
        "status": "evaluated",
    }


def plot_metric(df, column, ylabel, filename):
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        df["image_count"],
        df[column],
        marker="o",
        linewidth=2,
        markersize=7,
    )

    ax.set_xlabel("Number of input images")
    ax.set_ylabel(ylabel)
    ax.set_xticks(COUNTS)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        OUTPUT / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)

    reference = read_colmap_reconstruction(REFERENCE)

    assert len(reference.images) == 100

    OUTPUT.mkdir(parents=True)

    rows = []

    for n in COUNTS:
        print(f"\n===== CPU{n} ALIGNMENT =====")

        try:
            row = evaluate(n, reference)
            rows.append(row)

            print("Matched:", row["matched_cameras"])
            print("Inliers:", row["inliers"])
            print("Inlier ratio:", row["inlier_ratio"])
            print("Position RMSE:", row["position_rmse_all"])
            print("Rotation RMSE:", row["rotation_rmse_all_deg"])
            print("Validation:", row["validation_passed"])

        except Exception as exc:
            rows.append({
                "image_count": n,
                "status": "failed",
                "error": str(exc),
            })

            print(f"CPU{n} FAILED: {exc}")

    df = pd.DataFrame(rows)

    df.to_csv(
        OUTPUT / "image_count_alignment_metrics.csv",
        index=False
    )

    valid = df[df["status"] == "evaluated"]

    if not valid.empty:
        plot_metric(
            valid,
            "inlier_ratio",
            "RANSAC inlier ratio",
            "inlier_ratio.png"
        )

        plot_metric(
            valid,
            "position_rmse_all",
            "Camera position RMSE (COLMAP units)",
            "position_rmse.png"
        )

        plot_metric(
            valid,
            "rotation_rmse_all_deg",
            "Camera rotation RMSE (degrees)",
            "rotation_rmse.png"
        )

    print("\n===== FINAL ALIGNMENT RESULTS =====")
    print(df.to_string(index=False))

    print("\nEvaluated:", len(valid), "/", len(COUNTS))
    print("Saved:", OUTPUT)

    if len(valid) != len(COUNTS):
        raise SystemExit(
            "ALIGNMENT EVALUATION: PARTIAL COMPLETION"
        )

    print("IMAGE COUNT ALIGNMENT EVALUATION: COMPLETED")


if __name__ == "__main__":
    main()
