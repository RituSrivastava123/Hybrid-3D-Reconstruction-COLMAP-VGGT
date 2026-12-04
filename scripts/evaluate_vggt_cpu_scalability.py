
"""Reproducible VGGT CPU computational scalability evaluation."""

import json
import re
from pathlib import Path

import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent

SOURCE = ROOT / "outputs" / "vggt_cpu_experiments"

OUTPUT = ROOT / "outputs" / "vggt_cpu_scalability"

COUNTS = [5, 10, 20, 30, 50, 75]

JOB_IDS = {
    5: 50266,
    10: 50267,
    20: 50268,
    30: 50271,
    50: 50272,
    75: 50275,
}


def extract(pattern, text):
    match = re.search(pattern, text, re.MULTILINE)

    if match is None:
        raise ValueError(f"Missing pattern: {pattern}")

    return match.group(1)


def parse_runtime(text, label):
    match = re.search(
        rf"^{label}\s+(\d+)m([\d.]+)s",
        text,
        re.MULTILINE,
    )

    if match is None:
        raise ValueError(f"Missing runtime: {label}")

    return int(match.group(1)) * 60 + float(match.group(2))


def parse_hms(value):
    h, m, s = map(int, value.split(":"))
    return h * 3600 + m * 60 + s


def evaluate(count):
    job = JOB_IDS[count]

    scene = (
        "gerrard_hall_50_real"
        if count == 50
        else f"gerrard_hall_cpu{count}"
    )

    scene_dir = SOURCE / "test_scenes" / scene

    npz = scene_dir / "vggt_output_real.npz"

    manifest = json.loads(
        (scene_dir / "manifest.json").read_text(
            encoding="utf-8-sig"
        )
    )

    names = manifest["selected_image_filenames"]

    assert len(names) == count
    assert len(set(names)) == count
    assert npz.is_file()

    log_path = SOURCE / f"vggt_cpu{count}_{job}.mgmt01.log"

    scheduler_path = (
        SOURCE / "reproducibility" / "scheduler"
        / f"job_{job}.txt"
    )

    log = log_path.read_text(encoding="utf-8")
    scheduler = scheduler_path.read_text(encoding="utf-8")

    assert "CPU BENCHMARK COMPLETED" in log
    assert "GPU DISABLED: PASSED" in log
    assert "Using device: cpu" in log
    assert "Using dtype: torch.float32" in log

    assert extract(
        r"job_state\s*=\s*(\w+)", scheduler
    ) == "F"

    assert int(extract(
        r"Exit_status\s*=\s*(\d+)", scheduler
    )) == 0

    shape = re.search(
        r"World points shape:\s*\((\d+),\s*(\d+),"
        r"\s*(\d+),\s*(\d+)\)",
        log,
    )

    assert shape is not None

    n, h, w, channels = map(int, shape.groups())

    assert (n, h, w, channels) == (count, 518, 518, 3)

    runtime = parse_runtime(log, "real")
    user_time = parse_runtime(log, "user")
    sys_time = parse_runtime(log, "sys")

    memory_kb = int(extract(
        r"resources_used\.mem\s*=\s*(\d+)kb",
        scheduler,
    ))

    walltime = parse_hms(extract(
        r"resources_used\.walltime\s*=\s*([\d:]+)",
        scheduler,
    ))

    cpu_time = parse_hms(extract(
        r"resources_used\.cput\s*=\s*([\d:]+)",
        scheduler,
    ))

    return {
        "image_count": count,
        "job_id": job,
        "device": "cpu",
        "dtype": "float32",
        "allocated_cpus": 8,
        "resolution": h,
        "raw_points": n * h * w,
        "runtime_seconds": runtime,
        "runtime_minutes": runtime / 60,
        "seconds_per_image": runtime / count,
        "user_cpu_seconds": user_time,
        "system_cpu_seconds": sys_time,
        "pbs_walltime_seconds": walltime,
        "pbs_cpu_seconds": cpu_time,
        "reported_memory_gib": memory_kb / 1024**2,
        "average_cpu_cores": cpu_time / walltime,
        "mean_confidence": float(extract(
            r"Raw confidence mean:\s*([\d.]+)", log
        )),
        "max_confidence": float(extract(
            r"Raw confidence max:\s*([\d.]+)", log
        )),
        "npz_size_mib": npz.stat().st_size / 1024**2,
        "status": "completed",
    }


def plot_metric(df, column, ylabel, title, filename):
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
    ax.set_title(title)
    ax.set_xticks(COUNTS)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        OUTPUT / filename,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close(fig)


def main():
    if OUTPUT.exists():
        raise FileExistsError(
            f"Output directory already exists: {OUTPUT}"
        )

    rows = []

    for count in COUNTS:
        row = evaluate(count)
        rows.append(row)
        print(f"CPU{count}: EVIDENCE VALIDATION PASSED")

    df = pd.DataFrame(rows)

    OUTPUT.mkdir(parents=True)

    df.to_csv(
        OUTPUT / "cpu_scalability_metrics.csv",
        index=False,
    )

    plot_metric(
        df,
        "runtime_minutes",
        "Execution time (minutes)",
        "VGGT CPU Computational Scalability",
        "runtime_scalability.png",
    )

    plot_metric(
        df,
        "reported_memory_gib",
        "Reported memory (GiB)",
        "VGGT CPU Memory Consumption",
        "memory_scalability.png",
    )

    plot_metric(
        df,
        "raw_points",
        "Raw predicted points",
        "VGGT Raw Prediction Density",
        "raw_point_scalability.png",
    )

    plot_metric(
        df,
        "npz_size_mib",
        "Prediction size (MiB)",
        "VGGT Prediction Storage Requirements",
        "storage_scalability.png",
    )

    plot_metric(
        df,
        "mean_confidence",
        "Mean raw confidence",
        "VGGT Confidence Across Image Counts",
        "confidence_scalability.png",
    )

    print()
    print(df[[
        "image_count",
        "raw_points",
        "runtime_seconds",
        "reported_memory_gib",
        "mean_confidence",
    ]].to_string(index=False))

    print()
    print("CPU SCALABILITY ANALYSIS: COMPLETED")
    print("Saved:", OUTPUT)


if __name__ == "__main__":
    main()
