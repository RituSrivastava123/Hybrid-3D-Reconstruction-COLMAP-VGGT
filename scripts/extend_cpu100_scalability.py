
"""Extend the verified CPU scalability analysis to 100 images."""

from pathlib import Path
import inspect
import pandas as pd
import evaluate_vggt_cpu_scalability as base

ROOT = Path(__file__).resolve().parent.parent

SOURCE = ROOT / "outputs/vggt_cpu_experiments"

PREVIOUS = ROOT / "outputs/vggt_cpu_scalability"

OUTPUT = ROOT / "outputs/vggt_cpu_scalability_100"

COUNTS = [5, 10, 20, 30, 50, 75, 100]

assert not OUTPUT.exists(), OUTPUT

scheduler = (
    SOURCE / "exports/hpc_final_records/job_50277.txt"
)

assert scheduler.is_file()

# Preserve the existing evaluation methodology.
# Adapt only the scheduler location for CPU100.

code = inspect.getsource(base.evaluate)

old = 'SOURCE / "reproducibility" / "scheduler"'

new = 'SOURCE / "exports" / "hpc_final_records"'

assert old in code

namespace = dict(vars(base))

namespace["SOURCE"] = SOURCE

# Extend the existing job mapping without assuming its name.

for name, value in list(namespace.items()):

    if isinstance(value, dict):

        if all(n in value for n in COUNTS[:-1]):

            mapping = value.copy()

            sample = mapping[75]

            mapping[100] = (
                "50277" if isinstance(sample, str)
                else 50277
            )

            namespace[name] = mapping

exec(
    compile(
        code.replace(old, new),
        "<cpu100_scalability>",
        "exec"
    ),
    namespace
)

row = namespace["evaluate"](100)

assert row["image_count"] == 100
assert row["raw_points"] == 26832400
assert row["status"] == "completed"

previous = pd.read_csv(
    PREVIOUS / "cpu_scalability_metrics.csv"
)

assert previous["image_count"].tolist() == COUNTS[:-1]

assert set(previous.columns) == set(row)

df = pd.concat(
    [previous, pd.DataFrame([row])],
    ignore_index=True
)

assert df["image_count"].tolist() == COUNTS

OUTPUT.mkdir(parents=True)

df.to_csv(
    OUTPUT / "cpu_scalability_metrics.csv",
    index=False
)

base.OUTPUT = OUTPUT
base.COUNTS = COUNTS

plots = [
    (
        "runtime_minutes",
        "Execution time (minutes)",
        "VGGT CPU Computational Scalability",
        "runtime_scalability.png"
    ),
    (
        "reported_memory_gib",
        "Reported memory (GiB)",
        "VGGT CPU Memory Consumption",
        "memory_scalability.png"
    ),
    (
        "raw_points",
        "Raw predicted points",
        "VGGT Raw Prediction Density",
        "raw_point_scalability.png"
    ),
    (
        "npz_size_mib",
        "Prediction size (MiB)",
        "VGGT Prediction Storage Requirements",
        "storage_scalability.png"
    ),
    (
        "mean_confidence",
        "Mean raw confidence",
        "VGGT Confidence Across Image Counts",
        "confidence_scalability.png"
    )
]

for args in plots:
    base.plot_metric(df, *args)

print("\n===== CPU100 VERIFIED RESULTS =====")

for key, value in row.items():
    print(key, ":", value)

print("\n===== SEVEN-CONFIGURATION SCALABILITY =====")

print(df[[
    "image_count",
    "raw_points",
    "runtime_seconds",
    "reported_memory_gib",
    "mean_confidence"
]].to_string(index=False))

print("\nCPU SCALABILITY 7/7: COMPLETED")
print("Saved:", OUTPUT)
