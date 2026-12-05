
"""Consolidate final research evidence including CPU100."""

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "outputs"

PREVIOUS = SOURCE / "final_research"
OUT = SOURCE / "final_research_v2"

COUNTS = [5, 10, 20, 30, 50, 75, 100]

assert not OUT.exists(), OUT


def sha256(path):

    with path.open("rb") as f:
        return hashlib.file_digest(
            f, "sha256"
        ).hexdigest()


def verify_package(root):

    count = 0

    for line in (root / "checksums.sha256").read_text(
        encoding="utf-8-sig"
    ).splitlines():

        if not line.strip():
            continue

        expected, name = line.split("  ", 1)

        path = root / name

        assert path.is_file(), path
        assert sha256(path) == expected.lower(), name

        count += 1

    return count


def load_csv(path, rows):

    df = pd.read_csv(SOURCE / path)

    assert len(df) == rows, path

    return df


assert verify_package(PREVIOUS) == 100

assert verify_package(
    SOURCE / "final_demonstration"
) == 12

assert verify_package(
    SOURCE / "final_demonstration_cpu100"
) == 4

print("PREVIOUS PACKAGES: VERIFIED")

shutil.copytree(PREVIOUS, OUT)

manifest = json.loads(
    (OUT / "research_manifest.json").read_text(
        encoding="utf-8"
    )
)

assert len(manifest["tables"]) == 23
assert len(manifest["figures"]) == 44

tables = {
    item["name"]: item
    for item in manifest["tables"]
}


def save_table(df, name, title, source):

    assert not df.empty

    df.to_csv(
        OUT / "tables" / f"{name}.csv",
        index=False
    )

    def cell(value):

        if pd.isna(value):
            return "N/A"

        if isinstance(value, (float, np.floating)):
            return f"{value:.6f}"

        return str(value).replace(
            "|", r"\|"
        ).replace("\n", " ")

    columns = list(df.columns)

    lines = [
        f"## {title}",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(
            ["---"] * len(columns)
        ) + " |"
    ]

    for row in df.itertuples(
        index=False, name=None
    ):

        lines.append(
            "| " + " | ".join(
                cell(v) for v in row
            ) + " |"
        )

    (OUT / "tables" / f"{name}.md").write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    tables[name] = {
        "name": name,
        "title": title,
        "rows": len(df),
        "source": source
    }

    print("TABLE:", name, "| Rows:", len(df))


def update_table(name, df, source):

    old = tables[name]

    columns = pd.read_csv(
        OUT / "tables" / f"{name}.csv"
    ).columns.tolist()

    save_table(
        df[columns],
        name,
        old["title"],
        source
    )


# TABLE 12: CPU scalability

path = "vggt_cpu_scalability_100/cpu_scalability_metrics.csv"

cpu = load_csv(path, 7)

assert sorted(cpu["image_count"].tolist()) == COUNTS

update_table(
    "table12_cpu_scalability",
    cpu,
    path
)


# TABLE 13: Confidence distributions

name = "table13_confidence_distribution"

confidence = pd.read_csv(
    OUT / "tables" / f"{name}.csv"
)

assert len(confidence) == 6

path = (
    "vggt_cpu_experiments/test_scenes/"
    "gerrard_hall_cpu100/vggt_output_real.npz"
)

with np.load(
    SOURCE / path,
    allow_pickle=False
) as data:

    conf = data["world_points_conf"]

    assert conf.shape == (100, 518, 518)
    assert np.isfinite(conf).all()

    p25, p50, p75, p90 = np.percentile(
        conf, [25, 50, 75, 90]
    )

    row = {
        "image_count": 100,
        "raw_points": conf.size,
        "minimum": float(conf.min()),
        "maximum": float(conf.max()),
        "mean": float(conf.mean()),
        "p25": float(p25),
        "p50": float(p50),
        "p75": float(p75),
        "p90": float(p90)
    }

    del conf

confidence = pd.concat(
    [confidence, pd.DataFrame([row])],
    ignore_index=True
)

assert len(confidence) == 7

update_table(
    name,
    confidence,
    "Verified confidence arrays across seven image counts"
)


# TABLE 14: Camera alignment

path = (
    "vggt_image_count_alignment_100/"
    "image_count_alignment_metrics.csv"
)

alignment = load_csv(path, 7)

update_table(
    "table14_camera_alignment",
    alignment,
    path
)


# TABLE 15: Full-reference geometry

path = (
    "vggt_image_count_geometry_100/"
    "image_count_geometry_metrics.csv"
)

geometry = load_csv(path, 14)

update_table(
    "table15_image_count_geometry",
    geometry,
    path
)


# TABLE 16: Fusion contributions

name = "table16_fusion_contributions"

contributions = pd.read_csv(
    OUT / "tables" / f"{name}.csv"
)

assert len(contributions) == 6

path = (
    "vggt_image_count_geometry_100/"
    "cpu100/fusion_report.json"
)

r = json.loads(
    (SOURCE / path).read_text(
        encoding="utf-8"
    )
)

c = r["colmap_retained_in_voxels"]
v = r["vggt_retained_in_voxels"]
total = r["final_fused_points"]

assert c + v == total == 40022

row = {
    "image_count": 100,
    "colmap_points": c,
    "vggt_points": v,
    "fused_points": total,
    "neural_fraction": v / total,
    "gap_candidates": r["gap_filling_points_added"],
    "support_candidates": r["support_points_added"]
}

contributions = pd.concat(
    [contributions, pd.DataFrame([row])],
    ignore_index=True
)

update_table(
    name,
    contributions,
    "Seven image-count fusion reports"
)


# TABLE 17: Observation coverage

path = (
    "vggt_observation_coverage_100/"
    "observation_coverage_metrics.csv"
)

coverage = load_csv(path, 7)

observation = coverage.rename(columns={
    "multi_view_points": "multi_view_input_points",
    "unseen_points": "heldout_points"
}).copy()

observation["multi_view_coverage"] = (
    observation["coverage_pct"] / 100
)

update_table(
    "table17_observation_coverage",
    observation,
    path
)


# TABLES 18 and 19 remain unchanged.
# CPU100 has no held-out reference points.
# Restricted-fusion equivalence was not separately tested.


# TABLE 20: Comparative Poisson reconstruction

path = (
    "image_count_poisson_100/"
    "poisson_mesh_metrics.csv"
)

poisson = load_csv(path, 12)

update_table(
    "table20_poisson_reconstruction",
    poisson,
    path
)


# TABLE 21: Mesh evaluation

path = (
    "image_count_poisson_evaluation_100/"
    "mesh_geometry_metrics.csv"
)

meshes = load_csv(path, 12)

assert meshes.loc[
    meshes["image_count"] == 100,
    "heldout_recall_0_08"
].isna().all()

update_table(
    "table21_mesh_geometry",
    meshes,
    path
)


# TABLE 22: Combined refinement

frames = []

for n in [50, 100]:

    path = (
        f"final_hybrid_refinement_cpu{n}/"
        "refinement_metrics.csv"
    )

    df = load_csv(path, 6)

    df.insert(0, "image_count", n)

    frames.append(df)

refinement = pd.concat(
    frames,
    ignore_index=True
)

assert len(refinement) == 12

assert refinement.loc[
    refinement["image_count"] == 100,
    "heldout_recall_0_08"
].isna().all()

name = "table22_final_refinement"

columns = pd.read_csv(
    OUT / "tables" / f"{name}.csv"
).columns.tolist()

save_table(
    refinement[["image_count"] + columns],
    name,
    "CPU50 and CPU100 hybrid surface refinement",
    "CPU50 and CPU100 refinement metrics"
)


# TABLE 23: Preserve selected CPU50 demonstration.


# TABLE 24: Final candidate comparison

path = "final_model_selection/final_model_comparison.csv"

final = load_csv(path, 2)

assert final["image_count"].tolist() == [50, 100]

assert final.loc[
    final["image_count"] == 100,
    "heldout_recall_0_08"
].isna().all()

columns = [
    "image_count",
    "model",
    "vertices",
    "triangles",
    "connected_components",
    "largest_component_pct",
    "chamfer_l1",
    "fscore_0_08",
    "surface_support_0_08",
    "input_coverage_0_08",
    "heldout_recall_0_08",
    "coverage_pct",
    "runtime_seconds",
    "reported_memory_gib",
    "selected_for_demonstration"
]

save_table(
    final[columns],
    "table24_final_model_comparison",
    "Final CPU50 versus CPU100 reconstruction",
    path
)


# UPDATE RESEARCH FIGURES

figures = {
    item["file"]: item
    for item in manifest["figures"]
}

updated_dirs = {
    "vggt_cpu_scalability":
        "vggt_cpu_scalability_100",

    "vggt_image_count_alignment":
        "vggt_image_count_alignment_100",

    "vggt_image_count_geometry":
        "vggt_image_count_geometry_100",

    "image_count_poisson_evaluation":
        "image_count_poisson_evaluation_100"
}

for old, new in updated_dirs.items():

    old_files = [
        key for key in figures
        if key.startswith(f"figures/{old}/")
    ]

    source_files = {
        p.name: p
        for p in (SOURCE / new).glob("*.png")
    }

    assert old_files, old

    for key in old_files:

        name = Path(key).name

        assert name in source_files, name

        src = source_files[name]
        target = OUT / key

        shutil.copy2(src, target)

        figures[key] = {
            "source": src.relative_to(
                SOURCE
            ).as_posix(),
            "file": key,
            "sha256": sha256(target)
        }

        print("UPDATED FIGURE:", name)


def save_figure(fig, name):

    path = OUT / "figures" / "cpu100_extension" / name

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    key = path.relative_to(OUT).as_posix()

    figures[key] = {
        "source": "Generated from verified research tables",
        "file": key,
        "sha256": sha256(path)
    }

    print("NEW FIGURE:", name)


# Observation coverage.

fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(
    coverage["image_count"],
    coverage["coverage_pct"],
    marker="o"
)

ax.set_xlabel("Number of input images")
ax.set_ylabel("Multi-view observation coverage (%)")
ax.set_ylim(0, 105)
ax.grid(alpha=0.25)

save_figure(fig, "observation_coverage.png")


# Comparative refinement figures.

labels = [
    "Original", "Cleaned",
    "D08", "D12", "D16", "D20"
]

plots = [
    ("chamfer_l1", "Chamfer L1",
     "refinement_chamfer_comparison.png", 1),

    ("fscore_0_08", "F-score (%)",
     "refinement_fscore_comparison.png", 100),

    ("original_input_support_0_08", "Surface support (%)",
     "refinement_support_comparison.png", 100),

    ("original_input_coverage_0_08", "Input coverage (%)",
     "refinement_coverage_comparison.png", 100),

    ("area_retained_pct", "Surface area retained (%)",
     "refinement_area_comparison.png", 1)
]

x = np.arange(6)

for column, ylabel, filename, factor in plots:

    fig, ax = plt.subplots(figsize=(9, 5))

    for i, n in enumerate([50, 100]):

        subset = refinement[
            refinement["image_count"] == n
        ]

        assert subset["method"].tolist() == [
            "original",
            "cleaned_poisson",
            "cleaned_d08",
            "cleaned_d12",
            "cleaned_d16",
            "cleaned_d20"
        ]

        ax.bar(
            x + (i - 0.5) * 0.35,
            subset[column].to_numpy() * factor,
            width=0.35,
            label=f"CPU{n}"
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    save_figure(fig, filename)


# Final candidate comparison figures.

for column, ylabel, filename, factor in [
    ("chamfer_l1", "Chamfer L1",
     "final_chamfer.png", 1),

    ("fscore_0_08", "F-score (%)",
     "final_fscore.png", 100),

    ("runtime_seconds", "Inference runtime (minutes)",
     "final_runtime.png", 1 / 60),

    ("reported_memory_gib", "Reported memory (GiB)",
     "final_memory.png", 1)
]:

    fig, ax = plt.subplots(figsize=(6, 5))

    bars = ax.bar(
        ["CPU50", "CPU100"],
        final[column].to_numpy() * factor
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=3
    )

    ax.set_ylabel(ylabel)

    ax.set_ylim(
        0,
        max(final[column] * factor) * 1.15
    )

    ax.grid(axis="y", alpha=0.25)

    save_figure(fig, filename)


# Preserve updated experimental metadata.

metadata_paths = [
    "vggt_image_count_geometry_100/experiment_protocol.json",
    "image_count_poisson_100/experiment_protocol.json",
    "image_count_poisson_evaluation_100/evaluation_protocol.json",
    "final_hybrid_refinement_cpu100/experiment_protocol.json",
    "final_demonstration_cpu100/final_model_report.json",
    "final_model_selection/model_selection.json"
]

for path in metadata_paths:

    src = SOURCE / path

    assert src.is_file(), src

    target = OUT / "metadata" / path

    target.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copy2(src, target)


# Preserve both final reconstruction packages.

for name in [
    "final_demonstration",
    "final_demonstration_cpu100"
]:

    shutil.copytree(
        SOURCE / name,
        OUT / "models" / name
    )


# Preserve HPC reproducibility archive.

hpc = (
    SOURCE / "vggt_cpu_experiments"
    / "hpc_reproducibility_final.tar.gz"
)

assert hpc.is_file()

target = OUT / "metadata" / hpc.name

shutil.copy2(hpc, target)

assert sha256(hpc) == sha256(target)


# Update methodological limitations.

path = OUT / "research_limitations.md"

limitations = path.read_text(
    encoding="utf-8"
)

old = "- CPU100 results remain unavailable locally."

assert old in limitations

limitations = limitations.replace(
    old,
    "- CPU100 inference and local evaluation are complete."
)

limitations += """

## Final CPU100 extension

- Seven CPU inference configurations were evaluated.
- CPU100 has no unseen COLMAP reference points.
- CPU100 held-out recall is undefined and reported as N/A.
- Tables 18 and 19 retain their original six-count scope.
- CPU100 restricted-fusion equivalence was not separately tested.
- CPU50 Hybrid D08 was selected among the two final candidates.
- CPU100 provides complete reference observation coverage.
- CPU50 provides better measured reference consistency and lower computational cost.
- The selected model is not universally optimal.
- Both final models retain visible reconstruction imperfections.
- Surface area reduction does not prove that every removed surface was erroneous.
- Surface support and input coverage are input-relative metrics.
- Final model selection is limited to the Gerrard Hall dataset.
"""

path.write_text(
    limitations,
    encoding="utf-8"
)


# Rebuild research manifest.

manifest["tables"] = sorted(
    tables.values(),
    key=lambda item: item["name"]
)

manifest["figures"] = sorted(
    figures.values(),
    key=lambda item: item["file"]
)

manifest["cpu100"] = "completed"

manifest["image_counts"] = COUNTS

manifest["research_status"] = (
    "Completed for current experimental scope"
)

manifest["selected_model"] = "CPU50 Hybrid D08"

manifest["package_version"] = 2

manifest["historical_package"] = "outputs/final_research"

manifest["restricted_evaluation_image_counts"] = [
    5, 10, 20, 30, 50, 75
]

manifest["cpu100_heldout_applicable"] = False

assert len(manifest["tables"]) == 24

(OUT / "research_manifest.json").write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8"
)


# Rebuild combined research document.

sections = [limitations]

for item in manifest["tables"]:

    path = (
        OUT / "tables"
        / f"{item['name']}.md"
    )

    sections.append(
        path.read_text(encoding="utf-8")
    )

(OUT / "all_research_tables.md").write_text(
    "\n\n".join(sections),
    encoding="utf-8"
)


# Regenerate and verify checksums.

checksum_path = OUT / "checksums.sha256"

checksums = []

for path in sorted(OUT.rglob("*")):

    if path.is_file() and path != checksum_path:

        checksums.append(
            f"{sha256(path)}  "
            f"{path.relative_to(OUT).as_posix()}"
        )

checksum_path.write_text(
    "\n".join(checksums) + "\n",
    encoding="utf-8"
)

assert verify_package(OUT) == len(checksums)

assert verify_package(PREVIOUS) == 100

assert len(list(
    (OUT / "tables").glob("*.csv")
)) == 24

assert len(list(
    (OUT / "tables").glob("*.md")
)) == 24

assert len(list(
    (OUT / "figures").rglob("*.png")
)) == len(manifest["figures"])

for item in manifest["figures"]:

    assert sha256(
        OUT / item["file"]
    ) == item["sha256"]

print("\n===== FINAL RESEARCH V2 =====")
print("Research tables:", len(manifest["tables"]))
print("Research figures:", len(manifest["figures"]))
print("Verified files:", len(checksums))
print("Image configurations:", COUNTS)
print("Selected model: CPU50 Hybrid D08")
print("CPU100: COMPLETED")
print("Previous package: PRESERVED")
print("\nFINAL RESEARCH V2: COMPLETED")
print("FINAL RESEARCH V2 INTEGRITY: PASSED")
print("Saved:", OUT)
