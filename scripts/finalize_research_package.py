
"""Complete Table 11 and verify the final research package."""

import hashlib
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs/final_research"

SOURCE = (
    ROOT / "outputs/poco_three_density_evaluation"
    / "geometry_metrics.csv"
)

NAME = "table11_higher_density_poco"
TITLE = "POCO surface reconstruction across three input densities"


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# Verify the existing research package before modifying it.

checksum_path = OUT / "checksums.sha256"

for line in checksum_path.read_text(
    encoding="utf-8"
).splitlines():

    expected, name = line.split("  ", 1)

    assert sha256(OUT / name) == expected, name

print("Existing research integrity: PASSED")


# Load verified POCO results.

df = pd.read_csv(SOURCE)

assert len(df) == 30
assert set(df["stride"]) == {1, 2, 4}
assert set(df["algorithm"]) == {"poco"}

assert set(df["method"]) == {
    "original", "d08", "d12", "d16", "d20"
}

assert set(df["reference"]) == {
    "COLMAP", "Fusion_P75"
}

assert not df.duplicated(
    ["stride", "method", "reference"]
).any()

columns = [
    "stride",
    "method",
    "reference",
    "input_points",
    "vertices",
    "triangles",
    "connected_components",
    "largest_component_pct",
    "chamfer_l1",
    "rmse",
    "precision_0_08",
    "recall_0_08",
    "fscore_0_08"
]

table = df[columns].copy()

csv_path = OUT / "tables" / f"{NAME}.csv"
md_path = OUT / "tables" / f"{NAME}.md"

assert not csv_path.exists()
assert not md_path.exists()

manifest_path = OUT / "research_manifest.json"

manifest = json.loads(
    manifest_path.read_text(encoding="utf-8")
)

assert len(manifest["tables"]) == 22
assert len(manifest["figures"]) == 44

table.to_csv(csv_path, index=False)

display = table.copy()

for col in display.select_dtypes(
    include=["float"]
).columns:

    display[col] = display[col].map(
        lambda x: f"{x:.6f}"
    )

lines = [
    f"## {TITLE}",
    "",
    "| " + " | ".join(columns) + " |",
    "| " + " | ".join(["---"] * len(columns)) + " |"
]

for row in display.itertuples(index=False, name=None):

    lines.append(
        "| " + " | ".join(map(str, row)) + " |"
    )

md_path.write_text(
    "\n".join(lines),
    encoding="utf-8"
)


# Update the research manifest.

manifest["tables"].append({
    "name": NAME,
    "title": TITLE,
    "rows": len(table),
    "source": SOURCE.relative_to(
        ROOT / "outputs"
    ).as_posix()
})

manifest["tables"].sort(
    key=lambda x: x["name"]
)

manifest.pop("pending_table", None)

manifest["research_status"] = (
    "Completed for locally available experiments"
)

manifest["cpu100"] = "deferred"

assert len(manifest["tables"]) == 23

manifest_path.write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8"
)


# Update limitations without removing historical evidence.

limitations_path = OUT / "research_limitations.md"

limitations = limitations_path.read_text(
    encoding="utf-8"
)

limitations = limitations.replace(
    "- Table 11 is reserved pending review of higher-density POCO evidence.",
    "- Higher-density POCO evaluation is complete across strides 4, 2 and 1."
)

limitations += (
    "\n- POCO and final CPU50 Poisson results use different "
    "experimental configurations and should not be treated "
    "as a controlled head-to-head comparison.\n"
)

limitations_path.write_text(
    limitations,
    encoding="utf-8"
)


# Rebuild the combined research document.

sections = [limitations]

for item in manifest["tables"]:

    path = (
        OUT / "tables"
        / f"{item['name']}.md"
    )

    assert path.is_file()

    sections.append(
        path.read_text(encoding="utf-8")
    )

(OUT / "all_research_tables.md").write_text(
    "\n\n".join(sections),
    encoding="utf-8"
)


# Regenerate package checksums.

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


# Final integrity verification.

for line in checksums:

    expected, name = line.split("  ", 1)

    assert sha256(OUT / name) == expected, name

assert len(list((OUT / "tables").glob("*.csv"))) == 23
assert len(list((OUT / "tables").glob("*.md"))) == 23
assert len(list((OUT / "figures").rglob("*.png"))) == 44

print("\n===== FINAL RESEARCH PACKAGE =====")
print("Research tables:", len(manifest["tables"]))
print("Research figures:", len(manifest["figures"]))
print("POCO evaluation records:", len(table))
print("Verified files:", len(checksums))
print("CPU100: DEFERRED")
print("\nFINAL RESEARCH PACKAGE: COMPLETED")
print("FINAL RESEARCH INTEGRITY: PASSED")
