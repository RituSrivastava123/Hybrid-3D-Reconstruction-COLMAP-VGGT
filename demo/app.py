"""Lightweight interactive Streamlit demonstration for Hybrid 3D Reconstruction.

Run locally with:
    streamlit run demo/app.py
or:
    hybrid3d demo
"""

from __future__ import annotations

from pathlib import Path
import tempfile
from typing import Any, Dict, Optional, Tuple

import numpy as np
import open3d as o3d
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = REPO_ROOT / "assets"
DEFAULT_FINAL_MESH = REPO_ROOT / "outputs" / "final_demonstration" / "final_hybrid_rgb_mesh.ply"
DEFAULT_ORIGINAL_MESH = REPO_ROOT / "outputs" / "final_demonstration" / "original_poisson_comparison.ply"
DEFAULT_POINT_CLOUD = REPO_ROOT / "outputs" / "final_demonstration" / "final_hybrid_rgb_pointcloud.ply"


VERIFIED_CPU50_VS_CPU100 = pd.DataFrame([
    {"Metric": "Input images", "CPU50 Hybrid D08": "50", "CPU100": "100"},
    {"Metric": "Vertices", "CPU50 Hybrid D08": "67,101", "CPU100": "39,552"},
    {"Metric": "Triangles", "CPU50 Hybrid D08": "132,201", "CPU100": "76,903"},
    {"Metric": "Connected components", "CPU50 Hybrid D08": "6", "CPU100": "10"},
    {"Metric": "Largest component (%)", "CPU50 Hybrid D08": "99.56%", "CPU100": "N/R"},
    {"Metric": "Chamfer L1 (COLMAP units)", "CPU50 Hybrid D08": "0.140130", "CPU100": "0.157382"},
    {"Metric": "F-score @ 0.08", "CPU50 Hybrid D08": "78.01%", "CPU100": "72.18%"},
    {"Metric": "Surface support @ 0.08", "CPU50 Hybrid D08": "99.90%", "CPU100": "99.92%"},
    {"Metric": "Input coverage @ 0.08", "CPU50 Hybrid D08": "97.86%", "CPU100": "96.03%"},
    {"Metric": "Held-out recall @ 0.08", "CPU50 Hybrid D08": "87.42%", "CPU100": "N/A (0 unseen ref pts)"},
    {"Metric": "VGGT inference runtime (s)", "CPU50 Hybrid D08": "699.847", "CPU100": "2509.024"},
    {"Metric": "Reported HPC memory (GiB)", "CPU50 Hybrid D08": "15.20", "CPU100": "20.02"},
])


def _load_geometry_summary(path: Path) -> Tuple[Optional[o3d.geometry.TriangleMesh], Optional[o3d.geometry.PointCloud], Dict[str, Any]]:
    mesh = o3d.io.read_triangle_mesh(str(path))
    if len(mesh.triangles) > 0:
        _, counts, _ = mesh.cluster_connected_triangles()
        counts_arr = np.asarray(counts)
        return mesh, None, {
            "kind": "Triangle Mesh",
            "vertices": int(len(mesh.vertices)),
            "triangles": int(len(mesh.triangles)),
            "connected_components": int(len(counts_arr)),
            "largest_component_pct": float(100.0 * counts_arr.max() / len(mesh.triangles)) if len(counts_arr) else 0.0,
            "watertight": bool(mesh.is_watertight()),
            "has_rgb": bool(mesh.has_vertex_colors()),
            "surface_area": float(mesh.get_surface_area()),
        }

    pcd = o3d.io.read_point_cloud(str(path))
    if len(pcd.points) == 0:
        raise ValueError(f"Could not read vertices or points from {path}")
    return None, pcd, {
        "kind": "Point Cloud",
        "points": int(len(pcd.points)),
        "has_rgb": bool(pcd.has_colors()),
        "has_normals": bool(pcd.has_normals()),
    }


def _build_plotly_figure(
    mesh: Optional[o3d.geometry.TriangleMesh],
    pcd: Optional[o3d.geometry.PointCloud],
    title: str,
    max_display_points: int = 25000,
) -> go.Figure:
    fig = go.Figure()

    if mesh is not None:
        verts = np.asarray(mesh.vertices)
        tris = np.asarray(mesh.triangles)
        has_colors = mesh.has_vertex_colors()
        cols = np.asarray(mesh.vertex_colors) if has_colors else None

        if len(tris) <= 45000:
            vertexcolor = None
            if cols is not None:
                rgb_u8 = np.clip(cols * 255.0, 0, 255).astype(np.uint8)
                vertexcolor = [f"rgb({r},{g},{b})" for r, g, b in rgb_u8]
            fig.add_trace(
                go.Mesh3d(
                    x=verts[:, 0],
                    y=verts[:, 1],
                    z=verts[:, 2],
                    i=tris[:, 0],
                    j=tris[:, 1],
                    k=tris[:, 2],
                    vertexcolor=vertexcolor,
                    color="lightgray" if vertexcolor is None else None,
                    opacity=1.0,
                    name=title,
                )
            )
        else:
            # Uniformly sample points from large meshes for smooth browser rendering
            o3d.utility.random.seed(42)
            sampled = mesh.sample_points_uniformly(number_of_points=min(max_display_points, len(verts)))
            pts = np.asarray(sampled.points)
            s_cols = np.asarray(sampled.colors) if sampled.has_colors() else None
            marker_color = (
                [f"rgb({int(r*255)},{int(g*255)},{int(b*255)})" for r, g, b in np.clip(s_cols, 0, 1)]
                if s_cols is not None
                else pts[:, 2]
            )
            fig.add_trace(
                go.Scatter3d(
                    x=pts[:, 0],
                    y=pts[:, 1],
                    z=pts[:, 2],
                    mode="markers",
                    marker=dict(size=2, color=marker_color),
                    name=f"{title} (subsampled surface)",
                )
            )
    elif pcd is not None:
        pts = np.asarray(pcd.points)
        cols = np.asarray(pcd.colors) if pcd.has_colors() else None
        if len(pts) > max_display_points:
            step = max(1, len(pts) // max_display_points)
            pts = pts[::step]
            if cols is not None:
                cols = cols[::step]
        marker_color = (
            [f"rgb({int(r*255)},{int(g*255)},{int(b*255)})" for r, g, b in np.clip(cols, 0, 1)]
            if cols is not None
            else pts[:, 2]
        )
        fig.add_trace(
            go.Scatter3d(
                x=pts[:, 0],
                y=pts[:, 1],
                z=pts[:, 2],
                mode="markers",
                marker=dict(size=2, color=marker_color),
                name=title,
            )
        )

    fig.update_layout(
        title=title,
        scene=dict(aspectmode="data"),
        margin=dict(l=0, r=0, t=35, b=0),
        height=520,
    )
    return fig


def main() -> None:
    st.set_page_config(
        page_title="Hybrid 3D Reconstruction (COLMAP + VGGT)",
        layout="wide",
    )

    st.title("RGB-Based 3D Reconstruction & Mesh Generation")
    st.caption(
        "Confidence-Guided Hybrid 3D Reconstruction (COLMAP + VGGT + Poisson/POCO) | "
        "Current Experimental Benchmark: Gerrard Hall Architectural Dataset"
    )

    mode = st.sidebar.radio(
        "Demonstration Mode",
        [
            "Precomputed Research Benchmark (CPU50 Hybrid D08)",
            "Compare Original vs. Refined Geometry",
            "Inspect Custom / Newly Generated PLY",
            "Pipeline & Methodology Overview",
        ],
    )

    st.sidebar.markdown("---")
    st.sidebar.info(
        "**Methodological Boundaries**\n\n"
        "- COLMAP is a reference reconstruction, not independent geometric ground truth.\n"
        "- Distances are in COLMAP coordinate units.\n"
        "- VGGT confidences are raw model scores, not calibrated probabilities.\n"
        "- Final demonstration mesh is not watertight."
    )

    if mode == "Precomputed Research Benchmark (CPU50 Hybrid D08)":
        st.subheader("Precomputed Research Benchmark — Gerrard Hall (CPU50 Hybrid D08)")
        st.info(
            "Displaying verified precomputed research evidence from the completed HPC CPU benchmark "
            "(single architectural scene, 50 input views, float32 @ 518x518, seed 42)."
        )

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Final Mesh Vertices", "67,101")
        c2.metric("Final Mesh Triangles", "132,201")
        c3.metric("F-score @ 0.08", "78.01%")
        c4.metric("Chamfer L1", "0.140130")

        if DEFAULT_FINAL_MESH.is_file():
            mesh, pcd, stats = _load_geometry_summary(DEFAULT_FINAL_MESH)
            st.success(f"Loaded local precomputed demonstration mesh: `{DEFAULT_FINAL_MESH}`")
            st.json(stats)
            st.plotly_chart(_build_plotly_figure(mesh, pcd, "Precomputed CPU50 Hybrid D08 Mesh"), use_container_width=True)
        else:
            st.warning(
                "Local PLY files under `outputs/final_demonstration/` are not tracked in Git. "
                "Showing verified gallery screenshots and figures from `assets/`."
            )
            front = ASSETS_DIR / "reconstruction" / "front_view.png"
            angled = ASSETS_DIR / "reconstruction" / "angled_view.png"
            side = ASSETS_DIR / "reconstruction" / "side_view.png"
            if front.is_file():
                st.image(str(front), caption="Precomputed CPU50 Hybrid D08 — Front View (67,101 vertices, 132,201 triangles)")
            col_a, col_b = st.columns(2)
            if angled.is_file():
                col_a.image(str(angled), caption="Angled View")
            if side.is_file():
                col_b.image(str(side), caption="Side View")

        st.subheader("Verified CPU50 vs. CPU100 Comparison")
        st.table(VERIFIED_CPU50_VS_CPU100)

        fig_cols = st.columns(2)
        for idx, (fname, cap) in enumerate([
            ("final_chamfer.png", "Chamfer L1 Comparison"),
            ("final_fscore.png", "F-score @ 0.08 Comparison"),
            ("refinement_fscore_comparison.png", "Surface Refinement F-score"),
            ("runtime_scalability.png", "HPC CPU Inference Runtime Scalability"),
        ]):
            fpath = ASSETS_DIR / "figures" / fname
            if fpath.is_file():
                fig_cols[idx % 2].image(str(fpath), caption=cap)

    elif mode == "Compare Original vs. Refined Geometry":
        st.subheader("Original Poisson vs. Point-Supported Refined Geometry")
        st.write(
            "Compare a baseline Poisson mesh against a point-supported refined and "
            "component-cleaned mesh. Defaults to local precomputed CPU50 outputs if present, "
            "or accepts custom `.ply` paths."
        )

        orig_path_str = st.text_input(
            "Original / Unrefined Mesh Path (.ply)",
            value=str(DEFAULT_ORIGINAL_MESH) if DEFAULT_ORIGINAL_MESH.is_file() else "",
        )
        ref_path_str = st.text_input(
            "Refined Mesh Path (.ply)",
            value=str(DEFAULT_FINAL_MESH) if DEFAULT_FINAL_MESH.is_file() else "",
        )

        if orig_path_str and ref_path_str:
            p1, p2 = Path(orig_path_str), Path(ref_path_str)
            if p1.is_file() and p2.is_file():
                m1, c1, s1 = _load_geometry_summary(p1)
                m2, c2, s2 = _load_geometry_summary(p2)
                left, right = st.columns(2)
                with left:
                    st.markdown("**Original Mesh**")
                    st.json(s1)
                    st.plotly_chart(_build_plotly_figure(m1, c1, "Original Geometry"), use_container_width=True)
                with right:
                    st.markdown("**Refined & Cleaned Mesh**")
                    st.json(s2)
                    st.plotly_chart(_build_plotly_figure(m2, c2, "Refined Geometry"), use_container_width=True)
            else:
                st.error("One or both specified PLY paths do not exist on disk.")

    elif mode == "Inspect Custom / Newly Generated PLY":
        st.subheader("Inspect Newly Generated Point Cloud or Mesh (.ply)")
        st.info("This view inspects newly generated or user-supplied reconstructions separately from the precomputed benchmark.")

        uploaded = st.file_uploader("Upload a .ply mesh or point cloud", type=["ply"])
        local_path = st.text_input("Or enter local .ply file path", value="")
        max_pts = st.slider("Max display samples (for browser responsiveness)", 5000, 60000, 25000, step=5000)

        target_path: Optional[Path] = None
        tmp_dir_obj = None
        if uploaded is not None:
            tmp_dir_obj = tempfile.TemporaryDirectory()
            target_path = Path(tmp_dir_obj.name) / uploaded.name
            target_path.write_bytes(uploaded.getvalue())
        elif local_path.strip():
            candidate = Path(local_path.strip())
            if candidate.is_file():
                target_path = candidate
            else:
                st.error(f"File not found: {candidate}")

        if target_path is not None:
            mesh, pcd, stats = _load_geometry_summary(target_path)
            st.json(stats)
            st.plotly_chart(
                _build_plotly_figure(mesh, pcd, f"User Geometry: {target_path.name}", max_display_points=max_pts),
                use_container_width=True,
            )
            if tmp_dir_obj is not None:
                tmp_dir_obj.cleanup()

    else:
        st.subheader("Hybrid Reconstruction Pipeline Overview")
        st.markdown(
            """
            1. **Deterministic Acquisition & Manifests** (`src/data/`): Canonical lexicographical ordering and seeded subsampling.
            2. **COLMAP Sparse SfM** (`src/colmap/`): Geometrically consistent camera poses and triangulated sparse RGB points.
            3. **VGGT Dense Prediction** (`src/vggt/`): Feed-forward dense 3D point maps, raw confidence scores, and w2c extrinsics.
            4. **Camera-Correspondence Sim(3) Alignment** (`src/alignment/`): RANSAC + Umeyama estimation on optical centers $C = -R^\\top t$ with SO(3) geodesic diagnostics.
            5. **Confidence-Guided Adaptive RGB Fusion** (`src/fusion/`): Empirical percentile filtering, KD-tree gap partitioning, and COLMAP-prioritized voxel deduplication.
            6. **Meshing & Surface Refinement** (`src/meshing/`): Statistical outlier removal, Screened Poisson reconstruction, point-supported vertex pruning, and connected-component cleaning.
            7. **Reference-Consistency Evaluation** (`src/evaluation/`): Chamfer L1, directional RMSE, Precision/Recall/F-score, surface support, input coverage, and held-out recall.
            """
        )


if __name__ == "__main__":
    main()
