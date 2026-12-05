# Changelog

All notable engineering and reproducibility updates to this repository are documented here.

## [1.1.0] - 2026-12-05 (`research-repository-enhancement`)

### Added
- `src/meshing/` (`reconstruct_poisson_mesh`, `remove_statistical_outliers`, `refine_mesh_point_support`, `clean_mesh_components`, `refine_and_clean_mesh`, `transfer_rgb_to_mesh`): Reusable surface reconstruction, refinement, and RGB color transfer library extracted from verified experimental scripts without altering mathematical behavior.
- `src/evaluation/` (`evaluate_point_cloud_geometry`, `evaluate_mesh_geometry`): Reusable reference-consistency evaluation module with explicit metadata (`independent_ground_truth=False`, COLMAP coordinate units).
- `src/config.py` and `configs/hybrid_cpu50.yaml`: Typed YAML configuration loader and reproducible CPU50 Hybrid D08 pipeline configuration.
- `src/cli.py` and `src/__main__.py` (`hybrid3d` console script): Unified CLI connecting `prepare-data`, `colmap`, `vggt`, `align`, `fuse`, `mesh`, `evaluate`, `run-pipeline`, `visualize`, and `demo`.
- `demo/app.py`: Lightweight interactive Streamlit + Plotly demonstration separating precomputed Gerrard Hall benchmark evidence from user-supplied `.ply` reconstructions.
- `requirements.txt`, `pyproject.toml`, `CITATION.cff`, `CONTRIBUTING.md`, `docs/reproducibility.md`, and `.github/workflows/ci.yml`.
- Synthetic-fixture test coverage in `tests/fixtures.py`, `tests/test_meshing_and_eval.py`, `tests/test_cli_and_config.py`, plus synthetic test classes in `test_colmap_reader.py`, `test_sampler.py`, and `test_alignment_validator.py`.

### Fixed
- Cross-platform COLMAP binary discovery via `resolve_colmap_executable()` (`COLMAP_EXECUTABLE` env var, `PATH` lookup, and legacy Windows fallback).
- Support for HPC CPU benchmark `depth_map` `(S, H, W, 1)` export convention in `src/vggt/loader.py` and `src/vggt/adapter.py`, plus safe `torch.load` handling across PyTorch 1.x/2.x.
- Unused `dtype` parameter in `src/vggt/base.py:run_vggt_inference` now validates and applies precision and supports explicit `device="cpu"`.
- Removed personal local filesystem paths from `TEAMMATE_HANDOFF_GUIDE.md`.
- Prevented test collection/setup crashes on fresh clones lacking gitignored `data/gerrard-hall_small/` by marking real-dataset tests with `@pytest.mark.real_data` while keeping all original assertions intact.

## [1.0.0] - Completed Research Baseline (`main`)
- Implemented `src/data`, `src/colmap`, `src/vggt`, `src/alignment`, and `src/fusion`.
- Completed 7 HPC CPU VGGT inference configurations (5–100 images), ablations, Poisson/POCO experiments, refinement, and consolidated research evidence package (`CPU50 Hybrid D08` selected).
