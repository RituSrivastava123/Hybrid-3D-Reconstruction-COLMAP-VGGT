# Contributing Guidelines

Thank you for your interest in contributing to **Hybrid-3D-Reconstruction-COLMAP-VGGT**.

## Development Setup

1. Clone the repository and create a virtual or conda environment (Python >= 3.10):
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate
   ```
2. Install the package in editable mode with development dependencies:
   ```bash
   pip install -e ".[dev,demo]"
   ```
3. Verify the synthetic unit and CLI test suite:
   ```bash
   python -m pytest -v -m "not real_data"
   ```

## Code & Research Integrity Standards

- **Preserve Mathematical Reproducibility:** Do not alter existing Sim(3) alignment, confidence filtering, fusion, meshing, or evaluation formulas without clear justification and regression tests.
- **No Synthetic Claims as Empirical Evidence:** Keep tests using synthetic fixtures clearly separated from validation runs on real datasets (`@pytest.mark.real_data`).
- **No Large Binaries or Private Paths:** Never commit datasets (`data/`), raw `.npz`/`.pt` exports, `.ply` meshes, checkpoints, tokens, or personal filesystem paths.
- **Methodological Honesty:** Keep explicit notices that COLMAP serves as a reference reconstruction (not independent ground truth) and that VGGT confidence scores are raw uncalibrated scores.

## Pull Request Workflow

1. Branch from `main` or `research-repository-enhancement`.
2. Add or update unit tests for all new or modified behavior.
3. Confirm `python -m pytest -v -m "not real_data"` passes on your branch.
4. Summarize architectural changes and affected modules clearly in your PR description.
