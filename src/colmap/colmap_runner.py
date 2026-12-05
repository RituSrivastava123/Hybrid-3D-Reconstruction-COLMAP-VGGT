"""Modular runner for COLMAP sparse reconstruction pipeline.

Executes:
1. Feature extraction (`colmap feature_extractor`)
2. Feature matching (`colmap exhaustive_matcher`)
3. Incremental mapper (`colmap mapper`)

Consumes an explicit `ImageManifest` (from `src.data.sampler`) to guarantee
paired, reproducible input subsets between COLMAP and learned methods.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional, Union

from src.colmap.bin_reader import (
    COLMAPReconstruction,
    read_colmap_reconstruction,
)
from src.data.sampler import ImageManifest

logger = logging.getLogger(__name__)

DEFAULT_COLMAP_EXECUTABLE: str = r"C:\COLMAP\bin\colmap.exe"


def resolve_colmap_executable(
    colmap_executable: Optional[Union[str, Path]] = None,
) -> Path:
    """Resolve the COLMAP executable path across Windows, Linux, and HPC environments.

    Resolution order:
    1. Explicit ``colmap_executable`` path (or executable name on ``PATH``).
    2. ``COLMAP_EXECUTABLE`` environment variable.
    3. ``colmap`` discovered via ``shutil.which``.
    4. Fallback ``DEFAULT_COLMAP_EXECUTABLE``.

    Raises:
        FileNotFoundError: If no valid COLMAP executable exists at the resolved location.
    """
    if colmap_executable is not None:
        raw = str(colmap_executable).strip()
        which_hit = shutil.which(raw) if raw and not Path(raw).is_absolute() and "/" not in raw and "\\" not in raw else None
        candidate = Path(which_hit).resolve() if which_hit else Path(raw).resolve()
        if not candidate.is_file():
            raise FileNotFoundError(f"COLMAP executable not found: {candidate}")
        return candidate

    env_bin = os.environ.get("COLMAP_EXECUTABLE")
    if env_bin:
        candidate = Path(env_bin).resolve()
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"COLMAP_EXECUTABLE path does not exist: {candidate}")

    which_colmap = shutil.which("colmap")
    if which_colmap:
        return Path(which_colmap).resolve()

    fallback = Path(DEFAULT_COLMAP_EXECUTABLE).resolve()
    if fallback.is_file():
        return fallback

    raise FileNotFoundError(
        "COLMAP executable not found. Provide --colmap-bin, set COLMAP_EXECUTABLE, "
        "add 'colmap' to PATH, or install COLMAP at C:\\COLMAP\\bin\\colmap.exe."
    )


@dataclass
class StageExecution:
    """Execution telemetry and logs for a single COLMAP stage."""
    stage_name: str
    command: List[str]
    returncode: int
    duration_seconds: float
    stdout: str
    stderr: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stage_name": self.stage_name,
            "command": self.command,
            "returncode": self.returncode,
            "duration_seconds": self.duration_seconds,
            "stdout_tail": self.stdout[-500:] if self.stdout else "",
            "stderr_tail": self.stderr[-500:] if self.stderr else "",
        }


@dataclass
class COLMAPRunResult:
    """Structured report and artifact references from a COLMAP reconstruction run."""
    dataset_id: str
    manifest_percentage: float
    manifest_seed: Optional[int]
    requested_image_count: int
    registered_image_count: int
    num_points3D: int
    mean_reprojection_error: float
    reconstruction_path: Path
    database_path: Path
    image_list_path: Path
    stage_runtimes: Dict[str, float]
    stages: Dict[str, StageExecution]
    reconstruction_summary: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "manifest_percentage": self.manifest_percentage,
            "manifest_seed": self.manifest_seed,
            "requested_image_count": self.requested_image_count,
            "registered_image_count": self.registered_image_count,
            "num_points3D": self.num_points3D,
            "mean_reprojection_error": self.mean_reprojection_error,
            "reconstruction_path": str(self.reconstruction_path),
            "database_path": str(self.database_path),
            "image_list_path": str(self.image_list_path),
            "stage_runtimes": self.stage_runtimes,
            "stages": {k: v.to_dict() for k, v in self.stages.items()},
            "reconstruction_summary": self.reconstruction_summary,
        }

    def save_summary_json(self, path: Union[str, Path]) -> None:
        """Write a formatted summary JSON of this run to disk."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)


def build_feature_extractor_command(
    colmap_executable: Union[str, Path],
    database_path: Union[str, Path],
    image_dir: Union[str, Path],
    image_list_path: Union[str, Path],
    camera_model: str = "SIMPLE_RADIAL",
    single_camera: bool = True,
    use_gpu: bool = False,
    extra_options: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Construct command line arguments for `colmap feature_extractor`."""
    cmd = [
        str(colmap_executable),
        "feature_extractor",
        "--database_path", str(database_path),
        "--image_path", str(image_dir),
        "--image_list_path", str(image_list_path),
        "--ImageReader.camera_model", camera_model,
        "--ImageReader.single_camera", "1" if single_camera else "0",
        "--FeatureExtraction.use_gpu", "1" if use_gpu else "0",
    ]
    if extra_options:
        for k, v in extra_options.items():
            cmd.extend([k, str(v)])
    return cmd


def build_matcher_command(
    colmap_executable: Union[str, Path],
    database_path: Union[str, Path],
    use_gpu: bool = False,
    extra_options: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Construct command line arguments for `colmap exhaustive_matcher`."""
    cmd = [
        str(colmap_executable),
        "exhaustive_matcher",
        "--database_path", str(database_path),
        "--FeatureMatching.use_gpu", "1" if use_gpu else "0",
    ]
    if extra_options:
        for k, v in extra_options.items():
            cmd.extend([k, str(v)])
    return cmd


def build_mapper_command(
    colmap_executable: Union[str, Path],
    database_path: Union[str, Path],
    image_dir: Union[str, Path],
    image_list_path: Union[str, Path],
    output_path: Union[str, Path],
    ba_use_gpu: bool = False,
    extra_options: Optional[Dict[str, Any]] = None,
) -> List[str]:
    """Construct command line arguments for `colmap mapper`."""
    cmd = [
        str(colmap_executable),
        "mapper",
        "--database_path", str(database_path),
        "--image_path", str(image_dir),
        "--Mapper.image_list_path", str(image_list_path),
        "--output_path", str(output_path),
        "--Mapper.ba_use_gpu", "1" if ba_use_gpu else "0",
    ]
    if extra_options:
        for k, v in extra_options.items():
            cmd.extend([k, str(v)])
    return cmd


def run_colmap_stage(stage_name: str, cmd: List[str]) -> StageExecution:
    """Execute a single COLMAP CLI command and capture telemetry.

    Args:
        stage_name: Identifier for the stage (e.g. 'feature_extraction').
        cmd: List of command arguments.

    Returns:
        StageExecution record.

    Raises:
        RuntimeError: If command exits with a non-zero return code.
    """
    start_time = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    duration = time.perf_counter() - start_time

    stage = StageExecution(
        stage_name=stage_name,
        command=cmd,
        returncode=proc.returncode,
        duration_seconds=duration,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )

    if proc.returncode != 0:
        raise RuntimeError(
            f"COLMAP stage '{stage_name}' failed with code {proc.returncode}.\n"
            f"Command: {' '.join(cmd)}\n"
            f"STDERR:\n{proc.stderr}\n"
            f"STDOUT:\n{proc.stdout}"
        )

    return stage


def run_colmap_sparse(
    manifest: ImageManifest,
    output_dir: Union[str, Path],
    colmap_executable: Optional[Union[str, Path]] = None,
    camera_model: str = "SIMPLE_RADIAL",
    single_camera: bool = True,
    use_gpu: bool = False,
    existing_database_path: Optional[Union[str, Path]] = None,
    extra_extractor_options: Optional[Dict[str, Any]] = None,
    extra_matcher_options: Optional[Dict[str, Any]] = None,
    extra_mapper_options: Optional[Dict[str, Any]] = None,
) -> COLMAPRunResult:
    """Run sparse Structure-from-Motion using COLMAP on images defined by manifest.

    Pipeline:
        1. Validate manifest and disk file presence.
        2. Set up reproducible output directory and write image_list.txt.
        3. Prepare database (extract SIFT features + exhaustive matching, or copy existing db).
        4. Run incremental mapper on the manifest image list.
        5. Verify resulting sparse reconstruction (sparse/0/).
        6. Parse model with Task 1 binary reader and return COLMAPRunResult.

    Args:
        manifest: Task 2 ImageManifest specifying the exact image subset.
        output_dir: Directory where database.db, image_list.txt, and sparse/ will be created.
        colmap_executable: Path to colmap.exe.
        camera_model: Calibration model name (default: 'SIMPLE_RADIAL').
        single_camera: Assume shared camera parameters across all images.
        use_gpu: Enable GPU acceleration for feature extraction and matching (False on local CPU).
        existing_database_path: Optional path to a precomputed database.db containing
                                extracted/matched features. If provided, copies it to output_dir
                                and skips extraction/matching, running mapper directly on the
                                manifest's image list.
        extra_extractor_options: Additional CLI flags for feature_extractor.
        extra_matcher_options: Additional CLI flags for exhaustive_matcher.
        extra_mapper_options: Additional CLI flags for mapper.

    Returns:
        COLMAPRunResult containing all reconstruction statistics and paths.

    Raises:
        FileNotFoundError: If executable or any image file is missing.
        ValueError: If manifest is invalid or contains 0 images.
        RuntimeError: If any COLMAP stage fails or produces no reconstruction.
    """
    colmap_bin = resolve_colmap_executable(colmap_executable)
    logger.info("Using COLMAP executable: %s", colmap_bin)

    # Validate manifest
    if manifest.selected_image_count < 1 or not manifest.selected_image_filenames:
        raise ValueError("Manifest contains no selected images.")

    # Verify all referenced images physically exist
    image_paths = manifest.get_image_paths()
    for p in image_paths:
        if not p.is_file():
            raise FileNotFoundError(f"Image referenced in manifest does not exist: {p}")

    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    sparse_dir = out_dir / "sparse"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    database_path = out_dir / "database.db"
    image_list_path = out_dir / "image_list.txt"

    # Write manifest's image filenames preserving exact ordering
    with open(image_list_path, "w", encoding="utf-8") as f:
        for name in manifest.selected_image_filenames:
            f.write(f"{name}\n")

    stages: Dict[str, StageExecution] = {}
    stage_runtimes: Dict[str, float] = {}

    if existing_database_path is not None:
        src_db = Path(existing_database_path).resolve()
        if not src_db.is_file():
            raise FileNotFoundError(f"Specified existing database does not exist: {src_db}")
        shutil.copy2(src_db, database_path)
    else:
        # Clean existing database in target directory to prevent state leakage
        if database_path.is_file():
            database_path.unlink()

        # Stage 1: Feature Extraction
        ext_cmd = build_feature_extractor_command(
            colmap_executable=colmap_bin,
            database_path=database_path,
            image_dir=manifest.image_dir,
            image_list_path=image_list_path,
            camera_model=camera_model,
            single_camera=single_camera,
            use_gpu=use_gpu,
            extra_options=extra_extractor_options,
        )
        ext_stage = run_colmap_stage("feature_extraction", ext_cmd)
        stages["feature_extraction"] = ext_stage
        stage_runtimes["feature_extraction"] = ext_stage.duration_seconds

        # Stage 2: Feature Matching
        match_cmd = build_matcher_command(
            colmap_executable=colmap_bin,
            database_path=database_path,
            use_gpu=use_gpu,
            extra_options=extra_matcher_options,
        )
        match_stage = run_colmap_stage("matching", match_cmd)
        stages["matching"] = match_stage
        stage_runtimes["matching"] = match_stage.duration_seconds

    # Stage 3: Incremental Mapping
    map_cmd = build_mapper_command(
        colmap_executable=colmap_bin,
        database_path=database_path,
        image_dir=manifest.image_dir,
        image_list_path=image_list_path,
        output_path=sparse_dir,
        ba_use_gpu=use_gpu,
        extra_options=extra_mapper_options,
    )
    map_stage = run_colmap_stage("mapper", map_cmd)
    stages["mapper"] = map_stage
    stage_runtimes["mapper"] = map_stage.duration_seconds

    # Locate primary reconstruction (sparse/0/)
    primary_model_dir = sparse_dir / "0"
    if not primary_model_dir.is_dir():
        # Check if another numbered sub-model exists
        subdirs = sorted([d for d in sparse_dir.iterdir() if d.is_dir() and d.name.isdigit()])
        if not subdirs:
            raise RuntimeError(
                f"COLMAP mapper completed but produced no sparse reconstruction directory in: {sparse_dir}"
            )
        primary_model_dir = subdirs[0]

    for req_file in ("cameras.bin", "images.bin", "points3D.bin"):
        if not (primary_model_dir / req_file).is_file():
            raise RuntimeError(f"Reconstruction incomplete: missing {req_file} in {primary_model_dir}")

    # Inspect resulting reconstruction using Task 1 binary reader
    reconstruction: COLMAPReconstruction = read_colmap_reconstruction(primary_model_dir)
    summary = reconstruction.summary()

    stage_runtimes["total"] = sum(stage_runtimes.values())

    return COLMAPRunResult(
        dataset_id=manifest.dataset_id,
        manifest_percentage=manifest.percentage,
        manifest_seed=manifest.seed,
        requested_image_count=manifest.selected_image_count,
        registered_image_count=reconstruction.num_images,
        num_points3D=reconstruction.num_points3D,
        mean_reprojection_error=summary["mean_reprojection_error"],
        reconstruction_path=primary_model_dir,
        database_path=database_path,
        image_list_path=image_list_path,
        stage_runtimes=stage_runtimes,
        stages=stages,
        reconstruction_summary=summary,
    )
