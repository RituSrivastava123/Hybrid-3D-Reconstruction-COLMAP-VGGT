"""Confidence distribution analysis and reliability filtering for VGGT point clouds.

Strict Methodological Adherence:
- Does NOT assume VGGT confidence logits are bounded in [0, 1].
- Inspects empirical distributions directly (min, max, mean, std, percentiles).
- Provides parameter-free percentile thresholds (e.g. median, top-quantile)
  as well as explicit calibrated thresholds.
- Produces diagnostic audit reports on points retained vs pruned.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from src.fusion.point_cloud import PointCloud


@dataclass
class ConfidenceDistribution:
    """Statistical summary of empirical raw confidence values."""

    count: int
    min_val: float
    max_val: float
    mean_val: float
    std_val: float
    median_val: float
    p10: float
    p25: float
    p75: float
    p90: float
    histogram_counts: List[int]
    histogram_bin_edges: List[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def format_summary(self) -> str:
        lines = [
            "------------------------------------------------------------",
            "  CONFIDENCE DISTRIBUTION SUMMARY",
            "------------------------------------------------------------",
            f"  Total points:       {self.count}",
            f"  Range:              [{self.min_val:.4f}, {self.max_val:.4f}]",
            f"  Mean +/- Std:        {self.mean_val:.4f} +/- {self.std_val:.4f}",
            f"  Median (p50):       {self.median_val:.4f}",
            f"  Quantiles:          p10={self.p10:.4f}, p25={self.p25:.4f}, p75={self.p75:.4f}, p90={self.p90:.4f}",
            "------------------------------------------------------------",
        ]
        return "\n".join(lines)


@dataclass
class ConfidenceFilteringReport:
    """Audit report for confidence filtering operations."""

    input_point_count: int
    retained_point_count: int
    pruned_point_count: int
    retention_ratio: float
    threshold_value: float
    threshold_mode: str  # 'absolute' or 'percentile'
    distribution_before: ConfidenceDistribution
    distribution_after: Optional[ConfidenceDistribution] = None

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        return d

    def format_summary(self) -> str:
        lines = [
            "============================================================",
            "  CONFIDENCE FILTERING REPORT",
            "============================================================",
            f"  Input Points:       {self.input_point_count}",
            f"  Retained Points:    {self.retained_point_count} ({self.retention_ratio * 100:.2f}%)",
            f"  Pruned Points:      {self.pruned_point_count} ({(1.0 - self.retention_ratio) * 100:.2f}%)",
            f"  Applied Threshold:  {self.threshold_value:.4f} (mode: {self.threshold_mode})",
            self.distribution_before.format_summary(),
        ]
        return "\n".join(lines)


def analyze_confidence(confidences: np.ndarray, num_bins: int = 10) -> ConfidenceDistribution:
    """Compute empirical statistical distribution of raw confidence array."""
    conf = np.asarray(confidences, dtype=np.float64).flatten()
    if len(conf) == 0:
        return ConfidenceDistribution(
            count=0,
            min_val=0.0,
            max_val=0.0,
            mean_val=0.0,
            std_val=0.0,
            median_val=0.0,
            p10=0.0,
            p25=0.0,
            p75=0.0,
            p90=0.0,
            histogram_counts=[],
            histogram_bin_edges=[],
        )

    counts, bin_edges = np.histogram(conf, bins=num_bins)
    return ConfidenceDistribution(
        count=int(len(conf)),
        min_val=float(np.min(conf)),
        max_val=float(np.max(conf)),
        mean_val=float(np.mean(conf)),
        std_val=float(np.std(conf)),
        median_val=float(np.median(conf)),
        p10=float(np.percentile(conf, 10)),
        p25=float(np.percentile(conf, 25)),
        p75=float(np.percentile(conf, 75)),
        p90=float(np.percentile(conf, 90)),
        histogram_counts=[int(c) for c in counts],
        histogram_bin_edges=[float(e) for e in bin_edges],
    )


def filter_point_cloud_by_confidence(
    pcd: PointCloud,
    threshold: Optional[float] = None,
    percentile: Optional[float] = None,
) -> Tuple[PointCloud, ConfidenceFilteringReport]:
    """Filter point cloud points based on confidence scores.

    Exactly one of `threshold` (absolute value) or `percentile` (0.0 to 100.0) must be specified.

    Args:
        pcd: PointCloud instance with non-None `confidences`.
        threshold: Minimum raw confidence score to retain.
        percentile: Percentile cutoff (e.g. 50.0 drops bottom 50% lowest confidence points).

    Returns:
        Tuple of (filtered_pcd, audit_report).
    """
    if not pcd.has_confidences or pcd.confidences is None:
        raise ValueError("PointCloud does not have confidence scores to filter by.")

    conf = pcd.confidences
    dist_before = analyze_confidence(conf)

    if threshold is not None and percentile is not None:
        raise ValueError("Specify either 'threshold' or 'percentile', not both.")

    if threshold is None and percentile is None:
        raise ValueError("Must specify either 'threshold' or 'percentile'.")

    if percentile is not None:
        if not (0.0 <= percentile <= 100.0):
            raise ValueError(f"percentile must be in [0, 100], got {percentile}")
        cutoff_val = float(np.percentile(conf, percentile))
        mode = f"percentile_{percentile:.1f}"
    else:
        assert threshold is not None
        cutoff_val = float(threshold)
        mode = "absolute"

    mask = conf >= cutoff_val
    retained_points = pcd.points[mask]
    retained_colors = pcd.colors[mask] if pcd.has_colors and pcd.colors is not None else None
    retained_normals = pcd.normals[mask] if pcd.has_normals and pcd.normals is not None else None
    retained_conf = conf[mask]
    retained_source_ids = pcd.source_ids[mask] if pcd.source_ids is not None else None

    filtered_pcd = PointCloud(
        points=retained_points,
        colors=retained_colors,
        normals=retained_normals,
        confidences=retained_conf,
        source_ids=retained_source_ids,
        metadata={
            **pcd.metadata,
            "filter_cutoff": cutoff_val,
            "filter_mode": mode,
        },
    )

    dist_after = analyze_confidence(retained_conf) if len(retained_conf) > 0 else None
    retention_ratio = len(retained_points) / len(pcd.points) if len(pcd.points) > 0 else 0.0

    report = ConfidenceFilteringReport(
        input_point_count=len(pcd.points),
        retained_point_count=len(retained_points),
        pruned_point_count=len(pcd.points) - len(retained_points),
        retention_ratio=retention_ratio,
        threshold_value=cutoff_val,
        threshold_mode=mode,
        distribution_before=dist_before,
        distribution_after=dist_after,
    )

    return filtered_pcd, report
