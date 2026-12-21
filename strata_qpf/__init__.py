"""STRATA-inspired single-card RTX 5090 regional 0-6h extreme QPF framework (REG-QPF-06H-v2).

Coexists cleanly with the repository's P0 MODIS/AERONET AOD benchmark (`src/`).
PyTorch is lazy-imported inside `strata_qpf.model_5090` and `strata_qpf.train_5090`
so all protocol checks, tiling kernels, L0/L1 baselines, proper scoring rules,
synthetic meta-case experiments, and VRAM budget audits run with pure NumPy + SciPy.
"""

from __future__ import annotations

from strata_qpf.metrics import (
    aggregate_zone_ensemble,
    almost_fair_crps,
    brier_score,
    brier_skill_score,
    compute_fss,
    compute_multiscale_fss,
    interval_coverage_and_width,
    paired_process_bootstrap_ci,
    threshold_weighted_crps,
)
from strata_qpf.model_5090 import Strata5090Config, estimate_rtx5090_budget
from strata_qpf.protocol import (
    AlertRecord,
    GroundTruthZoneEvent,
    NWPForecastRecord,
    ObservationRecord,
    ProtocolViolationError,
    TargetWindow,
    build_regular_zone_map,
    build_target_windows,
    compute_zone_areal_means,
    extract_zone_events,
    match_events_and_false_alarms,
    validate_nwp_causality_and_window,
    validate_observation_causality,
)
from strata_qpf.tiling import (
    cosine_window_2d,
    extract_overlapping_tiles,
    sample_local_training_tiles,
    stitch_overlapping_tiles,
)

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "AlertRecord",
    "GroundTruthZoneEvent",
    "NWPForecastRecord",
    "ObservationRecord",
    "ProtocolViolationError",
    "Strata5090Config",
    "TargetWindow",
    "aggregate_zone_ensemble",
    "almost_fair_crps",
    "brier_score",
    "brier_skill_score",
    "build_regular_zone_map",
    "build_target_windows",
    "compute_fss",
    "compute_multiscale_fss",
    "compute_zone_areal_means",
    "cosine_window_2d",
    "estimate_rtx5090_budget",
    "extract_overlapping_tiles",
    "extract_zone_events",
    "interval_coverage_and_width",
    "match_events_and_false_alarms",
    "paired_process_bootstrap_ci",
    "sample_local_training_tiles",
    "stitch_overlapping_tiles",
    "threshold_weighted_crps",
    "validate_nwp_causality_and_window",
    "validate_observation_causality",
]
