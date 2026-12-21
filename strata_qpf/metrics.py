"""Multi-scale spatial & probabilistic verification metrics for REG-QPF-06H-v2.

Includes:
- 1 / 5 / 20 km Fractions Skill Score (FSS) with missing-data awareness
- Member-first equal-area zone aggregation + enforced multi-threshold monotonicity
- Brier Score (BS), Brier Skill Score (BSS)
- Almost-fair ensemble CRPS (ECMWF AIFS-CRPS, Lang et al. 2025/2026)
- Exact chaining-function extreme tail-weighted CRPS (twCRPS, >= 20 mm/h)
- P10-P90 prediction interval coverage and sharpness width
- Fixed false-alarm ceiling trigger threshold selection & frozen evaluation
- Paired weather-process block Bootstrap 95% confidence intervals
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Sequence

import numpy as np
from scipy.ndimage import uniform_filter

from strata_qpf.protocol import (
    AlertRecord,
    GroundTruthZoneEvent,
    ProtocolViolationError,
    compute_zone_areal_means,
    match_events_and_false_alarms,
)


def compute_fss(
    pred_field: np.ndarray,
    obs_field: np.ndarray,
    threshold_mm: float,
    scale_km: float,
    dx_km: float = 2.0,
) -> float:
    """Compute Fractions Skill Score (FSS) at neighborhood scale ``scale_km``.

    Missing pixels (``NaN`` in either ``pred_field`` or ``obs_field``) are excluded cleanly
    via valid-mask normalized box filtering rather than zero-imputation.
    """
    pred = np.asarray(pred_field, dtype=np.float64)
    obs = np.asarray(obs_field, dtype=np.float64)
    if pred.shape != obs.shape or pred.ndim < 2:
        raise ValueError(f"pred_field {pred.shape} and obs_field {obs.shape} must match and be >=2D")
    if dx_km <= 0 or scale_km <= 0:
        raise ValueError("dx_km and scale_km must be positive")

    # Odd neighborhood width in grid cells closest to scale_km / dx_km (minimum 1 pixel)
    raw_px = max(1.0, scale_km / dx_km)
    win_px = max(1, 2 * int(np.floor(raw_px / 2.0)) + 1) if raw_px >= 1.5 else 1

    lead_shape = pred.shape[:-2]
    n_slices = int(np.prod(lead_shape)) if lead_shape else 1
    p_flat = pred.reshape(n_slices, pred.shape[-2], pred.shape[-1])
    o_flat = obs.reshape(n_slices, obs.shape[-2], obs.shape[-1])

    fbs_num = 0.0
    fbs_ref = 0.0
    total_valid_cells = 0

    for idx in range(n_slices):
        valid = np.isfinite(p_flat[idx]) & np.isfinite(o_flat[idx])
        if not np.any(valid):
            continue
        p_bin = np.where(valid, (p_flat[idx] >= threshold_mm).astype(np.float64), 0.0)
        o_bin = np.where(valid, (o_flat[idx] >= threshold_mm).astype(np.float64), 0.0)
        v_flt = valid.astype(np.float64)

        if win_px == 1:
            f_p = p_bin[valid]
            f_o = o_bin[valid]
        else:
            v_den = uniform_filter(v_flt, size=win_px, mode="constant", cval=0.0)
            p_num = uniform_filter(p_bin, size=win_px, mode="constant", cval=0.0)
            o_num = uniform_filter(o_bin, size=win_px, mode="constant", cval=0.0)
            keep = valid & (v_den > 1e-8)
            if not np.any(keep):
                continue
            f_p = p_num[keep] / v_den[keep]
            f_o = o_num[keep] / v_den[keep]

        fbs_num += float(np.sum((f_p - f_o) ** 2))
        fbs_ref += float(np.sum(f_p**2 + f_o**2))
        total_valid_cells += int(f_p.size)

    if total_valid_cells == 0:
        return float("nan")
    if fbs_ref <= 1e-12:
        # Both forecast and observation have zero exceedances everywhere -> perfect skill 1.0
        return 1.0
    return float(1.0 - fbs_num / fbs_ref)


def compute_multiscale_fss(
    pred_field: np.ndarray,
    obs_field: np.ndarray,
    thresholds_mm: Sequence[float] = (10.0, 20.0, 30.0),
    scales_km: Sequence[float] = (1.0, 5.0, 20.0),
    dx_km: float = 2.0,
) -> dict[str, float]:
    """Compute FSS across all (threshold, neighborhood_scale) pairs."""
    out: dict[str, float] = {}
    for thr in thresholds_mm:
        for sc in scales_km:
            key = f"fss_{int(round(thr))}mm_{int(round(sc))}km"
            out[key] = compute_fss(pred_field, obs_field, threshold_mm=thr, scale_km=sc, dx_km=dx_km)
    return out


def enforce_probability_monotonicity(probs: np.ndarray) -> np.ndarray:
    """Enforce non-increasing exceedance probabilities along the last axis (sorted ascending thresholds).

    Guarantees ``P(Z >= tau_1) >= P(Z >= tau_2) >= ...`` and clips to ``[0.0, 1.0]``.
    """
    clipped = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    return np.minimum.accumulate(clipped, axis=-1)


def count_monotonicity_violations(probs: np.ndarray, tol: float = 1e-9) -> int:
    """Count occurrences where ``P(>= tau_{k+1}) > P(>= tau_k) + tol``."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.shape[-1] <= 1:
        return 0
    diffs = arr[..., 1:] - arr[..., :-1]
    valid = np.isfinite(diffs)
    return int(np.sum(diffs[valid] > tol))


@dataclass(frozen=True)
class ZoneEnsemblePrediction:
    """Member-first aggregated zone ensemble distribution."""

    member_zone_means: np.ndarray  # [..., M, N_zones]
    exceedance_probs: np.ndarray  # [..., N_zones, N_thresholds]
    quantiles: np.ndarray  # [..., N_zones, N_quantiles]
    valid_area_fraction: np.ndarray  # [..., N_zones]
    degraded: np.ndarray  # [..., N_zones]
    thresholds_mm: tuple[float, ...]
    quantile_levels: tuple[float, ...]


def aggregate_zone_ensemble(
    ensemble_fields: np.ndarray,
    zone_ids: np.ndarray,
    num_zones: int,
    pixel_weights: np.ndarray | None = None,
    thresholds_mm: Sequence[float] = (10.0, 20.0, 30.0),
    quantile_levels: Sequence[float] = (0.10, 0.50, 0.90),
    min_valid_fraction: float = 0.70,
) -> ZoneEnsemblePrediction:
    """Aggregate each ensemble member's areal rainfall FIRST, then derive zone probabilities & quantiles.

    Input ``ensemble_fields`` has shape ``[..., M, H, W]`` where ``M`` is the member axis (-3).
    Strictly forbids averaging pixel-level exceedance probabilities (Issue #4 Section 5.3).
    """
    ens = np.asarray(ensemble_fields, dtype=np.float64)
    if ens.ndim < 3:
        raise ValueError("ensemble_fields must have shape [..., M, H, W]")

    sorted_thr = tuple(sorted(float(t) for t in thresholds_mm))
    q_levels = tuple(float(q) for q in quantile_levels)

    agg = compute_zone_areal_means(
        ens,
        zone_ids=zone_ids,
        num_zones=num_zones,
        pixel_weights=pixel_weights,
        min_valid_fraction=min_valid_fraction,
        forbid_negative=True,
    )
    # agg.zone_means has shape [..., M, N_zones]
    member_means = agg.zone_means
    # Zone is degraded if any member is degraded (or take min valid fraction across members)
    valid_frac = np.min(agg.valid_area_fraction, axis=-2)
    degraded = np.any(agg.degraded, axis=-2)

    probs_list = []
    for thr in sorted_thr:
        # Exceedance across member axis (-2)
        exceed = (member_means >= thr).astype(np.float64)
        p_thr = np.mean(exceed, axis=-2)
        p_thr = np.where(degraded, np.nan, p_thr)
        probs_list.append(p_thr)
    raw_probs = np.stack(probs_list, axis=-1)
    # Explicitly enforce monotonicity on finite entries
    finite_rows = ~degraded
    mono_probs = raw_probs.copy()
    if np.any(finite_rows):
        mono_probs[finite_rows] = enforce_probability_monotonicity(raw_probs[finite_rows])

    # Compute quantiles across member axis (-2)
    safe_members = np.where(np.isfinite(member_means), member_means, 0.0)
    q_vals = np.quantile(safe_members, q=q_levels, axis=-2)
    # np.quantile puts quantile axis at 0 -> move to last axis [..., N_zones, N_quantiles]
    quantiles = np.moveaxis(q_vals, 0, -1)
    quantiles = np.where(degraded[..., None], np.nan, quantiles)

    return ZoneEnsemblePrediction(
        member_zone_means=member_means,
        exceedance_probs=mono_probs,
        quantiles=quantiles,
        valid_area_fraction=valid_frac,
        degraded=degraded,
        thresholds_mm=sorted_thr,
        quantile_levels=q_levels,
    )


def brier_score(probs: np.ndarray, obs_binary: np.ndarray) -> float:
    """Mean Brier score over finite entries."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(obs_binary, dtype=np.float64)
    valid = np.isfinite(p) & np.isfinite(y)
    if not np.any(valid):
        return float("nan")
    return float(np.mean((p[valid] - y[valid]) ** 2))


def brier_skill_score(
    probs: np.ndarray,
    obs_binary: np.ndarray,
    climatology_prob: float | np.ndarray,
) -> float:
    """Brier Skill Score relative to training climatology."""
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(obs_binary, dtype=np.float64)
    c = np.broadcast_to(np.asarray(climatology_prob, dtype=np.float64), p.shape)
    valid = np.isfinite(p) & np.isfinite(y) & np.isfinite(c)
    if not np.any(valid):
        return float("nan")
    bs = float(np.mean((p[valid] - y[valid]) ** 2))
    bs_ref = float(np.mean((c[valid] - y[valid]) ** 2))
    if bs_ref <= 1e-12:
        return 1.0 if bs <= 1e-12 else 0.0
    return float(1.0 - bs / bs_ref)


def almost_fair_crps(
    ensemble: np.ndarray,
    obs: np.ndarray,
    alpha: float = 0.95,
    member_axis: int = -2,
) -> float:
    """Compute almost-fair ensemble CRPS (Lang et al. 2025/2026, ECMWF AIFS-CRPS).

    For M ensemble members x_{1:M} and observation y:
        CRPS_af(x, y) = (1/M) sum_m |x_m - y| - ((1 - eps) / (2 M (M - 1))) sum_{m,n} |x_m - x_n|
    where ``eps = (1 - alpha) / M``.
    - ``alpha = 1.0`` -> exact unbiased Fair CRPS.
    - ``alpha = 0.0`` -> standard empirical CRPS.
    - When ``M == 1``, reduces to MAE ``|x_1 - y|``.
    Computed in exact ``O(M log M)`` time via sorted order statistics.
    """
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must lie in [0.0, 1.0]")
    ens = np.moveaxis(np.asarray(ensemble, dtype=np.float64), member_axis, -1)
    y = np.asarray(obs, dtype=np.float64)
    if ens.shape[:-1] != y.shape:
        raise ValueError(
            f"Ensemble shape without member axis {ens.shape[:-1]} must match obs shape {y.shape}"
        )

    valid = np.isfinite(y) & np.all(np.isfinite(ens), axis=-1)
    if not np.any(valid):
        return float("nan")

    x_val = ens[valid]  # [N_valid, M]
    y_val = y[valid]  # [N_valid]
    m_count = x_val.shape[-1]

    mae_term = np.mean(np.abs(x_val - y_val[:, None]), axis=-1)
    if m_count == 1:
        return float(np.mean(mae_term))

    x_sorted = np.sort(x_val, axis=-1)
    ranks = 2.0 * np.arange(m_count, dtype=np.float64) - m_count + 1.0
    # sum_{m,n} |x_m - x_n| = 2 * sum_{k=0}^{M-1} (2k - M + 1) x_(k)
    pairwise_abs_sum = 2.0 * np.sum(x_sorted * ranks[None, :], axis=-1)
    eps = (1.0 - alpha) / float(m_count)
    spread_term = ((1.0 - eps) / (2.0 * m_count * (m_count - 1.0))) * pairwise_abs_sum
    return float(np.mean(np.maximum(0.0, mae_term - spread_term)))


def threshold_weighted_crps(
    ensemble: np.ndarray,
    obs: np.ndarray,
    threshold_mm: float = 20.0,
    extreme_weight: float = 4.0,
    alpha: float = 0.95,
    member_axis: int = -2,
) -> float:
    """Exact threshold-weighted almost-fair CRPS (twCRPS) emphasizing extreme tails ``>= threshold_mm``.

    Uses the strictly proper piecewise-linear chaining antiderivative (Allen et al. 2023;
    Gneiting & Ranjan 2011) for weight ``w(z) = 1 + (extreme_weight - 1) * I(z >= threshold_mm)``:
        ``v(z) = z + (extreme_weight - 1) * max(0, z - threshold_mm)``.
    """
    if extreme_weight < 1.0:
        raise ValueError("extreme_weight must be >= 1.0")
    ens = np.asarray(ensemble, dtype=np.float64)
    y = np.asarray(obs, dtype=np.float64)
    chained_ens = ens + (extreme_weight - 1.0) * np.maximum(0.0, ens - threshold_mm)
    chained_obs = y + (extreme_weight - 1.0) * np.maximum(0.0, y - threshold_mm)
    return almost_fair_crps(chained_ens, chained_obs, alpha=alpha, member_axis=member_axis)


def interval_coverage_and_width(
    lower: np.ndarray,
    upper: np.ndarray,
    obs: np.ndarray,
) -> dict[str, float]:
    """Compute empirical prediction interval coverage and mean sharpness width (e.g. P10-P90)."""
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    y = np.asarray(obs, dtype=np.float64)
    valid = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(y)
    if not np.any(valid):
        return {"coverage": float("nan"), "mean_width_mm": float("nan")}
    if np.any(hi[valid] < lo[valid] - 1e-7):
        raise ProtocolViolationError("Prediction interval upper quantile is below lower quantile")
    inside = (y[valid] >= lo[valid] - 1e-9) & (y[valid] <= hi[valid] + 1e-9)
    width = hi[valid] - lo[valid]
    return {
        "coverage": float(np.mean(inside)),
        "mean_width_mm": float(np.mean(width)),
    }


def _build_alerts_for_threshold(
    prob_matrix: np.ndarray,
    degraded_matrix: np.ndarray,
    issue_times_utc: Sequence[datetime],
    publish_times_utc: Sequence[datetime],
    target_starts_utc: Sequence[Sequence[datetime]],
    target_ends_utc: Sequence[Sequence[datetime]],
    trigger_threshold: float,
) -> list[AlertRecord]:
    """Convert ``[N_issues, N_leads, N_zones]`` probability matrix into ``AlertRecord`` list."""
    n_issues, n_leads, n_zones = prob_matrix.shape
    alerts: list[AlertRecord] = []
    for i in range(n_issues):
        iss_dt = issue_times_utc[i]
        pub_dt = publish_times_utc[i]
        for k in range(n_leads):
            t_start = target_starts_utc[i][k]
            t_end = target_ends_utc[i][k]
            scores = prob_matrix[i, k]
            deg = degraded_matrix[i, k]
            trig_zones = np.flatnonzero((~deg) & np.isfinite(scores) & (scores >= trigger_threshold))
            for z in trig_zones:
                alerts.append(
                    AlertRecord(
                        issue_time_utc=iss_dt,
                        publish_time_utc=pub_dt,
                        zone_id=int(z),
                        target_start_utc=t_start,
                        target_end_utc=t_end,
                        triggered=True,
                        score=float(scores[z]),
                        degraded=False,
                    )
                )
    return alerts


def select_trigger_threshold_for_fa_ceiling(
    prob_matrix: np.ndarray,
    degraded_matrix: np.ndarray,
    events: Sequence[GroundTruthZoneEvent],
    issue_times_utc: Sequence[datetime],
    publish_times_utc: Sequence[datetime],
    target_starts_utc: Sequence[Sequence[datetime]],
    target_ends_utc: Sequence[Sequence[datetime]],
    total_zone_hours: float,
    max_fa_per_zone_30d: float = 2.0,
    min_timely_lead_minutes: float = 25.0,
    candidate_grid_size: int = 41,
) -> dict[str, object]:
    """Fit probability trigger threshold ONLY on selection split subject to FA ceiling."""
    finite_scores = prob_matrix[np.isfinite(prob_matrix) & (~degraded_matrix)]
    if finite_scores.size == 0:
        return {"selected_threshold": 1.0, "selection_timely_hit_rate": 0.0, "selection_fa_30d": 0.0}

    grid = np.unique(
        np.concatenate(
            [
                np.linspace(0.05, 0.95, candidate_grid_size),
                np.quantile(finite_scores, np.linspace(0.50, 0.995, 25)),
                np.array([0.999, 1.01]),
            ]
        )
    )
    best_thr = 1.01
    best_hit = -1.0
    best_fa = 0.0

    for thr in sorted(grid, reverse=True):
        alerts = _build_alerts_for_threshold(
            prob_matrix=prob_matrix,
            degraded_matrix=degraded_matrix,
            issue_times_utc=issue_times_utc,
            publish_times_utc=publish_times_utc,
            target_starts_utc=target_starts_utc,
            target_ends_utc=target_ends_utc,
            trigger_threshold=float(thr),
        )
        res = match_events_and_false_alarms(
            events=events,
            alerts=alerts,
            total_zone_hours=total_zone_hours,
            min_timely_lead_minutes=min_timely_lead_minutes,
        )
        fa_rate = float(res["false_alarms_per_zone_per_30d"])
        hit_rate = float(res["timely_hit_rate"])
        if fa_rate <= max_fa_per_zone_30d + 1e-9:
            if hit_rate > best_hit + 1e-12 or (abs(hit_rate - best_hit) <= 1e-12 and thr > best_thr):
                best_hit = hit_rate
                best_thr = float(thr)
                best_fa = fa_rate

    return {
        "selected_threshold": float(best_thr),
        "selection_timely_hit_rate": max(0.0, float(best_hit)),
        "selection_fa_per_zone_30d": float(best_fa),
    }


def evaluate_frozen_alerts(
    prob_matrix: np.ndarray,
    degraded_matrix: np.ndarray,
    events: Sequence[GroundTruthZoneEvent],
    issue_times_utc: Sequence[datetime],
    publish_times_utc: Sequence[datetime],
    target_starts_utc: Sequence[Sequence[datetime]],
    target_ends_utc: Sequence[Sequence[datetime]],
    total_zone_hours: float,
    frozen_trigger_threshold: float,
    min_timely_lead_minutes: float = 25.0,
) -> dict[str, object]:
    """Evaluate alerts on an independent split using a frozen trigger threshold."""
    alerts = _build_alerts_for_threshold(
        prob_matrix=prob_matrix,
        degraded_matrix=degraded_matrix,
        issue_times_utc=issue_times_utc,
        publish_times_utc=publish_times_utc,
        target_starts_utc=target_starts_utc,
        target_ends_utc=target_ends_utc,
        trigger_threshold=frozen_trigger_threshold,
    )
    summary = match_events_and_false_alarms(
        events=events,
        alerts=alerts,
        total_zone_hours=total_zone_hours,
        min_timely_lead_minutes=min_timely_lead_minutes,
    )
    summary["frozen_trigger_threshold"] = float(frozen_trigger_threshold)
    return summary


def paired_process_bootstrap_ci(
    candidate_by_process: Sequence[float] | np.ndarray,
    reference_by_process: Sequence[float] | np.ndarray,
    num_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Paired block Bootstrap 95% confidence interval over complete weather processes.

    Computes the distribution of ``mean(candidate - reference)`` by resampling weather processes
    with replacement ``num_resamples`` times (Issue #4 Section 3.3.5).
    """
    cand = np.asarray(candidate_by_process, dtype=np.float64)
    ref = np.asarray(reference_by_process, dtype=np.float64)
    if cand.shape != ref.shape or cand.ndim != 1:
        raise ValueError("candidate_by_process and reference_by_process must be 1D arrays of equal length")
    valid = np.isfinite(cand) & np.isfinite(ref)
    diffs = cand[valid] - ref[valid]
    n_proc = diffs.size
    if n_proc == 0:
        return {
            "n_processes": 0,
            "mean_diff": float("nan"),
            "ci_lower": float("nan"),
            "ci_upper": float("nan"),
        }
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_proc, size=(num_resamples, n_proc))
    boot_means = np.mean(diffs[idx], axis=1)
    alpha_tail = 0.5 * (1.0 - confidence)
    lo, hi = np.quantile(boot_means, [alpha_tail, 1.0 - alpha_tail])
    return {
        "n_processes": int(n_proc),
        "mean_diff": float(np.mean(diffs)),
        "ci_lower": float(lo),
        "ci_upper": float(hi),
    }
