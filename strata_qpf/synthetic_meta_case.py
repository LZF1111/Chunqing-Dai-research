"""Physics-inspired synthetic Meta-Case generator for REG-QPF-06H-v2 (Issue #4).

Strictly tagged ``dataset_kind="synthetic"`` with SHA-256 split hashes in ``manifest.json``.
Designed to verify:
1. Causal HRRR 45-90 min latency gap vs real-time [T-60m, T] multi-source observations.
2. Four convective regimes:
   - ``CI``: Isolated Convective Initiation inside the HRRR latency gap (delayed HRRR misses
     precipitation trigger, but HRRR CAPE is high while real-time GOES-R C13 rapid cloud-top
     cooling ΔTb/Δt, surface moisture convergence, and nascent MRMS intensification signal initiation).
   - ``MCS``: Fast-moving organized squall line where delayed HRRR suffers a 20-32 km phase lag,
     corrected by 60-min MRMS advection + surface cold-pool pressure jump ΔP.
   - ``stratiform``: Widespread moderate stratiform rain (6-14 mm/h) testing false-alarm discipline
     at >= 20 mm/h when CAPE and cooling rates are weak.
   - ``radar_missing``: Severe radar beam blockage / outage (35-55% NaN pixels) testing
     non-zero-imputation and explicit ``degraded`` flagging.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np

from strata_qpf.protocol import (
    NWPForecastRecord,
    ObservationRecord,
    build_regular_zone_map,
    build_target_windows,
    compute_zone_areal_means,
    format_utc,
    sha256_file,
    validate_nwp_causality_and_window,
    validate_observation_causality,
)

CHANNEL_NAMES: tuple[str, ...] = (
    "mrms_r_m50",
    "mrms_r_m40",
    "mrms_r_m30",
    "mrms_r_m20",
    "mrms_r_m10",
    "mrms_r_m00",
    "mrms_trend_30m",
    "goes_tb_c13_k",
    "goes_cooling_rate_k_30m",
    "sfc_convergence_1e4",
    "sfc_dewpoint_change_k",
    "sfc_pressure_jump_hpa",
    "hrrr_sbcape_j_kg",
    "hrrr_sbcin_j_kg",
    "hrrr_shear_0_6km_m_s",
    "hrrr_moisture_flux_850",
    "hrrr_lapse_rate_700_500",
    "hrrr_staleness_min",
    "terrain_elevation_m",
    "valid_obs_mask",
)


def _gaussian_blob(
    yy: np.ndarray,
    xx: np.ndarray,
    cy: float,
    cx: float,
    sigma_y: float,
    sigma_x: float,
    angle_rad: float = 0.0,
) -> np.ndarray:
    dy = yy - cy
    dx = xx - cx
    ca = float(np.cos(angle_rad))
    sa = float(np.sin(angle_rad))
    ry = ca * dy + sa * dx
    rx = -sa * dy + ca * dx
    return np.exp(-0.5 * ((ry / sigma_y) ** 2 + (rx / sigma_x) ** 2))


def _simulate_single_process(
    rng: np.random.Generator,
    process_id: str,
    regime: str,
    base_time_utc: datetime,
    issues_per_process: int,
    height: int,
    width: int,
    dx_km: float,
    window_mode: str,
    publish_latency_minutes: float,
) -> dict[str, Any]:
    yy, xx = np.meshgrid(
        np.arange(height, dtype=np.float64) * dx_km,
        np.arange(width, dtype=np.float64) * dx_km,
        indexing="ij",
    )
    dom_y = height * dx_km
    dom_x = width * dx_km

    # Smooth terrain elevation [150m .. 650m] sloping west-to-east across Southern Great Plains
    terrain = 600.0 - 350.0 * (xx / max(dom_x, 1.0)) + 50.0 * np.sin(2.0 * np.pi * yy / dom_y)

    # Storm kinematics (km / hr)
    vx = float(rng.uniform(10.0, 18.0))
    vy = float(rng.uniform(-6.0, 8.0))
    start_x = float(rng.uniform(0.18 * dom_x, 0.45 * dom_x))
    start_y = float(rng.uniform(0.25 * dom_y, 0.75 * dom_y))
    angle = float(rng.uniform(-0.5, 0.5))

    hrrr_latency_min = float(rng.choice([60.0, 75.0, 90.0]))
    num_leads = 6

    obs_list = []
    hrrr_lead_rain_list = []
    target_rain_list = []
    issue_times_str = []
    publish_times_str = []
    target_starts_str = []
    target_ends_str = []

    for step_idx in range(issues_per_process):
        issue_dt = base_time_utc + timedelta(hours=step_idx)
        windows = build_target_windows(
            issue_dt,
            num_leads=num_leads,
            mode=window_mode,
            publish_latency_minutes=publish_latency_minutes,
        )
        # Operational HRRR cycle available at issue_dt (e.g., 1 to 2 hours old due to 60-90 min latency)
        cycle_lag_hours = 1 if hrrr_latency_min <= 60.0 else 2
        hrrr_cycle_dt = issue_dt - timedelta(hours=cycle_lag_hours)
        hrrr_avail_dt = hrrr_cycle_dt + timedelta(minutes=min(55.0, hrrr_latency_min - 5.0))

        # Validate causal observation and NWP records strictly via protocol.py
        for m_back in range(6):
            obs_end = issue_dt - timedelta(minutes=10 * m_back)
            obs_start = obs_end - timedelta(minutes=10)
            validate_observation_causality(
                ObservationRecord(
                    source="MRMS_GOES_SFC",
                    valid_start_utc=obs_start,
                    valid_end_utc=obs_end,
                    available_at_utc=obs_end,
                ),
                issue_dt,
            )
        for win in windows:
            validate_nwp_causality_and_window(
                NWPForecastRecord(
                    model_name="HRRR_v4",
                    cycle_time_utc=hrrr_cycle_dt,
                    available_at_utc=hrrr_avail_dt,
                    acc_start_utc=win.start_utc,
                    acc_end_utc=win.end_utc,
                ),
                issue_dt,
                win,
            )

        t0_hr = float(step_idx)
        cx_now = start_x + vx * t0_hr
        cy_now = start_y + vy * t0_hr

        # Environmental thermodynamic fields from HRRR
        env_blob = _gaussian_blob(yy, xx, cy_now + 0.8 * vy, cx_now + 1.2 * vx, 34.0, 34.0, angle)
        if regime in ("CI", "radar_missing"):
            cape = 900.0 + 2400.0 * env_blob + rng.normal(0.0, 60.0, size=(height, width))
            cin = -25.0 + 15.0 * env_blob
            shear = 16.0 + 9.0 * env_blob
            mflux = 1.5 + 3.8 * env_blob
            lapse = 6.8 + 1.6 * env_blob
        elif regime == "MCS":
            cape = 1100.0 + 2100.0 * env_blob + rng.normal(0.0, 60.0, size=(height, width))
            cin = -30.0 + 18.0 * env_blob
            shear = 20.0 + 10.0 * env_blob
            mflux = 2.0 + 4.2 * env_blob
            lapse = 6.6 + 1.4 * env_blob
        else:  # stratiform
            cape = 150.0 + 220.0 * env_blob + rng.normal(0.0, 25.0, size=(height, width))
            cin = -90.0 + 10.0 * env_blob
            shear = 11.0 + 3.0 * env_blob
            mflux = 1.2 + 1.4 * env_blob
            lapse = 5.4 + 0.4 * env_blob

        cape = np.clip(cape, 0.0, 5000.0)
        shear = np.clip(shear, 0.0, 45.0)

        # Past 60-min MRMS 10-min sequence: t - 50m, -40m, -30m, -20m, -10m, 0m
        mrms_seq = []
        for idx_m, mins_ago in enumerate((50, 40, 30, 20, 10, 0)):
            dt_hr = -mins_ago / 60.0
            cx_m = cx_now + vx * dt_hr
            cy_m = cy_now + vy * dt_hr
            if regime in ("CI", "radar_missing"):
                # Rapid convective initiation in the last 30 minutes inside HRRR latency gap
                growth = 0.12 if mins_ago >= 30 else (0.35 if mins_ago == 20 else (0.65 if mins_ago == 10 else 1.0))
                cell = _gaussian_blob(yy, xx, cy_m, cx_m, 11.0, 11.0, angle)
                rain_rate = growth * 18.0 * cell
            elif regime == "MCS":
                line = _gaussian_blob(yy, xx, cy_m, cx_m, 26.0, 9.5, angle)
                rain_rate = 34.0 * line
            else:  # stratiform
                shield = _gaussian_blob(yy, xx, cy_m, cx_m, 38.0, 32.0, angle)
                rain_rate = 11.5 * shield
            rain_rate = np.maximum(0.0, rain_rate + rng.normal(0.0, 0.35, size=(height, width)))
            mrms_seq.append(rain_rate)

        mrms_trend_30m = (mrms_seq[-1] - mrms_seq[2]) * 2.0  # mm / hr^2

        # Real-time GOES-R C13 brightness temperature & 30-min cooling rate + surface mesonet jumps
        trigger_core = _gaussian_blob(yy, xx, cy_now + 0.35 * vy, cx_now + 0.35 * vx, 15.0, 15.0, angle)
        if regime in ("CI", "radar_missing"):
            cooling_rate = -26.0 * trigger_core + rng.normal(0.0, 0.8, size=(height, width))  # strong negative ΔTb
            goes_tb = 278.0 - 62.0 * trigger_core + rng.normal(0.0, 1.0, size=(height, width))
            sfc_conv = 4.8 * trigger_core + rng.normal(0.0, 0.25, size=(height, width))
            sfc_dtd = 3.4 * trigger_core + rng.normal(0.0, 0.2, size=(height, width))
            sfc_dp = 1.2 * trigger_core + rng.normal(0.0, 0.15, size=(height, width))
        elif regime == "MCS":
            mcs_front = _gaussian_blob(yy, xx, cy_now + 0.25 * vy, cx_now + 0.25 * vx, 28.0, 11.0, angle)
            cooling_rate = -16.0 * mcs_front + rng.normal(0.0, 0.8, size=(height, width))
            goes_tb = 275.0 - 70.0 * mcs_front + rng.normal(0.0, 1.0, size=(height, width))
            sfc_conv = 4.2 * mcs_front + rng.normal(0.0, 0.25, size=(height, width))
            sfc_dtd = 1.8 * mcs_front + rng.normal(0.0, 0.2, size=(height, width))
            sfc_dp = 3.6 * mcs_front + rng.normal(0.0, 0.2, size=(height, width))
        else:
            strat_cloud = _gaussian_blob(yy, xx, cy_now, cx_now, 40.0, 35.0, angle)
            cooling_rate = -2.2 * strat_cloud + rng.normal(0.0, 0.6, size=(height, width))
            goes_tb = 268.0 - 32.0 * strat_cloud + rng.normal(0.0, 1.0, size=(height, width))
            sfc_conv = 0.6 * strat_cloud + rng.normal(0.0, 0.2, size=(height, width))
            sfc_dtd = 0.3 * strat_cloud + rng.normal(0.0, 0.15, size=(height, width))
            sfc_dp = 0.3 * strat_cloud + rng.normal(0.0, 0.15, size=(height, width))

        # Target 6 hourly windows & delayed HRRR APCP forecast
        lead_targets = []
        lead_hrrr = []
        for k_idx, win in enumerate(windows):
            mid_hr = ((win.start_utc - issue_dt).total_seconds() + 1800.0) / 3600.0
            cx_k = cx_now + vx * mid_hr
            cy_k = cy_now + vy * mid_hr

            if regime in ("CI", "radar_missing"):
                # Storm matures strongly over leads 1-4 (26-44 mm/h), while delayed HRRR missed trigger (~3-7 mm/h)
                amp_true = 38.0 * float(np.exp(-0.08 * (mid_hr - 1.8) ** 2))
                true_core = _gaussian_blob(yy, xx, cy_k, cx_k, 13.5, 13.5, angle)
                y_rain = amp_true * true_core
                hrrr_rain = 5.5 * _gaussian_blob(yy, xx, cy_k - 8.0, cx_k - 12.0, 20.0, 20.0, angle)
            elif regime == "MCS":
                # Organized squall line (32-42 mm/h); delayed HRRR has a 24-30 km phase lag behind true gust front
                amp_true = 39.0 * float(np.exp(-0.04 * max(0.0, mid_hr - 2.0)))
                true_line = _gaussian_blob(yy, xx, cy_k, cx_k, 27.0, 11.0, angle)
                y_rain = amp_true * true_line
                lag_km = 26.0 * float(np.exp(-0.12 * mid_hr))
                hrrr_line = _gaussian_blob(yy, xx, cy_k - 0.4 * lag_km, cx_k - lag_km, 27.0, 12.0, angle)
                hrrr_rain = 0.88 * amp_true * hrrr_line
            else:  # stratiform
                # Moderate widespread rain peaking at 11-14 mm/h (< 20 mm/h primary threshold)
                shield_k = _gaussian_blob(yy, xx, cy_k, cx_k, 38.0, 32.0, angle)
                y_rain = 12.5 * shield_k
                hrrr_rain = 13.0 * _gaussian_blob(yy, xx, cy_k - 3.0, cx_k - 4.0, 38.0, 32.0, angle)

            y_rain = np.maximum(0.0, y_rain + rng.normal(0.0, 0.45, size=(height, width)))
            hrrr_rain = np.maximum(0.0, hrrr_rain + rng.normal(0.0, 0.35, size=(height, width)))
            lead_targets.append(y_rain)
            lead_hrrr.append(hrrr_rain)

        valid_mask = np.ones((height, width), dtype=np.float64)
        lead_targets_arr = np.stack(lead_targets, axis=0)
        mrms_stack = np.stack(mrms_seq, axis=0)

        if regime == "radar_missing":
            # Mask out northwest sector (40% of domain) with NaN to verify non-zero-imputation & degraded flags
            missing_sector = (yy < 0.62 * dom_y) & (xx < 0.65 * dom_x)
            valid_mask[missing_sector] = 0.0
            mrms_stack[:, missing_sector] = np.nan
            mrms_trend_30m = np.where(missing_sector, np.nan, mrms_trend_30m)
            # Ground-truth QPE in blocked radar sector also marked NaN where unobservable
            lead_targets_arr[:, missing_sector] = np.nan

        context_stack = np.stack(
            [
                mrms_stack[0],
                mrms_stack[1],
                mrms_stack[2],
                mrms_stack[3],
                mrms_stack[4],
                mrms_stack[5],
                mrms_trend_30m,
                goes_tb,
                cooling_rate,
                sfc_conv,
                sfc_dtd,
                sfc_dp,
                cape,
                cin,
                shear,
                mflux,
                lapse,
                np.full((height, width), hrrr_latency_min, dtype=np.float64),
                terrain,
                valid_mask,
            ],
            axis=0,
        )

        obs_list.append(context_stack.astype(np.float32))
        hrrr_lead_rain_list.append(np.stack(lead_hrrr, axis=0).astype(np.float32))
        target_rain_list.append(lead_targets_arr.astype(np.float32))
        issue_times_str.append(format_utc(issue_dt))
        publish_times_str.append(format_utc(windows[0].publish_time_utc))
        target_starts_str.append([format_utc(w.start_utc) for w in windows])
        target_ends_str.append([format_utc(w.end_utc) for w in windows])

    return {
        "context": np.stack(obs_list, axis=0),  # [N_iss, C=20, H, W]
        "hrrr_lead_qpf": np.stack(hrrr_lead_rain_list, axis=0),  # [N_iss, L=6, H, W]
        "target_qpe": np.stack(target_rain_list, axis=0),  # [N_iss, L=6, H, W]
        "process_ids": [process_id] * issues_per_process,
        "regimes": [regime] * issues_per_process,
        "issue_times_utc": issue_times_str,
        "publish_times_utc": publish_times_str,
        "target_starts_utc": target_starts_str,
        "target_ends_utc": target_ends_str,
    }


def generate_synthetic_meta_case(
    output_dir: Path,
    height: int = 40,
    width: int = 40,
    dx_km: float = 2.0,
    zone_size_km: float = 10.0,
    window_mode: str = "sliding_30m",
    publish_latency_minutes: float = 2.0,
    issues_per_process: int = 3,
    seed: int = 20261221,
) -> dict[str, Any]:
    """Generate deterministic multi-split synthetic Meta-Case archive and SHA-256 manifest.

    Splits generated with >= 24h (> 12h required) separation across calendar years:
    - ``train`` (2022-2023 warm seasons): 12 independent weather processes
    - ``calibration_prob`` (2024 May-Jun): 6 independent weather processes
    - ``calibration_select`` (2024 Jul-Aug): 6 independent weather processes
    - ``validation`` (2025 May-Jun): 8 independent weather processes
    - ``test`` (2025 Jul-Aug): 8 independent weather processes
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    zone_spec = build_regular_zone_map(height=height, width=width, dx_km=dx_km, zone_size_km=zone_size_km)
    rng = np.random.default_rng(seed)

    split_specs: dict[str, list[tuple[str, str, datetime]]] = {
        "train": [
            (f"train_p{idx:02d}", ("CI", "MCS", "stratiform", "CI", "MCS", "radar_missing")[idx % 6],
             datetime(2022 + idx // 6, 5 + (idx % 4), 2 + 2 * idx, 18, 0, tzinfo=timezone.utc))
            for idx in range(12)
        ],
        "calibration_prob": [
            (f"calprob_p{idx:02d}", ("CI", "MCS", "stratiform")[idx % 3],
             datetime(2024, 5, 3 + 3 * idx, 19, 0, tzinfo=timezone.utc))
            for idx in range(6)
        ],
        "calibration_select": [
            (f"calsel_p{idx:02d}", ("CI", "MCS", "stratiform")[idx % 3],
             datetime(2024, 7, 4 + 3 * idx, 20, 0, tzinfo=timezone.utc))
            for idx in range(6)
        ],
        "validation": [
            (f"val_p{idx:02d}", ("CI", "MCS", "stratiform", "CI", "MCS", "CI", "stratiform", "radar_missing")[idx],
             datetime(2025, 5, 2 + 3 * idx, 21, 0, tzinfo=timezone.utc))
            for idx in range(8)
        ],
        "test": [
            (f"test_p{idx:02d}", ("CI", "MCS", "stratiform", "CI", "MCS", "CI", "stratiform", "radar_missing")[idx],
             datetime(2025, 7, 2 + 3 * idx, 21, 0, tzinfo=timezone.utc))
            for idx in range(8)
        ],
    }

    split_hashes: dict[str, str] = {}
    split_counts: dict[str, dict[str, int]] = {}

    for split_name, proc_list in split_specs.items():
        contexts, hrrrs, targets = [], [], []
        proc_ids, regimes, iss_utc, pub_utc, t_starts, t_ends = [], [], [], [], [], []
        for proc_id, regime, base_dt in proc_list:
            sim = _simulate_single_process(
                rng=rng,
                process_id=proc_id,
                regime=regime,
                base_time_utc=base_dt,
                issues_per_process=issues_per_process,
                height=height,
                width=width,
                dx_km=dx_km,
                window_mode=window_mode,
                publish_latency_minutes=publish_latency_minutes,
            )
            contexts.append(sim["context"])
            hrrrs.append(sim["hrrr_lead_qpf"])
            targets.append(sim["target_qpe"])
            proc_ids.extend(sim["process_ids"])
            regimes.extend(sim["regimes"])
            iss_utc.extend(sim["issue_times_utc"])
            pub_utc.extend(sim["publish_times_utc"])
            t_starts.extend(sim["target_starts_utc"])
            t_ends.extend(sim["target_ends_utc"])

        target_arr = np.concatenate(targets, axis=0)
        zone_truth = compute_zone_areal_means(
            target_arr,
            zone_ids=zone_spec.zone_ids,
            num_zones=zone_spec.num_zones,
            pixel_weights=zone_spec.pixel_weights,
            min_valid_fraction=0.70,
        )

        split_path = output_dir / f"{split_name}.npz"
        np.savez_compressed(
            split_path,
            context=np.concatenate(contexts, axis=0),
            hrrr_lead_qpf=np.concatenate(hrrrs, axis=0),
            target_qpe=target_arr,
            zone_target_mm=zone_truth.zone_means.astype(np.float32),
            zone_valid_fraction=zone_truth.valid_area_fraction.astype(np.float32),
            zone_degraded=zone_truth.degraded,
            zone_ids=zone_spec.zone_ids,
            pixel_weights=zone_spec.pixel_weights.astype(np.float32),
            process_ids=np.asarray(proc_ids, dtype="U32"),
            regimes=np.asarray(regimes, dtype="U24"),
            issue_times_utc=np.asarray(iss_utc, dtype="U24"),
            publish_times_utc=np.asarray(pub_utc, dtype="U24"),
            target_starts_utc=np.asarray(t_starts, dtype="U24"),
            target_ends_utc=np.asarray(t_ends, dtype="U24"),
        )
        split_hashes[split_name] = sha256_file(split_path)
        split_counts[split_name] = {
            "n_processes": len(proc_list),
            "n_issues": int(target_arr.shape[0]),
            "n_Zones": int(zone_spec.num_zones),
        }

    manifest = {
        "benchmark_id": "REG-QPF-06H-v2",
        "protocol_version": "2.0.0",
        "dataset_kind": "synthetic",
        "warning": "Synthetic physics-inspired meta-case for software audit & feature-ablation verification only. Forbidden for real scientific promotion without --smoke-only.",
        "seed": seed,
        "grid": {
            "height": height,
            "width": width,
            "dx_km": dx_km,
            "zone_size_km": zone_size_km,
            "num_zones": zone_spec.num_zones,
        },
        "window_mode": window_mode,
        "publish_latency_minutes": publish_latency_minutes,
        "channel_names": list(CHANNEL_NAMES),
        "split_counts": split_counts,
        "split_sha256": split_hashes,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_meta_case_split(data_dir: Path, split_name: str) -> dict[str, np.ndarray]:
    """Load one verified split `.npz` dictionary from ``data_dir``."""
    path = Path(data_dir) / f"{split_name}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Meta-case split archive does not exist: {path}")
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}
