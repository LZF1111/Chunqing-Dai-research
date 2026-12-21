"""Comprehensive standard-library unittest suite for Issue #4 REG-QPF-06H-v2 & Single-Card RTX 5090 STRATA-Lite.

Covers:
1. Issue #4 mandatory 5 boundary cases:
   (a) Cross-midnight UTC target window construction
   (b) Misaligned NWP accumulation window interception (0-6h acc vs 5-6h acc)
   (c) Late-arriving observation (`available_at > T`) & unpublished NWP (`available_at > T`) interception
   (d) Repeat alert reminders on same zone + same event deduplicated to FIRST hit only + 2-window event/FA merging
   (e) Severe radar missingness (`NaN`) never imputed to `0.0` and returning explicit `degraded=True` flag
2. 0-1h sliding-window (`sliding_30m`) positive warning lead-time fix vs v1.0 `hourly_aligned` negative lead time
3. STRATA overlapping spatial Tile extraction + 2D raised-cosine seamless stitching (< 1e-6 error on constant & smooth gradient fields) + train-only oversampling guard
4. Member-first equal-area zone aggregation & multi-threshold probability monotonicity (`P(>=10) >= P(>=20) >= P(>=30)`)
5. Almost-fair CRPS, chaining-function extreme `twCRPS`, and multi-scale (1/5/20 km) FSS exactness
6. End-to-end synthetic Meta-Case pipeline (L0 HRRR vs L1 latency-gap fusion ablation -> SHA-256 provenance -> Gate rejects synthetic promotion without `--smoke-only` and passes `--smoke-only` without polluting official best files)
7. `model_5090.py` & `train_5090.py` bytecode compilation, neural class surface audit, and RTX 5090 32 GB VRAM budget verification across all 3 presets
8. Existing P0 MODIS/AERONET AOD non-regression verification (`scripts/audit_project.py --compile`)
"""

from __future__ import annotations

import json
import py_compile
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from strata_qpf.gate import evaluate_strata_gate
from strata_qpf.metrics import (
    aggregate_zone_ensemble,
    almost_fair_crps,
    compute_multiscale_fss,
    count_monotonicity_violations,
    threshold_weighted_crps,
)
from strata_qpf.model_5090 import (
    AxialLatLonRoPE,
    FunctionalNoiseInjector,
    LocalNeighborhoodAttention2D,
    MultiScaleFairCRPSLoss,
    PatchDiTBlock,
    PixelDiTDealiasingDecoder,
    ResidualFlowMatchingWrapper,
    Strata5090Config,
    StrataLiteFGN5090,
    estimate_rtx5090_budget,
)
from strata_qpf.protocol import (
    AlertRecord,
    NWPForecastRecord,
    ObservationRecord,
    ProtocolViolationError,
    build_regular_zone_map,
    build_target_windows,
    compute_zone_areal_means,
    extract_zone_events,
    format_utc,
    match_events_and_false_alarms,
    parse_utc,
    validate_nwp_causality_and_window,
    validate_observation_causality,
)
from strata_qpf.runner import run_strata_experiment
from strata_qpf.synthetic_meta_case import generate_synthetic_meta_case
from strata_qpf.tiling import (
    cosine_window_2d,
    extract_overlapping_tiles,
    sample_local_training_tiles,
    stitch_overlapping_tiles,
)
from strata_qpf.train_5090 import main as train_5090_main


class TestProtocolAndMandatoryBoundaryCases(unittest.TestCase):
    """Verify Issue #4 mandatory 5 boundary cases and the 0-1h positive lead-time arithmetic fix."""

    def test_case1_cross_midnight_and_year_rollover_utc_windows(self) -> None:
        windows = build_target_windows(
            "2025-12-31T23:00:00Z",
            num_leads=6,
            mode="sliding_30m",
            publish_latency_minutes=2.0,
        )
        self.assertEqual(len(windows), 6)
        self.assertEqual(format_utc(windows[0].start_utc), "2025-12-31T23:30:00Z")
        self.assertEqual(format_utc(windows[0].end_utc), "2026-01-01T00:30:00Z")
        self.assertEqual(format_utc(windows[5].start_utc), "2026-01-01T04:30:00Z")
        self.assertEqual(format_utc(windows[5].end_utc), "2026-01-01T05:30:00Z")

        # Naive timestamps without explicit UTC must be rejected
        with self.assertRaises(ProtocolViolationError):
            build_target_windows("2025-05-26T23:00:00")

    def test_lead1_positive_lead_time_fix_vs_v1_negative_lead_time(self) -> None:
        # v1.0 hourly_aligned at T=05:00, published T_pub=05:05 -> Lead 1 [05:00, 06:00) has -5.0 min lead!
        v1_windows = build_target_windows(
            "2025-05-26T05:00:00Z",
            mode="hourly_aligned",
            publish_latency_minutes=5.0,
        )
        self.assertAlmostEqual(v1_windows[0].lead_minutes_from_publish, -5.0)

        # v2.0 sliding_30m at T=05:00, published T_pub=05:02..05:05 -> Lead 1 [05:30, 06:30) has +25..+28 min positive lead!
        v2_windows = build_target_windows(
            "2025-05-26T05:00:00Z",
            mode="sliding_30m",
            publish_latency_minutes=2.0,
        )
        self.assertAlmostEqual(v2_windows[0].lead_minutes_from_cutoff, 30.0)
        self.assertAlmostEqual(v2_windows[0].lead_minutes_from_publish, 28.0)
        self.assertGreaterEqual(v2_windows[0].lead_minutes_from_publish, 25.0)

    def test_case2_misaligned_nwp_accumulation_window_intercepted(self) -> None:
        # Exact reproduction of Issue #4 Section 3.1 example:
        # At T=05:00 UTC, 00Z cycle 5-6h acc matches [05:00, 06:00), whereas 0-6h acc MUST be rejected!
        target_win = build_target_windows("2025-05-26T05:00:00Z", mode="hourly_aligned")[0]
        valid_nwp = NWPForecastRecord(
            model_name="HRRR",
            cycle_time_utc=parse_utc("2025-05-26T00:00:00Z"),
            available_at_utc=parse_utc("2025-05-26T00:55:00Z"),
            acc_start_utc=parse_utc("2025-05-26T05:00:00Z"),
            acc_end_utc=parse_utc("2025-05-26T06:00:00Z"),
        )
        validate_nwp_causality_and_window(valid_nwp, "2025-05-26T05:00:00Z", target_win)

        misaligned_0_6h = NWPForecastRecord(
            model_name="HRRR",
            cycle_time_utc=parse_utc("2025-05-26T00:00:00Z"),
            available_at_utc=parse_utc("2025-05-26T00:55:00Z"),
            acc_start_utc=parse_utc("2025-05-26T00:00:00Z"),
            acc_end_utc=parse_utc("2025-05-26T06:00:00Z"),
        )
        with self.assertRaises(ProtocolViolationError):
            validate_nwp_causality_and_window(misaligned_0_6h, "2025-05-26T05:00:00Z", target_win)

    def test_case3_late_arriving_observation_and_unpublished_hrrr_intercepted(self) -> None:
        issue_t = "2025-05-26T05:00:00Z"
        # Valid observation: valid_end=04:50 <= 05:00, available_at=04:53 <= 05:00
        ok_obs = ObservationRecord(
            source="MRMS_PrecipRate",
            valid_start_utc=parse_utc("2025-05-26T04:40:00Z"),
            valid_end_utc=parse_utc("2025-05-26T04:50:00Z"),
            available_at_utc=parse_utc("2025-05-26T04:53:00Z"),
        )
        validate_observation_causality(ok_obs, issue_t)

        # Late-arriving observation: valid_end=04:55 <= 05:00, BUT available_at=05:04 > 05:00!
        late_obs = ObservationRecord(
            source="ASOS_SPECI",
            valid_start_utc=parse_utc("2025-05-26T04:50:00Z"),
            valid_end_utc=parse_utc("2025-05-26T04:55:00Z"),
            available_at_utc=parse_utc("2025-05-26T05:04:00Z"),
        )
        with self.assertRaises(ProtocolViolationError):
            validate_observation_causality(late_obs, issue_t)

        # Unpublished 05Z HRRR cycle (arrives at 05:52 > 05:00 due to 52-min operational latency)
        win = build_target_windows(issue_t, mode="sliding_30m")[0]
        unpub_hrrr = NWPForecastRecord(
            model_name="HRRR",
            cycle_time_utc=parse_utc("2025-05-26T05:00:00Z"),
            available_at_utc=parse_utc("2025-05-26T05:52:00Z"),
            acc_start_utc=win.start_utc,
            acc_end_utc=win.end_utc,
        )
        with self.assertRaises(ProtocolViolationError):
            validate_nwp_causality_and_window(unpub_hrrr, issue_t, win)

    def test_case4_repeat_reminders_count_first_hit_only_and_merge_events_and_fas(self) -> None:
        # 6 hourly windows in zone 7: [24, 15, 28, 4, 2, 26]
        # Because a single 1-hour dip (15 mm/h at index 1) does NOT reach 2 consecutive below-threshold hours,
        # windows 0..2 merge into Event 1 ([01:30, 04:30)); two quiet hours (4, 2) terminate Event 1;
        # window 5 ([06:30, 07:30)) forms Event 2!
        starts = [f"2025-05-26T0{h}:30:00Z" for h in range(1, 7)]
        ends = [f"2025-05-26T0{h}:30:00Z" for h in range(2, 8)]
        rains = [24.0, 15.0, 28.0, 4.0, 2.0, 26.0]
        events = extract_zone_events(
            zone_id=7,
            window_starts_utc=starts,
            window_ends_utc=ends,
            zone_rain_mm=rains,
            threshold_mm=20.0,
            process_id="P_test",
        )
        self.assertEqual(len(events), 2)
        self.assertEqual(format_utc(events[0].start_utc), "2025-05-26T01:30:00Z")
        self.assertEqual(format_utc(events[0].end_utc), "2025-05-26T04:30:00Z")
        self.assertAlmostEqual(events[0].peak_mm_hr, 28.0)
        self.assertEqual(format_utc(events[1].start_utc), "2025-05-26T06:30:00Z")

        # Issue 3 repeated alerts for Event 1 in zone 7 (at 01:02, 02:02, 03:02 UTC) + 2 adjacent FA alerts in zone 9
        alerts = [
            AlertRecord(
                issue_time_utc=parse_utc("2025-05-26T01:00:00Z"),
                publish_time_utc=parse_utc("2025-05-26T01:02:00Z"),
                zone_id=7,
                target_start_utc=parse_utc("2025-05-26T01:30:00Z"),
                target_end_utc=parse_utc("2025-05-26T02:30:00Z"),
                triggered=True,
                score=0.82,
            ),
            AlertRecord(
                issue_time_utc=parse_utc("2025-05-26T02:00:00Z"),
                publish_time_utc=parse_utc("2025-05-26T02:02:00Z"),
                zone_id=7,
                target_start_utc=parse_utc("2025-05-26T02:30:00Z"),
                target_end_utc=parse_utc("2025-05-26T03:30:00Z"),
                triggered=True,
                score=0.91,
            ),
            AlertRecord(
                issue_time_utc=parse_utc("2025-05-26T03:00:00Z"),
                publish_time_utc=parse_utc("2025-05-26T03:02:00Z"),
                zone_id=7,
                target_start_utc=parse_utc("2025-05-26T03:30:00Z"),
                target_end_utc=parse_utc("2025-05-26T04:30:00Z"),
                triggered=True,
                score=0.88,
            ),
            # Adjacent false alarms in dry zone 9 -> must merge into 1 continuous FA episode
            AlertRecord(
                issue_time_utc=parse_utc("2025-05-26T01:00:00Z"),
                publish_time_utc=parse_utc("2025-05-26T01:02:00Z"),
                zone_id=9,
                target_start_utc=parse_utc("2025-05-26T01:30:00Z"),
                target_end_utc=parse_utc("2025-05-26T02:30:00Z"),
                triggered=True,
                score=0.75,
            ),
            AlertRecord(
                issue_time_utc=parse_utc("2025-05-26T02:00:00Z"),
                publish_time_utc=parse_utc("2025-05-26T02:02:00Z"),
                zone_id=9,
                target_start_utc=parse_utc("2025-05-26T02:30:00Z"),
                target_end_utc=parse_utc("2025-05-26T03:30:00Z"),
                triggered=True,
                score=0.77,
            ),
        ]
        summary = match_events_and_false_alarms(
            events=events,
            alerts=alerts,
            total_zone_hours=720.0,
            min_timely_lead_minutes=25.0,
        )
        # Event 1 hit once (+28 min lead), 2 duplicate reminders ignored; Event 2 missed -> timely_hits = 1 / 2
        self.assertEqual(summary["timely_hits"], 1)
        self.assertEqual(summary["misses"], 1)
        self.assertEqual(summary["duplicate_reminders_ignored"], 2)
        self.assertAlmostEqual(summary["timely_hit_rate"], 0.5)
        self.assertEqual(summary["raw_false_alarm_alerts"], 2)
        self.assertEqual(summary["merged_false_alarm_episodes"], 1)
        self.assertAlmostEqual(summary["false_alarms_per_zone_per_30d"], 1.0)

    def test_case5_severe_missingness_never_zero_filled_and_flags_degraded(self) -> None:
        z_spec = build_regular_zone_map(height=10, width=10, dx_km=2.0, zone_size_km=10.0)
        # 4 zones of 5x5=25 pixels each
        field = np.zeros((10, 10), dtype=np.float64)
        # Zone 0 (top-left): measured dry 0.0 mm everywhere -> valid_fraction=1.0, mean=0.0, degraded=False
        # Zone 1 (top-right): 20% missing (5 NaNs), remaining 20 pixels = 30.0 mm -> mean MUST be 30.0 (NOT 24.0!)
        field[0, 5:10] = np.nan
        field[1:5, 5:10] = 30.0
        # Zone 2 (bottom-left): 60% missing (15 NaNs > 30% limit), remaining 10 pixels = 40.0 mm -> degraded=True, mean=NaN!
        field[5:8, 0:5] = np.nan
        field[8:10, 0:5] = 40.0

        res = compute_zone_areal_means(
            field,
            zone_ids=z_spec.zone_ids,
            num_zones=z_spec.num_zones,
            pixel_weights=z_spec.pixel_weights,
            min_valid_fraction=0.70,
        )
        self.assertFalse(res.degraded[0])
        self.assertAlmostEqual(res.zone_means[0], 0.0)

        self.assertFalse(res.degraded[1])
        self.assertAlmostEqual(res.valid_area_fraction[1], 0.80)
        self.assertAlmostEqual(res.zone_means[1], 30.0)  # proves NaNs were NOT filled with 0!

        self.assertTrue(res.degraded[2])
        self.assertAlmostEqual(res.valid_area_fraction[2], 0.40)
        self.assertTrue(np.isnan(res.zone_means[2]))


class TestStrataTilingAndMetrics(unittest.TestCase):
    """Verify STRATA overlapping-tile cosine blending, member-first aggregation, and CRPS/twCRPS/FSS."""

    def test_overlapping_tile_cosine_stitching_constant_and_gradient_error_below_1e6(self) -> None:
        h, w = 384, 384
        const_field = np.full((2, 3, h, w), 17.42, dtype=np.float64)
        tiles_c, coords = extract_overlapping_tiles(const_field, tile_size=128, overlap=0.25)
        self.assertEqual(len(coords), 16)
        recon_c = stitch_overlapping_tiles(tiles_c, coords, const_field.shape, overlap=0.25)
        err_const = float(np.max(np.abs(recon_c - const_field)))
        self.assertLess(err_const, 1e-6)

        yy, xx = np.meshgrid(np.linspace(0.0, 1.0, h), np.linspace(0.0, 1.0, w), indexing="ij")
        grad_field = (25.0 * yy + 14.0 * xx + 6.0 * np.sin(2.0 * np.pi * xx) * np.cos(np.pi * yy))[None, :, :]
        tiles_g, coords_g = extract_overlapping_tiles(grad_field, tile_size=128, overlap=0.25)
        recon_g = stitch_overlapping_tiles(tiles_g, coords_g, grad_field.shape, overlap=0.25)
        err_grad = float(np.max(np.abs(recon_g - grad_field)))
        self.assertLess(err_grad, 1e-6)

        win = cosine_window_2d(128, overlap=0.25)
        self.assertEqual(win.shape, (128, 128))
        self.assertAlmostEqual(float(win[64, 64]), 1.0)
        self.assertLess(float(win[0, 0]), 0.01)

    def test_local_tile_extreme_oversampling_train_only_guard(self) -> None:
        x = np.ones((4, 3, 64, 64), dtype=np.float32)
        y = np.zeros((4, 2, 64, 64), dtype=np.float32)
        y[3, 0, 32:64, 32:64] = 45.0  # localized extreme core in case 3

        sampled = sample_local_training_tiles(
            x, y, split="train", tile_size=32, num_tiles=40, extreme_oversample_weight=8.0, seed=7
        )
        self.assertEqual(sampled["inputs"].shape, (40, 3, 32, 32))
        # Validation / test oversampling must raise ProtocolViolationError
        with self.assertRaises(ProtocolViolationError):
            sample_local_training_tiles(x, y, split="validation", tile_size=32, extreme_oversample_weight=3.0)

    def test_member_first_areal_aggregation_and_monotonicity(self) -> None:
        # 2 ensemble members on a single 10x10 km zone (5x5 pixels):
        # Member 0 hits left half with 36 mm, right half 0 mm -> areal mean = 18.0 mm (< 20 mm!)
        # Member 1 hits right half with 36 mm, left half 0 mm -> areal mean = 18.0 mm (< 20 mm!)
        # True zone areal exceedance P(zone_mean >= 20) = 0.0!
        # (Whereas forbidden pixel-probability averaging would falsely yield 0.5 on every pixel -> 0.5!)
        z_spec = build_regular_zone_map(5, 5, dx_km=2.0, zone_size_km=10.0)
        ens = np.zeros((1, 2, 5, 5), dtype=np.float64)
        ens[0, 0, :, :2] = 36.0
        ens[0, 1, :, 3:] = 36.0

        agg = aggregate_zone_ensemble(
            ens,
            zone_ids=z_spec.zone_ids,
            num_zones=z_spec.num_zones,
            pixel_weights=z_spec.pixel_weights,
            thresholds_mm=(10.0, 20.0, 30.0),
        )
        # 2 columns of 36 mm out of 5 columns -> areal mean = 14.4 mm -> P(>=10)=1.0, P(>=20)=0.0, P(>=30)=0.0
        self.assertAlmostEqual(float(agg.exceedance_probs[0, 0, 0]), 1.0)
        self.assertAlmostEqual(float(agg.exceedance_probs[0, 0, 1]), 0.0)
        self.assertAlmostEqual(float(agg.exceedance_probs[0, 0, 2]), 0.0)
        self.assertEqual(count_monotonicity_violations(agg.exceedance_probs), 0)

    def test_almost_fair_crps_twcrps_and_multiscale_fss_exactness(self) -> None:
        obs = np.array([[0.0, 12.0, 35.0]], dtype=np.float64)
        perfect_ens = np.repeat(obs[:, None, :], repeats=8, axis=1)
        self.assertAlmostEqual(almost_fair_crps(perfect_ens, obs, alpha=1.0, member_axis=1), 0.0, places=12)
        self.assertAlmostEqual(
            threshold_weighted_crps(perfect_ens, obs, threshold_mm=20.0, extreme_weight=4.0, alpha=1.0, member_axis=1),
            0.0,
            places=12,
        )

        # Under-predicting the 35 mm/h extreme core by 10 mm/h must incur larger twCRPS than standard CRPS
        under_ens = perfect_ens.copy()
        under_ens[:, :, 2] = 25.0
        crps_val = almost_fair_crps(under_ens, obs, alpha=1.0, member_axis=1)
        twcrps_val = threshold_weighted_crps(
            under_ens, obs, threshold_mm=20.0, extreme_weight=4.0, alpha=1.0, member_axis=1
        )
        self.assertAlmostEqual(crps_val, 10.0 / 3.0, places=6)
        self.assertAlmostEqual(twcrps_val, 40.0 / 3.0, places=6)
        self.assertGreater(twcrps_val, crps_val)

        # Multi-scale FSS on a 3-pixel shifted squall line must increase monotonically from 1 km -> 5 km -> 20 km
        g_obs = np.zeros((30, 30), dtype=np.float64)
        g_pred = np.zeros((30, 30), dtype=np.float64)
        g_obs[:, 12:15] = 28.0
        g_pred[:, 15:18] = 28.0
        fss_perfect = compute_multiscale_fss(g_obs, g_obs, thresholds_mm=(20.0,), scales_km=(1.0, 5.0, 20.0), dx_km=2.0)
        self.assertAlmostEqual(fss_perfect["fss_20mm_1km"], 1.0)
        fss_shift = compute_multiscale_fss(g_pred, g_obs, thresholds_mm=(20.0,), scales_km=(1.0, 5.0, 20.0), dx_km=2.0)
        self.assertLess(fss_shift["fss_20mm_1km"], fss_shift["fss_20mm_5km"])
        self.assertLess(fss_shift["fss_20mm_5km"], fss_shift["fss_20mm_20km"])


class TestEndToEndMetaCasePipelineAnd5090Audit(unittest.TestCase):
    """Verify full synthetic meta-case ablation, scientific gate isolation, RTX 5090 budget, and P0 non-regression."""

    def test_end_to_end_synthetic_meta_case_ablation_and_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "meta_case"
            art_dir = tmp_path / "artifacts"
            trials_path = tmp_path / "strata_qpf_trials.jsonl"
            smoke_best = tmp_path / "strata_qpf_smoke_best.json"

            manifest = generate_synthetic_meta_case(data_dir, height=40, width=40, issues_per_process=3)
            self.assertEqual(manifest["dataset_kind"], "synthetic")

            res_hrrr = run_strata_experiment(
                model_name="hrrr_raw",
                data_dir=data_dir,
                hypothesis="L0 delayed operational HRRR baseline",
                experiment_id="trial_hrrr",
                artifact_root=art_dir,
                results_file=trials_path,
            )
            res_l1_p = run_strata_experiment(
                model_name="l1_hrrr_precip",
                data_dir=data_dir,
                hypothesis="L1 delayed HRRR precipitation only",
                experiment_id="trial_l1_precip",
                artifact_root=art_dir,
                results_file=trials_path,
            )
            res_l1_full = run_strata_experiment(
                model_name="l1_full_fusion",
                data_dir=data_dir,
                hypothesis="L1 full latency-gap MRMS+GOES+SFC+HRRR-env fusion",
                experiment_id="trial_l1_full",
                artifact_root=art_dir,
                results_file=trials_path,
            )

            m_hrrr = res_hrrr["metrics_payload"]["metrics"]
            m_l1p = res_l1_p["metrics_payload"]["metrics"]
            m_full = res_l1_full["metrics_payload"]["metrics"]

            # Verify monotonic physical ablation gain: HRRR -> L1_precip -> L1_full_fusion
            self.assertLess(m_l1p["zone_twcrps"], m_hrrr["zone_twcrps"])
            self.assertLess(m_full["zone_twcrps"], m_l1p["zone_twcrps"])
            self.assertGreater(m_full["bss_20mm"], m_hrrr["bss_20mm"])
            self.assertGreater(m_full["fss_20mm_20km"], m_hrrr["fss_20mm_20km"])
            self.assertGreater(m_full["timely_hit_rate"], m_hrrr["timely_hit_rate"])
            self.assertLessEqual(m_full["false_alarms_per_zone_per_30d"], 2.0)
            self.assertLess(m_full["paired_bootstrap_twcrps_diff_vs_hrrr"]["ci_upper"], 0.0)

            # Scientific gate MUST hard-reject synthetic dataset when smoke_only=False!
            hrrr_metrics_file = Path(res_hrrr["artifact_dir"]) / "metrics.json"
            full_metrics_file = Path(res_l1_full["artifact_dir"]) / "metrics.json"
            with self.assertRaises(ValueError):
                evaluate_strata_gate(
                    candidate_metrics_path=hrrr_metrics_file,
                    experiment_id="trial_hrrr",
                    best_path=tmp_path / "official_best.json",
                    initialize=True,
                    smoke_only=False,
                )

            # Under smoke_only=True, baseline initializes and L1_full_fusion promotes cleanly
            v_init = evaluate_strata_gate(
                candidate_metrics_path=hrrr_metrics_file,
                experiment_id="trial_hrrr",
                best_path=smoke_best,
                initialize=True,
                smoke_only=True,
            )
            self.assertTrue(v_init["accepted"])

            v_prom = evaluate_strata_gate(
                candidate_metrics_path=full_metrics_file,
                experiment_id="trial_l1_full",
                best_path=smoke_best,
                smoke_only=True,
            )
            self.assertTrue(v_prom["accepted"])
            self.assertEqual(v_prom["status"], "accepted")

            # Verify repo official best files were never touched
            self.assertFalse((REPO_ROOT / "results" / "best.json").exists())
            self.assertFalse((REPO_ROOT / "results" / "strata_qpf_best.json").exists())

    def test_rtx5090_compile_surface_and_32gb_vram_budget(self) -> None:
        for py_path in sorted((REPO_ROOT / "strata_qpf").glob("*.py")):
            py_compile.compile(str(py_path), doraise=True)

        # Verify all STRATA + FGN + Flow Matching neural module classes are top-level defined
        for cls in (
            AxialLatLonRoPE,
            LocalNeighborhoodAttention2D,
            FunctionalNoiseInjector,
            PatchDiTBlock,
            PixelDiTDealiasingDecoder,
            StrataLiteFGN5090,
            MultiScaleFairCRPSLoss,
            ResidualFlowMatchingWrapper,
        ):
            self.assertTrue(callable(cls))

        for preset in ("tiny_smoke", "rtx5090_base", "rtx5090_large"):
            cfg = Strata5090Config.from_preset(preset)
            budget = estimate_rtx5090_budget(cfg)
            self.assertTrue(budget["fits_rtx5090_32gb"], msg=f"{preset} exceeded 32 GB: {budget}")
            self.assertTrue(budget["within_safety_ceiling_28p5gb"], msg=f"{preset} exceeded 28.5 GB: {budget}")

        base_budget = estimate_rtx5090_budget(Strata5090Config.from_preset("rtx5090_base"))
        self.assertGreater(base_budget["parameter_counts"]["total_millions"], 70.0)
        self.assertLess(base_budget["parameter_counts"]["total_millions"], 115.0)
        self.assertLess(base_budget["vram_breakdown_gb"]["total_peak_training_vram_gb"], 24.0)

        # Verify train_5090 CLI --mode budget exits 0 cleanly
        rc = train_5090_main(["--preset", "rtx5090_base", "--mode", "budget"])
        self.assertEqual(rc, 0)

    def test_p0_aod_non_regression_audit(self) -> None:
        completed = subprocess.run(
            [sys.executable, str(REPO_ROOT / "scripts" / "audit_project.py"), "--compile"],
            cwd=REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, msg=completed.stderr or completed.stdout)
        report = json.loads(completed.stdout)
        self.assertEqual(report["status"], "passed")


if __name__ == "__main__":
    unittest.main()
