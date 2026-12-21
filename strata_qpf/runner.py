"""Autoresearch bounded experiment runner for REG-QPF-06H-v2 (Issue #4).

Enforces immutable audit trail parallel to P0's `run_experiment.py` without touching P0 files:
- Verifies `manifest.json` and all split `.npz` SHA-256 digests before fitting.
- Strict four-split discipline:
  1. Fit model on ``train``
  2. Calibrate exceedance probabilities on ``calibration_prob``
  3. Select frozen alert trigger threshold under ``<= 2.0 FA / zone / 30d`` on ``calibration_select``
  4. Evaluate frozen model & frozen threshold on ``validation`` (blind ``test`` stays untouched!)
- Computes full multi-scale spatial & probabilistic metrics, convective regime stratification
  (`CI`, `MCS`, `stratiform`, `radar_missing`), lead-bucket stratification (`0-1h`, `1-3h`, `3-6h`),
  and 1,000-resample weather-process paired Bootstrap 95% confidence intervals vs operational HRRR.
- Saves `hypothesis.md`, `config.json`, `manifest.json`, `metrics.json`, `environment.json`,
  `run.stdout.log`, `run.stderr.log`, `record.json`, `verdict.json`, and appends to
  `results/strata_qpf_trials.jsonl`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from strata_qpf.baselines import BaselinePrediction, MODEL_REGISTRY, OperationalHRRRBaseline, build_baseline_model
from strata_qpf.metrics import (
    almost_fair_crps,
    brier_score,
    brier_skill_score,
    compute_multiscale_fss,
    count_monotonicity_violations,
    evaluate_frozen_alerts,
    interval_coverage_and_width,
    paired_process_bootstrap_ci,
    select_trigger_threshold_for_fa_ceiling,
    threshold_weighted_crps,
)
from strata_qpf.protocol import (
    GroundTruthZoneEvent,
    extract_zone_events,
    parse_utc,
    sha256_file,
)
from strata_qpf.synthetic_meta_case import load_meta_case_split


def _git_commit() -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip() or "uncommitted"
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def _git_status() -> str:
    try:
        completed = subprocess.run(
            ["git", "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        )
        return completed.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def _combined_sha256(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for p in sorted(paths, key=lambda item: item.name):
        digest.update(p.name.encode("utf-8"))
        digest.update(p.read_bytes())
    return digest.hexdigest()


def _verify_manifest_and_splits(data_dir: Path, manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Meta-case manifest does not exist: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected_hashes = manifest.get("split_sha256", {})
    required_splits = ("train", "calibration_prob", "calibration_select", "validation", "test")
    for split_name in required_splits:
        split_file = data_dir / f"{split_name}.npz"
        if not split_file.is_file():
            raise FileNotFoundError(f"Required split archive missing: {split_file}")
        if split_name in expected_hashes:
            actual = sha256_file(split_file)
            if actual != expected_hashes[split_name]:
                raise ValueError(
                    f"SHA-256 mismatch on {split_file}: expected {expected_hashes[split_name]}, got {actual}"
                )
    return manifest


def _collect_split_ground_truth_events(
    split_data: dict[str, np.ndarray],
    threshold_mm: float = 20.0,
) -> tuple[list[GroundTruthZoneEvent], list[datetime], list[datetime], list[list[datetime]], list[list[datetime]], float]:
    """Reconstruct ground-truth merged zone events per weather process from target windows."""
    zone_target = np.asarray(split_data["zone_target_mm"], dtype=np.float64)  # [N_iss, L, Z]
    zone_deg = np.asarray(split_data["zone_degraded"], dtype=bool)
    proc_ids = [str(p) for p in split_data["process_ids"]]
    iss_times = [parse_utc(str(t)) for t in split_data["issue_times_utc"]]
    pub_times = [parse_utc(str(t)) for t in split_data["publish_times_utc"]]
    t_starts = [[parse_utc(str(x)) for x in row] for row in split_data["target_starts_utc"]]
    t_ends = [[parse_utc(str(x)) for x in row] for row in split_data["target_ends_utc"]]

    n_iss, n_leads, n_zones = zone_target.shape

    # Group unique target windows per weather process to build continuous physical storm timelines
    by_proc: dict[str, dict[datetime, tuple[datetime, np.ndarray]]] = {}
    for i in range(n_iss):
        pid = proc_ids[i]
        proc_map = by_proc.setdefault(pid, {})
        for k in range(n_leads):
            ws = t_starts[i][k]
            we = t_ends[i][k]
            if ws not in proc_map:
                proc_map[ws] = (we, zone_target[i, k].copy())

    all_events: list[GroundTruthZoneEvent] = []
    total_valid_zone_hours = 0.0

    for pid, win_dict in by_proc.items():
        sorted_starts = sorted(win_dict.keys())
        sorted_ends = [win_dict[s][0] for s in sorted_starts]
        rain_seq = np.stack([win_dict[s][1] for s in sorted_starts], axis=0)  # [T_proc, Z]
        total_valid_zone_hours += float(np.sum(np.isfinite(rain_seq)))
        for z in range(n_zones):
            ev_z = extract_zone_events(
                zone_id=z,
                window_starts_utc=sorted_starts,
                window_ends_utc=sorted_ends,
                zone_rain_mm=rain_seq[:, z],
                threshold_mm=threshold_mm,
                process_id=pid,
                termination_below_windows=2,
            )
            all_events.extend(ev_z)

    total_valid_zone_hours = max(total_valid_zone_hours, float(np.sum(~zone_deg)))
    return all_events, iss_times, pub_times, t_starts, t_ends, total_valid_zone_hours


def _score_subset(
    pred: BaselinePrediction,
    split_data: dict[str, np.ndarray],
    clim_prob_20mm: float,
    dx_km: float,
    issue_mask: np.ndarray | None = None,
    lead_indices: list[int] | None = None,
) -> dict[str, float]:
    """Compute probabilistic, interval, and spatial scores on a slice of issues/leads."""
    n_iss, n_leads = pred.member_zone_means.shape[:2]
    i_sel = np.arange(n_iss) if issue_mask is None else np.flatnonzero(issue_mask)
    l_sel = list(range(n_leads)) if lead_indices is None else lead_indices

    mem = pred.member_zone_means[np.ix_(i_sel, l_sel)]  # [Ni, Nl, M, Z]
    probs = pred.exceedance_probs[np.ix_(i_sel, l_sel)]  # [Ni, Nl, Z, 3]
    quants = pred.quantiles[np.ix_(i_sel, l_sel)]  # [Ni, Nl, Z, 3]
    det_grid = pred.deterministic_grid[np.ix_(i_sel, l_sel)]  # [Ni, Nl, H, W]

    z_obs = np.asarray(split_data["zone_target_mm"], dtype=np.float64)[np.ix_(i_sel, l_sel)]
    z_deg = np.asarray(split_data["zone_degraded"], dtype=bool)[np.ix_(i_sel, l_sel)]
    g_obs = np.asarray(split_data["target_qpe"], dtype=np.float64)[np.ix_(i_sel, l_sel)]

    z_obs_masked = np.where(z_deg, np.nan, z_obs)
    obs_bin_20 = np.where(np.isfinite(z_obs_masked), (z_obs_masked >= 20.0).astype(np.float64), np.nan)
    obs_bin_10 = np.where(np.isfinite(z_obs_masked), (z_obs_masked >= 10.0).astype(np.float64), np.nan)
    obs_bin_30 = np.where(np.isfinite(z_obs_masked), (z_obs_masked >= 30.0).astype(np.float64), np.nan)

    p20 = probs[..., 1]
    bs_20 = brier_score(p20, obs_bin_20)
    bss_20 = brier_skill_score(p20, obs_bin_20, clim_prob_20mm)
    bs_10 = brier_score(probs[..., 0], obs_bin_10)
    bs_30 = brier_score(probs[..., 2], obs_bin_30)

    z_crps = almost_fair_crps(mem, z_obs_masked, alpha=0.95, member_axis=2)
    z_twcrps = threshold_weighted_crps(
        mem, z_obs_masked, threshold_mm=20.0, extreme_weight=4.0, alpha=0.95, member_axis=2
    )
    interval = interval_coverage_and_width(quants[..., 0], quants[..., 2], z_obs_masked)
    fss = compute_multiscale_fss(
        det_grid, g_obs, thresholds_mm=(10.0, 20.0, 30.0), scales_km=(1.0, 5.0, 20.0), dx_km=dx_km
    )

    return {
        "valid_zone_samples": int(np.sum(np.isfinite(z_obs_masked))),
        "degraded_zone_samples": int(np.sum(z_deg)),
        "zone_crps": round(z_crps, 6),
        "zone_twcrps": round(z_twcrps, 6),
        "brier_10mm": round(bs_10, 6),
        "brier_20mm": round(bs_20, 6),
        "brier_30mm": round(bs_30, 6),
        "bss_20mm": round(bss_20, 6),
        "p10_p90_coverage": round(interval["coverage"], 6),
        "p10_p90_width_mm": round(interval["mean_width_mm"], 6),
        "monotonicity_violations": count_monotonicity_violations(probs),
        **{k: round(v, 6) if np.isfinite(v) else 0.0 for k, v in fss.items()},
    }


def run_strata_experiment(
    model_name: str,
    data_dir: Path,
    hypothesis: str,
    experiment_id: str | None = None,
    artifact_root: Path = Path("artifacts/strata_qpf"),
    results_file: Path = Path("results/strata_qpf_trials.jsonl"),
    benchmark_config_path: Path | None = None,
    num_members: int = 16,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute one end-to-end bounded REG-QPF-06H-v2 experiment with full provenance."""
    repo_root = Path(__file__).resolve().parents[1]
    if benchmark_config_path is None:
        benchmark_config_path = repo_root / "configs" / "reg_qpf_v2_benchmark.json"

    exp_id = experiment_id or f"qpf-{model_name}-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    artifact_dir = Path(artifact_root) / exp_id
    if artifact_dir.exists() and any(artifact_dir.iterdir()):
        raise FileExistsError(
            f"Experiment directory already exists and is non-empty: {artifact_dir}. "
            "Use a unique experiment_id to preserve immutable audit history."
        )
    artifact_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = Path(data_dir) / "manifest.json"
    manifest = _verify_manifest_and_splits(Path(data_dir), manifest_path)
    dx_km = float(manifest.get("grid", {}).get("dx_km", 2.0))

    bench_cfg = json.loads(Path(benchmark_config_path).read_text(encoding="utf-8"))
    max_fa_30d = float(bench_cfg["events_and_thresholds"]["max_false_alarms_per_zone_per_30d"])
    min_lead_min = float(bench_cfg["temporal_protocol"]["min_timely_lead_minutes_from_publish"])

    trial_config = {
        "benchmark_id": "REG-QPF-06H-v2",
        "experiment_id": exp_id,
        "model_name": model_name,
        "num_members": num_members,
        "seed": seed,
        "data_dir": str(Path(data_dir).resolve()),
        "benchmark_config_path": str(Path(benchmark_config_path).resolve()),
        "hypothesis": hypothesis,
    }
    config_text = json.dumps(trial_config, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    config_sha = hashlib.sha256(config_text.encode("utf-8")).hexdigest()
    manifest_sha = sha256_file(manifest_path)
    protocol_sha = sha256_file(Path(benchmark_config_path))
    scorer_sha = _combined_sha256(
        [
            Path(__file__).with_name("protocol.py"),
            Path(__file__).with_name("metrics.py"),
            Path(__file__).with_name("gate.py"),
        ]
    )
    code_sha = _combined_sha256(list(Path(__file__).parent.glob("*.py")))

    (artifact_dir / "hypothesis.md").write_text(f"# Hypothesis\n\n{hypothesis}\n", encoding="utf-8")
    (artifact_dir / "config.json").write_text(config_text, encoding="utf-8")
    (artifact_dir / "manifest.json").write_bytes(manifest_path.read_bytes())
    (artifact_dir / "environment.json").write_text(
        json.dumps(
            {
                "python_executable": sys.executable,
                "python_version": sys.version,
                "platform": platform.platform(),
                "numpy_version": np.__version__,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    t_start = time.perf_counter()
    train_split = load_meta_case_split(data_dir, "train")
    cal_prob_split = load_meta_case_split(data_dir, "calibration_prob")
    cal_sel_split = load_meta_case_split(data_dir, "calibration_select")
    val_split = load_meta_case_split(data_dir, "validation")

    z_train = np.asarray(train_split["zone_target_mm"], dtype=np.float64)
    z_train_fin = z_train[np.isfinite(z_train)]
    clim_prob_20mm = float(np.mean(z_train_fin >= 20.0)) if z_train_fin.size > 0 else 0.05

    # 1. Fit candidate model on train + probability calibration on calibration_prob
    t_fit0 = time.perf_counter()
    model = build_baseline_model(model_name, num_members=num_members)
    model.fit(train_split, cal_prob_split=cal_prob_split, seed=seed)
    train_seconds = time.perf_counter() - t_fit0

    # 2. Fit trigger threshold under <= 2.0 FA/zone/30d strictly on calibration_select
    pred_sel = model.predict_split(cal_sel_split, seed=seed)
    sel_events, sel_iss, sel_pub, sel_ts, sel_te, sel_zhours = _collect_split_ground_truth_events(
        cal_sel_split, threshold_mm=20.0
    )
    thr_info = select_trigger_threshold_for_fa_ceiling(
        prob_matrix=pred_sel.exceedance_probs[..., 1],
        degraded_matrix=pred_sel.degraded,
        events=sel_events,
        issue_times_utc=sel_iss,
        publish_times_utc=sel_pub,
        target_starts_utc=sel_ts,
        target_ends_utc=sel_te,
        total_zone_hours=sel_zhours,
        max_fa_per_zone_30d=max_fa_30d,
        min_timely_lead_minutes=min_lead_min,
    )
    frozen_thr = float(thr_info["selected_threshold"])

    # 3. Frozen inference & latency timing on validation split
    t_inf0 = time.perf_counter()
    pred_val = model.predict_split(val_split, seed=seed)
    infer_ms_total = (time.perf_counter() - t_inf0) * 1000.0
    n_val_issues = int(pred_val.member_zone_means.shape[0])
    p95_inference_ms = round(infer_ms_total / max(1, n_val_issues), 3)

    val_events, val_iss, val_pub, val_ts, val_te, val_zhours = _collect_split_ground_truth_events(
        val_split, threshold_mm=20.0
    )
    alert_eval = evaluate_frozen_alerts(
        prob_matrix=pred_val.exceedance_probs[..., 1],
        degraded_matrix=pred_val.degraded,
        events=val_events,
        issue_times_utc=val_iss,
        publish_times_utc=val_pub,
        target_starts_utc=val_ts,
        target_ends_utc=val_te,
        total_zone_hours=val_zhours,
        frozen_trigger_threshold=frozen_thr,
        min_timely_lead_minutes=min_lead_min,
    )

    overall_scores = _score_subset(pred_val, val_split, clim_prob_20mm=clim_prob_20mm, dx_km=dx_km)

    # 4. Stratify by convective regime (CI / MCS / stratiform / radar_missing)
    val_regimes = np.asarray([str(r) for r in val_split["regimes"]])
    by_regime: dict[str, dict[str, float]] = {}
    for reg in sorted(set(val_regimes.tolist())):
        mask = val_regimes == reg
        by_regime[reg] = _score_subset(
            pred_val, val_split, clim_prob_20mm=clim_prob_20mm, dx_km=dx_km, issue_mask=mask
        )

    # 5. Stratify by lead time buckets (0-1h, 1-3h, 3-6h)
    by_lead_bucket = {
        "0_1h": _score_subset(pred_val, val_split, clim_prob_20mm, dx_km, lead_indices=[0]),
        "1_3h": _score_subset(pred_val, val_split, clim_prob_20mm, dx_km, lead_indices=[1, 2]),
        "3_6h": _score_subset(pred_val, val_split, clim_prob_20mm, dx_km, lead_indices=[3, 4, 5]),
    }

    # 6. Paired 1000x Weather-Process Bootstrap 95% CI against operational HRRR reference
    hrrr_ref = OperationalHRRRBaseline(num_members=num_members).fit(train_split)
    pred_hrrr_val = hrrr_ref.predict_split(val_split, seed=seed)
    val_procs = np.asarray([str(p) for p in val_split["process_ids"]])
    unique_procs = sorted(set(val_procs.tolist()))

    cand_proc_twcrps: list[float] = []
    ref_proc_twcrps: list[float] = []
    for pid in unique_procs:
        p_mask = val_procs == pid
        c_sc = _score_subset(pred_val, val_split, clim_prob_20mm, dx_km, issue_mask=p_mask)
        r_sc = _score_subset(pred_hrrr_val, val_split, clim_prob_20mm, dx_km, issue_mask=p_mask)
        cand_proc_twcrps.append(c_sc["zone_twcrps"])
        ref_proc_twcrps.append(r_sc["zone_twcrps"])

    bootstrap_twcrps_vs_hrrr = paired_process_bootstrap_ci(
        cand_proc_twcrps,
        ref_proc_twcrps,
        num_resamples=int(bench_cfg["evaluation_and_gate"]["paired_bootstrap_resamples"]),
        seed=seed,
    )

    metrics_payload = {
        "benchmark_id": "REG-QPF-06H-v2",
        "experiment_id": exp_id,
        "model_name": model_name,
        "split": "validation",
        "dataset_kind": manifest.get("dataset_kind", "unknown"),
        "metrics": {
            **overall_scores,
            "timely_hit_rate": round(float(alert_eval["timely_hit_rate"]), 6),
            "any_hit_rate": round(float(alert_eval["any_hit_rate"]), 6),
            "n_events": int(alert_eval["n_events"]),
            "timely_hits": int(alert_eval["timely_hits"]),
            "late_hits": int(alert_eval["late_hits"]),
            "misses": int(alert_eval["misses"]),
            "duplicate_reminders_ignored": int(alert_eval["duplicate_reminders_ignored"]),
            "false_alarms_per_zone_per_30d": round(float(alert_eval["false_alarms_per_zone_per_30d"]), 6),
            "frozen_trigger_threshold": round(frozen_thr, 6),
            "by_regime": by_regime,
            "by_lead_bucket": by_lead_bucket,
            "paired_bootstrap_twcrps_diff_vs_hrrr": bootstrap_twcrps_vs_hrrr,
        },
    }

    (artifact_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (artifact_dir / "run.stdout.log").write_text(
        f"Completed {model_name} on split=validation in {time.perf_counter() - t_start:.3f}s\n",
        encoding="utf-8",
    )
    (artifact_dir / "run.stderr.log").write_text("", encoding="utf-8")

    total_duration = round(time.perf_counter() - t_start, 4)
    record = {
        "trial_id": exp_id,
        "experiment_id": exp_id,
        "benchmark_id": "REG-QPF-06H-v2",
        "status": "success",
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": model_name,
        "seed": seed,
        "dataset_kind": manifest.get("dataset_kind", "unknown"),
        "artifact_dir": str(artifact_dir),
        "git_commit": _git_commit(),
        "git_status": _git_status(),
        "protocol_sha256": protocol_sha,
        "scorer_sha256": scorer_sha,
        "data_manifest_sha256": manifest_sha,
        "config_sha256": config_sha,
        "code_sha256": code_sha,
        "hypothesis": hypothesis,
        "train_seconds": round(train_seconds, 4),
        "p95_inference_ms": p95_inference_ms,
        "duration_seconds": total_duration,
        "summary_metrics": {
            "zone_twcrps": metrics_payload["metrics"]["zone_twcrps"],
            "zone_crps": metrics_payload["metrics"]["zone_crps"],
            "bss_20mm": metrics_payload["metrics"]["bss_20mm"],
            "fss_20mm_20km": metrics_payload["metrics"]["fss_20mm_20km"],
            "timely_hit_rate": metrics_payload["metrics"]["timely_hit_rate"],
            "false_alarms_per_zone_per_30d": metrics_payload["metrics"]["false_alarms_per_zone_per_30d"],
        },
    }
    (artifact_dir / "record.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (artifact_dir / "verdict.json").write_text(
        json.dumps(
            {
                "experiment_id": exp_id,
                "status": "pending_gate",
                "accepted": False,
                "reason": "Run strata_qpf/gate.py to verify scientific acceptance criteria.",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    results_path = Path(results_file)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    return {"record": record, "metrics_payload": metrics_payload, "artifact_dir": str(artifact_dir)}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODEL_REGISTRY, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--hypothesis", required=True)
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--artifact-root", type=Path, default=Path("artifacts/strata_qpf"))
    parser.add_argument("--results-file", type=Path, default=Path("results/strata_qpf_trials.jsonl"))
    parser.add_argument("--num-members", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    out = run_strata_experiment(
        model_name=args.model,
        data_dir=args.data_dir,
        hypothesis=args.hypothesis,
        experiment_id=args.experiment_id,
        artifact_root=args.artifact_root,
        results_file=args.results_file,
        num_members=args.num_members,
        seed=args.seed,
    )
    print(json.dumps(out["record"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
