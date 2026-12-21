"""Immutable scientific acceptance gate for REG-QPF-06H-v2 (Issue #4).

Enforces:
1. Complete artifact bundle & SHA-256 hash verification (`record.json` vs `manifest.json`).
2. Hard rejection of ``dataset_kind="synthetic"`` unless ``--smoke-only`` is explicitly passed;
   ``--smoke-only`` redirects default best tracking to ``results/strata_qpf_smoke_best.json`` so
   synthetic runs NEVER contaminate ``results/strata_qpf_best.json`` or P0's ``results/best.json``.
3. Strict operational constraints:
   - False-alarm ceiling: ``false_alarms_per_zone_per_30d <= 2.0``
   - Multi-threshold probability monotonicity violations ``== 0``
4. Quality non-inferiority & primary score improvement:
   - Primary metric ``zone_twcrps`` reduced by at least ``min_zone_twcrps_improvement`` (0.01)
   - ``brier_20mm`` relative degradation ``<= 5%``
   - ``fss_20mm_20km`` absolute drop ``<= 0.02``
   - ``timely_hit_rate`` non-inferior (``>= best_timely_hit_rate - 1e-6``).
"""

from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from strata_qpf.protocol import sha256_file


REQUIRED_TRIAL_FILES: tuple[str, ...] = (
    "hypothesis.md",
    "config.json",
    "manifest.json",
    "metrics.json",
    "environment.json",
    "run.stdout.log",
    "run.stderr.log",
    "record.json",
    "verdict.json",
)


def _assert_finite_tree(value: Any, path: str = "metrics") -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            _assert_finite_tree(v, f"{path}.{k}")
    elif isinstance(value, list):
        for idx, v in enumerate(value):
            _assert_finite_tree(v, f"{path}[{idx}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"Non-finite metric value detected at {path}")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def evaluate_strata_gate(
    candidate_metrics_path: Path,
    experiment_id: str,
    best_path: Path | None = None,
    output_path: Path | None = None,
    initialize: bool = False,
    replace_best: bool = False,
    smoke_only: bool = False,
    benchmark_config_path: Path | None = None,
) -> dict[str, Any]:
    """Verify artifact provenance and apply frozen REG-QPF-06H-v2 acceptance rules."""
    cand_path = Path(candidate_metrics_path)
    if not cand_path.is_file():
        raise FileNotFoundError(f"Candidate metrics file does not exist: {cand_path}")
    artifact_dir = cand_path.parent

    missing = [name for name in REQUIRED_TRIAL_FILES if not (artifact_dir / name).is_file()]
    if missing:
        raise ValueError("Trial artifact bundle is incomplete; missing: " + ", ".join(missing))

    record = json.loads((artifact_dir / "record.json").read_text(encoding="utf-8"))
    if record.get("status") != "success":
        raise ValueError("Candidate record status is not 'success'")
    for req_hash in (
        "git_commit",
        "protocol_sha256",
        "scorer_sha256",
        "data_manifest_sha256",
        "config_sha256",
        "code_sha256",
    ):
        if not record.get(req_hash):
            raise ValueError(f"Candidate record is missing provenance field {req_hash!r}")

    saved_manifest_path = artifact_dir / "manifest.json"
    if record["data_manifest_sha256"] != sha256_file(saved_manifest_path):
        raise ValueError("Saved manifest.json SHA-256 does not match record.json provenance hash")

    manifest = json.loads(saved_manifest_path.read_text(encoding="utf-8"))
    dataset_kind = manifest.get("dataset_kind", "unknown")
    if smoke_only:
        if dataset_kind != "synthetic":
            raise ValueError("--smoke-only requires dataset_kind == 'synthetic'")
    elif dataset_kind != "real":
        raise ValueError(
            "Scientific promotion strictly requires dataset_kind='real'. "
            "Synthetic meta-case checks must pass --smoke-only."
        )

    if best_path is None:
        best_path = (
            Path("results/strata_qpf_smoke_best.json")
            if smoke_only
            else Path("results/strata_qpf_best.json")
        )
    else:
        best_path = Path(best_path)
        if smoke_only and best_path.name in ("best.json", "strata_qpf_best.json"):
            raise ValueError("Synthetic --smoke-only runs are forbidden from writing to official best files")

    if benchmark_config_path is None:
        benchmark_config_path = Path(__file__).resolve().parents[1] / "configs" / "reg_qpf_v2_benchmark.json"
    gate_cfg = json.loads(Path(benchmark_config_path).read_text(encoding="utf-8"))["evaluation_and_gate"][
        "gate_rules"
    ]

    payload = json.loads(cand_path.read_text(encoding="utf-8"))
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("metrics.json must contain a top-level 'metrics' object")
    _assert_finite_tree(metrics)

    max_fa = float(gate_cfg["max_false_alarms_per_zone_per_30d"])
    cand_fa = float(metrics["false_alarms_per_zone_per_30d"])
    mono_viol = int(metrics.get("monotonicity_violations", 0))

    hard_violations: list[str] = []
    if cand_fa > max_fa + 1e-6:
        hard_violations.append(
            f"false_alarms_per_zone_per_30d ({cand_fa:.3f}) exceeds ceiling ({max_fa:.3f})"
        )
    if mono_viol > 0:
        hard_violations.append(f"threshold probability monotonicity violations ({mono_viol}) > 0")
    if int(metrics.get("valid_zone_samples", 0)) <= 0:
        hard_violations.append("valid_zone_samples <= 0")

    now = datetime.now(timezone.utc).isoformat()
    verdict_out = Path(output_path) if output_path is not None else (artifact_dir / "verdict.json")

    if initialize:
        if hard_violations:
            verdict = {
                "experiment_id": experiment_id,
                "status": "rejected_initialization",
                "accepted": False,
                "dataset_kind": dataset_kind,
                "smoke_only": smoke_only,
                "reason": "; ".join(hard_violations),
                "created_at_utc": now,
            }
            _write_json(verdict_out, verdict)
            return verdict

        if best_path.exists() and not replace_best:
            raise FileExistsError(
                f"Baseline best file already exists at {best_path}; pass --replace-best explicitly."
            )
        _write_json(
            best_path,
            {
                "benchmark_id": "REG-QPF-06H-v2",
                "experiment_id": experiment_id,
                "dataset_kind": dataset_kind,
                "smoke_only": smoke_only,
                "candidate_metrics_path": str(cand_path),
                "candidate_record": record,
                "metrics": metrics,
                "initialized_at_utc": now,
                "verdict": "baseline_initialized",
            },
        )
        verdict = {
            "experiment_id": experiment_id,
            "status": "baseline_initialized",
            "accepted": True,
            "dataset_kind": dataset_kind,
            "smoke_only": smoke_only,
            "candidate_zone_twcrps": metrics["zone_twcrps"],
            "candidate_timely_hit_rate": metrics["timely_hit_rate"],
            "best_path": str(best_path),
            "reason": "Initial REG-QPF-06H-v2 baseline passed hard hygiene checks and was registered.",
            "created_at_utc": now,
        }
        _write_json(verdict_out, verdict)
        return verdict

    if not best_path.is_file():
        raise FileNotFoundError(f"No initialized baseline found at {best_path}; run with --initialize first.")

    best_payload = json.loads(best_path.read_text(encoding="utf-8"))
    best_metrics = best_payload["metrics"]
    _assert_finite_tree(best_metrics, "best.metrics")

    cand_twcrps = float(metrics["zone_twcrps"])
    best_twcrps = float(best_metrics["zone_twcrps"])
    twcrps_improvement = best_twcrps - cand_twcrps
    min_twcrps_imp = float(gate_cfg["min_zone_twcrps_improvement"])

    cand_brier = float(metrics["brier_20mm"])
    best_brier = float(best_metrics["brier_20mm"])
    brier_rel_deg = (cand_brier - best_brier) / max(best_brier, 1e-6)
    max_brier_deg = float(gate_cfg["max_brier_20mm_relative_degradation"])

    cand_fss20 = float(metrics["fss_20mm_20km"])
    best_fss20 = float(best_metrics["fss_20mm_20km"])
    fss_drop = best_fss20 - cand_fss20
    max_fss_drop = float(gate_cfg["max_fss_20km_absolute_drop"])

    cand_hit = float(metrics["timely_hit_rate"])
    best_hit = float(best_metrics["timely_hit_rate"])
    hit_drop = best_hit - cand_hit
    max_hit_drop = float(gate_cfg["max_timely_hit_rate_drop"])

    reasons = list(hard_violations)
    if twcrps_improvement < min_twcrps_imp:
        reasons.append(
            f"zone_twcrps improvement ({twcrps_improvement:.5f}) < required ({min_twcrps_imp:.5f})"
        )
    if brier_rel_deg > max_brier_deg:
        reasons.append(
            f"brier_20mm relative degradation ({brier_rel_deg:.4f}) > max ({max_brier_deg:.4f})"
        )
    if fss_drop > max_fss_drop:
        reasons.append(f"fss_20mm_20km drop ({fss_drop:.4f}) > max ({max_fss_drop:.4f})")
    if hit_drop > max_hit_drop + 1e-6:
        reasons.append(f"timely_hit_rate drop ({hit_drop:.4f}) > max ({max_hit_drop:.4f})")

    accepted = len(reasons) == 0
    verdict = {
        "experiment_id": experiment_id,
        "status": "accepted" if accepted else "rejected",
        "accepted": accepted,
        "dataset_kind": dataset_kind,
        "smoke_only": smoke_only,
        "candidate_zone_twcrps": cand_twcrps,
        "best_zone_twcrps_before": best_twcrps,
        "zone_twcrps_improvement": round(twcrps_improvement, 6),
        "candidate_timely_hit_rate": cand_hit,
        "best_timely_hit_rate_before": best_hit,
        "candidate_fss_20mm_20km": cand_fss20,
        "best_fss_20mm_20km_before": best_fss20,
        "candidate_fa_per_zone_30d": cand_fa,
        "best_path": str(best_path),
        "reason": "Candidate passed all REG-QPF-06H-v2 scientific gates." if accepted else "; ".join(reasons),
        "created_at_utc": now,
    }

    if accepted:
        _write_json(
            best_path,
            {
                "benchmark_id": "REG-QPF-06H-v2",
                "experiment_id": experiment_id,
                "dataset_kind": dataset_kind,
                "smoke_only": smoke_only,
                "candidate_metrics_path": str(cand_path),
                "candidate_record": record,
                "metrics": metrics,
                "accepted_at_utc": now,
                "verdict": "accepted",
            },
        )
    _write_json(verdict_out, verdict)
    return verdict


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True, help="Path to trial metrics.json")
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--best", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--initialize", action="store_true")
    parser.add_argument("--replace-best", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    verdict = evaluate_strata_gate(
        candidate_metrics_path=args.candidate,
        experiment_id=args.experiment_id,
        best_path=args.best,
        output_path=args.output,
        initialize=args.initialize,
        replace_best=args.replace_best,
        smoke_only=args.smoke_only,
    )
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    return 0 if verdict["accepted"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
