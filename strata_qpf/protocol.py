"""Causal protocol, UTC sliding-window builder, missingness-safe zone aggregation,
and storm-event / false-alarm matching rules for REG-QPF-06H-v2 (Issue #4).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


class ProtocolViolationError(ValueError):
    """Raised when an input violates causal availability, window alignment, or data hygiene."""


def sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_utc(value: str | datetime) -> datetime:
    """Parse an ISO-8601 UTC string or timezone-aware datetime into UTC."""
    if isinstance(value, datetime):
        if value.tzinfo is None:
            raise ProtocolViolationError(
                f"Naive datetime without explicit UTC timezone is forbidden: {value!r}"
            )
        return value.astimezone(timezone.utc)
    if not isinstance(value, str) or not value.strip():
        raise ProtocolViolationError(f"Invalid UTC timestamp: {value!r}")
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ProtocolViolationError(f"Malformed ISO-8601 timestamp: {value!r}") from exc
    if parsed.tzinfo is None:
        raise ProtocolViolationError(
            f"Timestamp must include explicit UTC offset or 'Z': {value!r}"
        )
    return parsed.astimezone(timezone.utc)


def format_utc(dt: datetime) -> str:
    """Format a timezone-aware datetime as canonical ISO-8601 UTC ('YYYY-MM-DDTHH:MM:SSZ')."""
    utc_dt = parse_utc(dt)
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class TargetWindow:
    """One 1-hour forecast target interval [start_utc, end_utc)."""

    lead_index: int
    start_utc: datetime
    end_utc: datetime
    mode: str
    issue_time_utc: datetime
    publish_time_utc: datetime

    @property
    def lead_minutes_from_cutoff(self) -> float:
        return (self.start_utc - self.issue_time_utc).total_seconds() / 60.0

    @property
    def lead_minutes_from_publish(self) -> float:
        return (self.start_utc - self.publish_time_utc).total_seconds() / 60.0

    def to_dict(self) -> dict[str, object]:
        return {
            "lead_index": self.lead_index,
            "start_utc": format_utc(self.start_utc),
            "end_utc": format_utc(self.end_utc),
            "mode": self.mode,
            "issue_time_utc": format_utc(self.issue_time_utc),
            "publish_time_utc": format_utc(self.publish_time_utc),
            "lead_minutes_from_cutoff": self.lead_minutes_from_cutoff,
            "lead_minutes_from_publish": self.lead_minutes_from_publish,
        }


def build_target_windows(
    issue_time_utc: str | datetime,
    num_leads: int = 6,
    mode: str = "sliding_30m",
    window_minutes: int = 60,
    shift_minutes: int | None = None,
    publish_latency_minutes: float = 2.0,
) -> list[TargetWindow]:
    """Construct cross-midnight-safe UTC target windows.

    Modes:
    - ``sliding_30m`` (v2.0 default): ``[T+30m, T+90m) ... [T+330m, T+390m)``.
      Guarantees positive warning lead time for Lead 1 (`+25` to `+30 min` when
      `publish_latency_minutes <= 5.0`), eliminating the v1.0 negative lead-time bug.
    - ``hourly_aligned`` (v1.0 comparison): ``[T, T+60m) ... [T+300m, T+360m)``.
    """
    if num_leads <= 0:
        raise ProtocolViolationError("num_leads must be positive")
    if window_minutes <= 0:
        raise ProtocolViolationError("window_minutes must be positive")
    if publish_latency_minutes < 0:
        raise ProtocolViolationError("publish_latency_minutes cannot be negative")

    issue_dt = parse_utc(issue_time_utc)
    if shift_minutes is None:
        if mode == "sliding_30m":
            shift_minutes = 30
        elif mode == "hourly_aligned":
            shift_minutes = 0
        else:
            raise ProtocolViolationError(
                f"Unsupported window mode {mode!r}; expected 'sliding_30m' or 'hourly_aligned'"
            )
    publish_dt = issue_dt + timedelta(minutes=float(publish_latency_minutes))
    windows: list[TargetWindow] = []
    for idx in range(num_leads):
        start_dt = issue_dt + timedelta(minutes=shift_minutes + idx * window_minutes)
        end_dt = start_dt + timedelta(minutes=window_minutes)
        windows.append(
            TargetWindow(
                lead_index=idx + 1,
                start_utc=start_dt,
                end_utc=end_dt,
                mode=mode,
                issue_time_utc=issue_dt,
                publish_time_utc=publish_dt,
            )
        )
    return windows


@dataclass(frozen=True)
class ObservationRecord:
    """Metadata of one observation slice entering a forecast issue."""

    source: str
    valid_start_utc: datetime
    valid_end_utc: datetime
    available_at_utc: datetime


@dataclass(frozen=True)
class NWPForecastRecord:
    """Metadata of one NWP precipitation accumulation field entering a forecast issue."""

    model_name: str
    cycle_time_utc: datetime
    available_at_utc: datetime
    acc_start_utc: datetime
    acc_end_utc: datetime


def validate_observation_causality(
    obs: ObservationRecord,
    issue_time_utc: str | datetime,
) -> None:
    """Enforce ``valid_end_utc <= T`` and ``available_at_utc <= T``."""
    issue_dt = parse_utc(issue_time_utc)
    valid_start = parse_utc(obs.valid_start_utc)
    valid_end = parse_utc(obs.valid_end_utc)
    avail = parse_utc(obs.available_at_utc)

    if valid_end < valid_start:
        raise ProtocolViolationError(
            f"Observation {obs.source!r} has valid_end ({format_utc(valid_end)}) "
            f"before valid_start ({format_utc(valid_start)})"
        )
    if valid_end > issue_dt:
        raise ProtocolViolationError(
            f"Future observation leakage in {obs.source!r}: valid_end "
            f"{format_utc(valid_end)} > issue_time {format_utc(issue_dt)}"
        )
    if avail > issue_dt:
        raise ProtocolViolationError(
            f"Late-arriving observation leakage in {obs.source!r}: available_at "
            f"{format_utc(avail)} > issue_time {format_utc(issue_dt)}"
        )


def validate_nwp_causality_and_window(
    nwp: NWPForecastRecord,
    issue_time_utc: str | datetime,
    target_window: TargetWindow,
) -> None:
    """Enforce NWP cycle/availability causality and exact accumulation interval match."""
    issue_dt = parse_utc(issue_time_utc)
    cycle_dt = parse_utc(nwp.cycle_time_utc)
    avail_dt = parse_utc(nwp.available_at_utc)
    acc_start = parse_utc(nwp.acc_start_utc)
    acc_end = parse_utc(nwp.acc_end_utc)

    if cycle_dt > issue_dt:
        raise ProtocolViolationError(
            f"Future NWP cycle leakage in {nwp.model_name!r}: cycle_time "
            f"{format_utc(cycle_dt)} > issue_time {format_utc(issue_dt)}"
        )
    if avail_dt > issue_dt:
        raise ProtocolViolationError(
            f"Unpublished NWP latency leakage in {nwp.model_name!r}: available_at "
            f"{format_utc(avail_dt)} > issue_time {format_utc(issue_dt)}"
        )
    if acc_start != target_window.start_utc or acc_end != target_window.end_utc:
        raise ProtocolViolationError(
            f"NWP accumulation window mismatch in {nwp.model_name!r}: got "
            f"[{format_utc(acc_start)}, {format_utc(acc_end)}), expected "
            f"[{format_utc(target_window.start_utc)}, {format_utc(target_window.end_utc)})"
        )


@dataclass(frozen=True)
class ZoneGridSpec:
    """Equal-area fixed zone partition specification."""

    height: int
    width: int
    dx_km: float
    zone_size_km: float
    zone_pixels_y: int
    zone_pixels_x: int
    num_zones_y: int
    num_zones_x: int
    num_zones: int
    zone_ids: np.ndarray
    pixel_weights: np.ndarray


def build_regular_zone_map(
    height: int,
    width: int,
    dx_km: float = 2.0,
    zone_size_km: float = 10.0,
    pixel_weights: np.ndarray | None = None,
) -> ZoneGridSpec:
    """Partition an (H, W) equal-area grid into fixed ``zone_size_km x zone_size_km`` zones."""
    if height <= 0 or width <= 0:
        raise ProtocolViolationError("Grid height and width must be positive")
    if dx_km <= 0 or zone_size_km <= 0:
        raise ProtocolViolationError("dx_km and zone_size_km must be positive")
    ratio = zone_size_km / dx_km
    zone_px = int(round(ratio))
    if abs(ratio - zone_px) > 1e-6 or zone_px <= 0:
        raise ProtocolViolationError(
            f"zone_size_km ({zone_size_km}) must be an integer multiple of dx_km ({dx_km})"
        )
    if height % zone_px != 0 or width % zone_px != 0:
        raise ProtocolViolationError(
            f"Grid ({height}, {width}) must be divisible by zone_pixels ({zone_px})"
        )
    ny = height // zone_px
    nx = width // zone_px
    yy = np.arange(height) // zone_px
    xx = np.arange(width) // zone_px
    zone_ids = (yy[:, None] * nx + xx[None, :]).astype(np.int32)
    if pixel_weights is None:
        weights = np.full((height, width), float(dx_km * dx_km), dtype=np.float64)
    else:
        weights = np.asarray(pixel_weights, dtype=np.float64)
        if weights.shape != (height, width) or np.any(~np.isfinite(weights)) or np.any(weights <= 0):
            raise ProtocolViolationError("pixel_weights must be finite, positive, and have shape (H, W)")
    return ZoneGridSpec(
        height=height,
        width=width,
        dx_km=float(dx_km),
        zone_size_km=float(zone_size_km),
        zone_pixels_y=zone_px,
        zone_pixels_x=zone_px,
        num_zones_y=ny,
        num_zones_x=nx,
        num_zones=ny * nx,
        zone_ids=zone_ids,
        pixel_weights=weights,
    )


@dataclass(frozen=True)
class ZoneAggregationResult:
    """Result of missingness-aware equal-area zone aggregation."""

    zone_means: np.ndarray
    valid_area_fraction: np.ndarray
    degraded: np.ndarray


def compute_zone_areal_means(
    field_mm: np.ndarray,
    zone_ids: np.ndarray,
    num_zones: int,
    pixel_weights: np.ndarray | None = None,
    min_valid_fraction: float = 0.70,
    forbid_negative: bool = True,
) -> ZoneAggregationResult:
    """Compute equal-area zone-mean rainfall while strictly distinguishing NaN from 0.0.

    - Missing pixels MUST be encoded as ``np.nan`` and are excluded from both numerator and
      valid-area denominator (never zero-imputed).
    - Zones with ``valid_area_fraction < min_valid_fraction`` are flagged ``degraded=True``
      and their ``zone_means`` set to ``np.nan`` so severe radar outage cannot masquerade as 0.0 mm.
    """
    if not (0.0 < min_valid_fraction <= 1.0):
        raise ProtocolViolationError("min_valid_fraction must be in (0.0, 1.0]")
    arr = np.asarray(field_mm, dtype=np.float64)
    z_map = np.asarray(zone_ids, dtype=np.int64)
    if arr.ndim < 2 or arr.shape[-2:] != z_map.shape:
        raise ProtocolViolationError(
            f"field_mm trailing shape {arr.shape[-2:]} does not match zone_ids shape {z_map.shape}"
        )
    if pixel_weights is None:
        w_map = np.ones(z_map.shape, dtype=np.float64)
    else:
        w_map = np.asarray(pixel_weights, dtype=np.float64)
        if w_map.shape != z_map.shape or np.any(~np.isfinite(w_map)) or np.any(w_map <= 0):
            raise ProtocolViolationError("pixel_weights must be positive and match zone_ids shape")

    if np.any(np.isinf(arr)):
        raise ProtocolViolationError("field_mm contains +/-Inf values")
    finite_mask = np.isfinite(arr)
    if forbid_negative and np.any(arr[finite_mask] < -1e-5):
        raise ProtocolViolationError("Precipitation field contains negative values")

    clean_vals = np.where(finite_mask, np.maximum(arr, 0.0), 0.0)
    flat_zones = z_map.ravel()
    flat_weights = w_map.ravel()
    total_zone_weight = np.bincount(flat_zones, weights=flat_weights, minlength=num_zones).astype(
        np.float64
    )
    if np.any(total_zone_weight <= 0):
        raise ProtocolViolationError("Every zone_id in 0..num_zones-1 must have positive total area")

    leading_shape = arr.shape[:-2]
    batch_size = int(np.prod(leading_shape)) if leading_shape else 1
    flat_clean = clean_vals.reshape(batch_size, -1)
    flat_valid = finite_mask.reshape(batch_size, -1)

    zone_means = np.full((batch_size, num_zones), np.nan, dtype=np.float64)
    valid_frac = np.zeros((batch_size, num_zones), dtype=np.float64)

    for b in range(batch_size):
        v_weights = flat_weights * flat_valid[b]
        valid_zone_w = np.bincount(flat_zones, weights=v_weights, minlength=num_zones)
        weighted_rain = np.bincount(
            flat_zones, weights=flat_clean[b] * v_weights, minlength=num_zones
        )
        frac = valid_zone_w / total_zone_weight
        valid_frac[b] = frac
        ok = (frac >= min_valid_fraction) & (valid_zone_w > 0.0)
        zone_means[b, ok] = weighted_rain[ok] / valid_zone_w[ok]

    degraded = valid_frac < min_valid_fraction
    out_shape = (*leading_shape, num_zones)
    return ZoneAggregationResult(
        zone_means=zone_means.reshape(out_shape),
        valid_area_fraction=valid_frac.reshape(out_shape),
        degraded=degraded.reshape(out_shape),
    )


@dataclass(frozen=True)
class GroundTruthZoneEvent:
    """One merged ground-truth extreme precipitation event in a fixed 10x10 km zone."""

    event_id: str
    process_id: str
    zone_id: int
    start_utc: datetime
    end_utc: datetime
    qualifying_window_starts_utc: tuple[datetime, ...]
    peak_mm_hr: float
    threshold_mm_hr: float


def extract_zone_events(
    zone_id: int,
    window_starts_utc: Sequence[str | datetime],
    window_ends_utc: Sequence[str | datetime],
    zone_rain_mm: Sequence[float] | np.ndarray,
    threshold_mm: float = 20.0,
    process_id: str = "proc_0",
    termination_below_windows: int = 2,
) -> list[GroundTruthZoneEvent]:
    """Merge consecutive qualifying zone windows into physical events.

    Following Issue #4 Section 3.3.2:
    Consecutive windows ``>= threshold_mm`` in the same zone are merged into one event,
    and an active event terminates only after ``termination_below_windows`` (default 2)
    consecutive non-qualifying windows.
    """
    if len(window_starts_utc) != len(window_ends_utc) or len(window_starts_utc) != len(zone_rain_mm):
        raise ProtocolViolationError("window_starts, window_ends, and zone_rain_mm lengths must match")
    if termination_below_windows < 1:
        raise ProtocolViolationError("termination_below_windows must be >= 1")

    starts = [parse_utc(t) for t in window_starts_utc]
    ends = [parse_utc(t) for t in window_ends_utc]
    rains = np.asarray(zone_rain_mm, dtype=np.float64)

    for idx in range(len(starts)):
        if ends[idx] <= starts[idx]:
            raise ProtocolViolationError("Each window must have end_utc > start_utc")
        if idx > 0 and starts[idx] < starts[idx - 1]:
            raise ProtocolViolationError("Time series windows must be sorted chronologically")

    events: list[GroundTruthZoneEvent] = []
    active_start_idx: int | None = None
    last_qual_idx: int | None = None
    qual_starts: list[datetime] = []
    peak_val = 0.0
    consecutive_below = 0

    def _close_active() -> None:
        nonlocal active_start_idx, last_qual_idx, qual_starts, peak_val, consecutive_below
        if active_start_idx is not None and last_qual_idx is not None:
            ev_num = len(events) + 1
            events.append(
                GroundTruthZoneEvent(
                    event_id=f"{process_id}_z{zone_id:04d}_e{ev_num:02d}",
                    process_id=process_id,
                    zone_id=int(zone_id),
                    start_utc=starts[active_start_idx],
                    end_utc=ends[last_qual_idx],
                    qualifying_window_starts_utc=tuple(qual_starts),
                    peak_mm_hr=float(peak_val),
                    threshold_mm_hr=float(threshold_mm),
                )
            )
        active_start_idx = None
        last_qual_idx = None
        qual_starts = []
        peak_val = 0.0
        consecutive_below = 0

    for idx, val in enumerate(rains):
        qualifies = bool(np.isfinite(val) and val >= threshold_mm)
        if qualifies:
            if active_start_idx is None:
                active_start_idx = idx
                peak_val = float(val)
            else:
                peak_val = max(peak_val, float(val))
            last_qual_idx = idx
            qual_starts.append(starts[idx])
            consecutive_below = 0
        elif active_start_idx is not None:
            consecutive_below += 1
            if consecutive_below >= termination_below_windows:
                _close_active()

    if active_start_idx is not None:
        _close_active()
    return events


@dataclass(frozen=True)
class AlertRecord:
    """One zone-hour alert decision issued at ``issue_time_utc`` and published at ``publish_time_utc``."""

    issue_time_utc: datetime
    publish_time_utc: datetime
    zone_id: int
    target_start_utc: datetime
    target_end_utc: datetime
    triggered: bool
    score: float
    degraded: bool = False


def _intervals_overlap(a_start: datetime, a_end: datetime, b_start: datetime, b_end: datetime) -> bool:
    return max(a_start, b_start) < min(a_end, b_end)


def match_events_and_false_alarms(
    events: Sequence[GroundTruthZoneEvent],
    alerts: Iterable[AlertRecord],
    total_zone_hours: float,
    min_timely_lead_minutes: float = 25.0,
    fa_termination_below_windows: int = 2,
    window_step_minutes: float = 60.0,
) -> dict[str, object]:
    """Match issued zone alerts against ground-truth events with strict first-hit deduplication
    and continuous false-alarm episode merging.

    Rules enforced (Issue #4 Section 3.3.2 - 3.3.4):
    1. Same zone + same event: ONLY the earliest published triggered alert counts. Subsequent
       repeated reminders targeting the same event are logged as ``duplicate_reminders_ignored``.
    2. Lead time = ``event.start_utc - first_alert.publish_time_utc`` (in minutes).
       An event is a ``timely_hit`` iff ``lead_minutes >= min_timely_lead_minutes``.
    3. Triggered alerts that do not overlap ANY ground-truth event in that zone are grouped by
       target window and merged across consecutive windows (terminating after
       ``fa_termination_below_windows`` quiet hours) to compute ``false_alarms_per_zone_per_30d``.
    """
    if total_zone_hours <= 0:
        raise ProtocolViolationError("total_zone_hours must be positive")

    events_by_zone: dict[int, list[GroundTruthZoneEvent]] = {}
    for ev in events:
        events_by_zone.setdefault(ev.zone_id, []).append(ev)

    triggered_by_zone: dict[int, list[AlertRecord]] = {}
    degraded_skipped_count = 0
    for raw_alert in alerts:
        pub_dt = parse_utc(raw_alert.publish_time_utc)
        iss_dt = parse_utc(raw_alert.issue_time_utc)
        t_start = parse_utc(raw_alert.target_start_utc)
        t_end = parse_utc(raw_alert.target_end_utc)
        if pub_dt < iss_dt:
            raise ProtocolViolationError("publish_time_utc cannot precede issue_time_utc")
        if t_end <= t_start:
            raise ProtocolViolationError("Alert target_end_utc must exceed target_start_utc")
        if raw_alert.degraded:
            degraded_skipped_count += 1
            continue
        if raw_alert.triggered:
            norm_alert = AlertRecord(
                issue_time_utc=iss_dt,
                publish_time_utc=pub_dt,
                zone_id=int(raw_alert.zone_id),
                target_start_utc=t_start,
                target_end_utc=t_end,
                triggered=True,
                score=float(raw_alert.score),
                degraded=False,
            )
            triggered_by_zone.setdefault(norm_alert.zone_id, []).append(norm_alert)

    timely_hits = 0
    late_hits = 0
    misses = 0
    duplicate_reminders_ignored = 0
    lead_times_minutes: list[float] = []
    event_matches: list[dict[str, object]] = []

    for ev in events:
        z_alerts = triggered_by_zone.get(ev.zone_id, [])
        matching = [
            al
            for al in z_alerts
            if _intervals_overlap(al.target_start_utc, al.target_end_utc, ev.start_utc, ev.end_utc)
        ]
        matching.sort(key=lambda al: (al.publish_time_utc, al.issue_time_utc, al.target_start_utc))
        if not matching:
            misses += 1
            event_matches.append(
                {
                    "event_id": ev.event_id,
                    "zone_id": ev.zone_id,
                    "status": "miss",
                    "lead_minutes": None,
                    "duplicate_reminders": 0,
                }
            )
            continue

        first_alert = matching[0]
        dup_count = len(matching) - 1
        duplicate_reminders_ignored += dup_count
        lead_min = (ev.start_utc - first_alert.publish_time_utc).total_seconds() / 60.0
        lead_times_minutes.append(lead_min)
        if lead_min >= min_timely_lead_minutes:
            timely_hits += 1
            status = "timely_hit"
        else:
            late_hits += 1
            status = "late_hit"
        event_matches.append(
            {
                "event_id": ev.event_id,
                "zone_id": ev.zone_id,
                "status": status,
                "lead_minutes": float(lead_min),
                "first_publish_utc": format_utc(first_alert.publish_time_utc),
                "duplicate_reminders": dup_count,
            }
        )

    raw_false_alarm_alerts = 0
    merged_false_alarm_episodes = 0
    max_gap_seconds = fa_termination_below_windows * window_step_minutes * 60.0

    for zone_id, z_alerts in triggered_by_zone.items():
        z_events = events_by_zone.get(zone_id, [])
        unmatched_starts: set[datetime] = set()
        for al in z_alerts:
            overlaps_any = any(
                _intervals_overlap(al.target_start_utc, al.target_end_utc, ev.start_utc, ev.end_utc)
                for ev in z_events
            )
            if not overlaps_any:
                raw_false_alarm_alerts += 1
                unmatched_starts.add(al.target_start_utc)
        if not unmatched_starts:
            continue
        sorted_fa_starts = sorted(unmatched_starts)
        episodes_in_zone = 1
        for idx in range(1, len(sorted_fa_starts)):
            gap_sec = (sorted_fa_starts[idx] - sorted_fa_starts[idx - 1]).total_seconds()
            # Two consecutive windows are 1 * step apart; 1 quiet window between them is 2 * step apart.
            # Termination requires `fa_termination_below_windows` quiet windows, i.e., gap > fa_termination_below_windows * step.
            if gap_sec > max_gap_seconds + 1e-6:
                episodes_in_zone += 1
        merged_false_alarm_episodes += episodes_in_zone

    n_events = len(events)
    timely_hit_rate = float(timely_hits / n_events) if n_events > 0 else 0.0
    any_hit_rate = float((timely_hits + late_hits) / n_events) if n_events > 0 else 0.0
    fa_per_zone_30d = float(merged_false_alarm_episodes * (720.0 / total_zone_hours))

    return {
        "n_events": n_events,
        "timely_hits": timely_hits,
        "late_hits": late_hits,
        "misses": misses,
        "timely_hit_rate": timely_hit_rate,
        "any_hit_rate": any_hit_rate,
        "mean_lead_minutes_on_hits": float(np.mean(lead_times_minutes)) if lead_times_minutes else 0.0,
        "duplicate_reminders_ignored": duplicate_reminders_ignored,
        "raw_false_alarm_alerts": raw_false_alarm_alerts,
        "merged_false_alarm_episodes": merged_false_alarm_episodes,
        "false_alarms_per_zone_per_30d": fa_per_zone_30d,
        "degraded_alerts_skipped": degraded_skipped_count,
        "event_matches": event_matches,
    }
