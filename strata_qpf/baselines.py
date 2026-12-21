"""L0 and L1 baselines for REG-QPF-06H-v2 (Issue #4).

Ladder:
- L0a ``climatology``: Training empirical exceedance probabilities & quantile distribution.
- L0b ``hrrr_raw``: Latest causally available operational HRRR (`available_at <= T`) +
  empirical residual ensemble dressing calibrated on training split.
- L0c ``steps_optical_flow``: Pure NumPy/SciPy semi-Lagrangian Lucas-Kanade optical flow +
  temporally correlated AR(1) motion perturbation & spatial cascade ensemble (pySTEPS STEPS reference).
- L0d ``hrrr_steps_blend``: Fixed lead-time weight blend ``w(h) = max(0, 1 - h/3)`` (Issue #4 B3).
- L1 ``ZoneTabularProbabilisticBaseline``: 10x10 km zone-level quantile & calibrated probability
  strong baseline with built-in physical feature ablation switch:
  * ``hrrr_precip_only``
  * ``hrrr_with_env``
  * ``full_latency_gap_fusion``
  Automatically uses LightGBM if installed, falling back seamlessly to an exact analytic-gradient
  NumPy/SciPy L-BFGS-B regularized Logistic + Huber-Pinball Quantile + Isotonic Calibration engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.optimize import minimize

from strata_qpf.metrics import aggregate_zone_ensemble, enforce_probability_monotonicity
from strata_qpf.protocol import compute_zone_areal_means
from strata_qpf.synthetic_meta_case import CHANNEL_NAMES

try:
    import lightgbm as _lgb  # type: ignore[import-not-found]
except ImportError:
    _lgb = None

_CH = {name: idx for idx, name in enumerate(CHANNEL_NAMES)}


@dataclass
class BaselinePrediction:
    """Standardized forecast output across L0/L1/L2 models."""

    model_name: str
    member_zone_means: np.ndarray  # [N_iss, L, M, N_zones]
    exceedance_probs: np.ndarray  # [N_iss, L, N_zones, 3] for (10, 20, 30) mm/h
    quantiles: np.ndarray  # [N_iss, L, N_zones, 3] for (P10, P50, P90)
    degraded: np.ndarray  # [N_iss, L, N_zones] bool
    deterministic_grid: np.ndarray  # [N_iss, L, H, W] for multi-scale FSS
    thresholds_mm: tuple[float, ...] = (10.0, 20.0, 30.0)


def estimate_lucas_kanade_flow(
    frame_prev: np.ndarray,
    frame_curr: np.ndarray,
    dt_hours: float = 0.5,
    window_sigma: float = 3.5,
    reg: float = 1e-2,
    max_speed_px_hr: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate smooth 2D displacement velocity (vy, vx) in pixels/hour from radar sequence."""
    valid = np.isfinite(frame_prev) & np.isfinite(frame_curr)
    f0 = np.where(valid, np.log1p(np.maximum(frame_prev, 0.0)), 0.0)
    f1 = np.where(valid, np.log1p(np.maximum(frame_curr, 0.0)), 0.0)

    s0 = gaussian_filter(f0, sigma=1.2)
    s1 = gaussian_filter(f1, sigma=1.2)

    iy0, ix0 = np.gradient(s0)
    iy1, ix1 = np.gradient(s1)
    iy = 0.5 * (iy0 + iy1)
    ix = 0.5 * (ix0 + ix1)
    it = (s1 - s0) / max(dt_hours, 1e-3)

    # Mask derivatives outside valid radar overlap
    iy = np.where(valid, iy, 0.0)
    ix = np.where(valid, ix, 0.0)
    it = np.where(valid, it, 0.0)

    s_xx = gaussian_filter(ix * ix, sigma=window_sigma) + reg
    s_yy = gaussian_filter(iy * iy, sigma=window_sigma) + reg
    s_xy = gaussian_filter(ix * iy, sigma=window_sigma)
    s_xt = gaussian_filter(ix * it, sigma=window_sigma)
    s_yt = gaussian_filter(iy * it, sigma=window_sigma)

    det = np.maximum(s_xx * s_yy - s_xy * s_xy, 1e-6)
    vx = -(s_yy * s_xt - s_xy * s_yt) / det
    vy = -(s_xx * s_yt - s_xy * s_xt) / det

    # Broadcast dominant domain-mean motion into low-gradient background regions
    active = valid & ((ix * ix + iy * iy) > 1e-3)
    if np.any(active):
        mean_vy = float(np.median(vy[active]))
        mean_vx = float(np.median(vx[active]))
        grad_energy = np.clip((s_xx + s_yy - 2.0 * reg) / 0.08, 0.0, 1.0)
        vy = grad_energy * vy + (1.0 - grad_energy) * mean_vy
        vx = grad_energy * vx + (1.0 - grad_energy) * mean_vx

    speed = np.hypot(vy, vx)
    scale = np.where(speed > max_speed_px_hr, max_speed_px_hr / np.maximum(speed, 1e-6), 1.0)
    return vy * scale, vx * scale


def advect_field_semi_lagrangian(
    field: np.ndarray,
    vy_px_hr: np.ndarray,
    vx_px_hr: np.ndarray,
    lead_hours: float,
) -> np.ndarray:
    """Backward semi-Lagrangian bilinear advection preserving NaN missing mask."""
    height, width = field.shape
    yy, xx = np.meshgrid(
        np.arange(height, dtype=np.float64),
        np.arange(width, dtype=np.float64),
        indexing="ij",
    )
    src_y = np.clip(yy - vy_px_hr * lead_hours, 0.0, height - 1.0)
    src_x = np.clip(xx - vx_px_hr * lead_hours, 0.0, width - 1.0)
    coords = np.array([src_y, src_x])

    valid = np.isfinite(field)
    if np.all(valid):
        return map_coordinates(field.astype(np.float64), coords, order=1, mode="nearest")

    clean = np.where(valid, field.astype(np.float64), 0.0)
    adv_val = map_coordinates(clean, coords, order=1, mode="nearest")
    adv_mask = map_coordinates(valid.astype(np.float64), coords, order=1, mode="nearest")
    return np.where(adv_mask >= 0.75, adv_val, np.nan)


def _isotonic_pav_1d(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pure NumPy Pool-Adjacent-Violators (PAV) monotonic non-decreasing calibration."""
    order = np.argsort(x)
    xs = x[order]
    ys = y[order].astype(np.float64)

    # Block stacks: [sum_y, count, min_x, max_x]
    blocks: list[list[float]] = []
    for xi, yi in zip(xs, ys):
        blocks.append([float(yi), 1.0, float(xi), float(xi)])
        while len(blocks) >= 2:
            prev_mean = blocks[-2][0] / blocks[-2][1]
            curr_mean = blocks[-1][0] / blocks[-1][1]
            if prev_mean <= curr_mean + 1e-12:
                break
            b_last = blocks.pop()
            blocks[-1][0] += b_last[0]
            blocks[-1][1] += b_last[1]
            blocks[-1][3] = b_last[3]

    knots_x = []
    knots_y = []
    for s_y, cnt, x_lo, x_hi in blocks:
        val = np.clip(s_y / cnt, 0.0, 1.0)
        knots_x.extend([x_lo, x_hi])
        knots_y.extend([val, val])
    return np.asarray(knots_x, dtype=np.float64), np.asarray(knots_y, dtype=np.float64)


class ClimatologyBaseline:
    """L0a: Training-period empirical zone climatology."""

    def __init__(self, thresholds_mm: Sequence[float] = (10.0, 20.0, 30.0), num_members: int = 16) -> None:
        self.thresholds_mm = tuple(sorted(float(t) for t in thresholds_mm))
        self.num_members = int(num_members)
        self.lead_probs_: np.ndarray | None = None
        self.lead_member_quantiles_: np.ndarray | None = None

    def fit(self, train_split: dict[str, np.ndarray], **_: Any) -> ClimatologyBaseline:
        z_true = np.asarray(train_split["zone_target_mm"], dtype=np.float64)  # [N, L, Z]
        n_leads = z_true.shape[1]
        u_grid = (np.arange(self.num_members, dtype=np.float64) + 0.5) / self.num_members

        lead_probs = np.zeros((n_leads, len(self.thresholds_mm)), dtype=np.float64)
        lead_quants = np.zeros((n_leads, self.num_members), dtype=np.float64)
        for k in range(n_leads):
            vals = z_true[:, k, :]
            finite = vals[np.isfinite(vals)]
            if finite.size == 0:
                continue
            for t_idx, thr in enumerate(self.thresholds_mm):
                lead_probs[k, t_idx] = float(np.mean(finite >= thr))
            lead_quants[k] = np.quantile(finite, u_grid)
        self.lead_probs_ = enforce_probability_monotonicity(lead_probs)
        self.lead_member_quantiles_ = lead_quants
        return self

    def predict_split(self, split_data: dict[str, np.ndarray], **_: Any) -> BaselinePrediction:
        if self.lead_probs_ is None or self.lead_member_quantiles_ is None:
            raise RuntimeError("ClimatologyBaseline must be fitted first")
        hrrr = np.asarray(split_data["hrrr_lead_qpf"], dtype=np.float64)
        n_iss, n_leads, height, width = hrrr.shape
        deg = np.asarray(split_data["zone_degraded"], dtype=bool)
        n_zones = deg.shape[-1]

        members = np.broadcast_to(
            self.lead_member_quantiles_[None, :, :, None],
            (n_iss, n_leads, self.num_members, n_zones),
        ).copy()
        members = np.where(deg[:, :, None, :], np.nan, members)

        probs = np.broadcast_to(
            self.lead_probs_[None, :, None, :],
            (n_iss, n_leads, n_zones, len(self.thresholds_mm)),
        ).copy()
        probs = np.where(deg[..., None], np.nan, probs)

        q_vals = np.quantile(self.lead_member_quantiles_, [0.10, 0.50, 0.90], axis=-1)  # [3, L]
        quants = np.broadcast_to(
            np.moveaxis(q_vals, 0, -1)[None, :, None, :],
            (n_iss, n_leads, n_zones, 3),
        ).copy()
        quants = np.where(deg[..., None], np.nan, quants)

        det_grid = np.broadcast_to(
            np.median(self.lead_member_quantiles_, axis=-1)[None, :, None, None],
            (n_iss, n_leads, height, width),
        ).copy()
        return BaselinePrediction(
            model_name="climatology",
            member_zone_means=members,
            exceedance_probs=probs,
            quantiles=quants,
            degraded=deg,
            deterministic_grid=det_grid,
            thresholds_mm=self.thresholds_mm,
        )


class OperationalHRRRBaseline:
    """L0b: Latest causally available operational HRRR forecast (`available_at <= T`)."""

    def __init__(self, thresholds_mm: Sequence[float] = (10.0, 20.0, 30.0), num_members: int = 16) -> None:
        self.thresholds_mm = tuple(sorted(float(t) for t in thresholds_mm))
        self.num_members = int(num_members)
        self.residual_multipliers_: np.ndarray | None = None

    def fit(self, train_split: dict[str, np.ndarray], **_: Any) -> OperationalHRRRBaseline:
        hrrr = np.asarray(train_split["hrrr_lead_qpf"], dtype=np.float64)
        truth = np.asarray(train_split["target_qpe"], dtype=np.float64)
        valid = np.isfinite(hrrr) & np.isfinite(truth) & (hrrr >= 1.0)
        if np.any(valid):
            ratios = np.clip((truth[valid] + 0.5) / (hrrr[valid] + 0.5), 0.15, 2.6)
        else:
            ratios = np.linspace(0.6, 1.5, 32)
        u_grid = (np.arange(self.num_members, dtype=np.float64) + 0.5) / self.num_members
        self.residual_multipliers_ = np.quantile(ratios, u_grid)
        return self

    def predict_split(self, split_data: dict[str, np.ndarray], **_: Any) -> BaselinePrediction:
        if self.residual_multipliers_ is None:
            raise RuntimeError("OperationalHRRRBaseline must be fitted first")
        hrrr = np.asarray(split_data["hrrr_lead_qpf"], dtype=np.float64)  # [N, L, H, W]
        zone_ids = np.asarray(split_data["zone_ids"], dtype=np.int32)
        pixel_weights = np.asarray(split_data["pixel_weights"], dtype=np.float64)
        n_zones = int(np.max(zone_ids)) + 1

        # Dress HRRR with empirical training residual multipliers while respecting missing truth/obs mask
        ens_grid = np.maximum(0.0, hrrr[:, :, None, :, :] * self.residual_multipliers_[None, None, :, None, None])
        agg = aggregate_zone_ensemble(
            ens_grid,
            zone_ids=zone_ids,
            num_zones=n_zones,
            pixel_weights=pixel_weights,
            thresholds_mm=self.thresholds_mm,
        )
        return BaselinePrediction(
            model_name="hrrr_raw",
            member_zone_means=agg.member_zone_means,
            exceedance_probs=agg.exceedance_probs,
            quantiles=agg.quantiles,
            degraded=agg.degraded,
            deterministic_grid=hrrr,
            thresholds_mm=self.thresholds_mm,
        )


class OpticalFlowStepsBaseline:
    """L0c: Pure NumPy/SciPy semi-Lagrangian optical flow + AR(1) stochastic motion & cascade ensemble."""

    def __init__(
        self,
        thresholds_mm: Sequence[float] = (10.0, 20.0, 30.0),
        num_members: int = 16,
        blend_with_hrrr: bool = False,
    ) -> None:
        self.thresholds_mm = tuple(sorted(float(t) for t in thresholds_mm))
        self.num_members = int(num_members)
        self.blend_with_hrrr = bool(blend_with_hrrr)
        self.motion_noise_std_px_hr_: float = 1.6
        self.cascade_log_std_: float = 0.22

    def fit(self, train_split: dict[str, np.ndarray], **_: Any) -> OpticalFlowStepsBaseline:
        # Calibrate log-rain innovation spread from training radar-to-lead1 evolution
        ctx = np.asarray(train_split["context"], dtype=np.float64)
        truth = np.asarray(train_split["target_qpe"], dtype=np.float64)
        r_now = ctx[:, _CH["mrms_r_m00"]]
        r_lead1 = truth[:, 0]
        valid = np.isfinite(r_now) & np.isfinite(r_lead1) & (r_now > 1.0)
        if np.any(valid):
            diff = np.log1p(r_lead1[valid]) - np.log1p(r_now[valid])
            self.cascade_log_std_ = float(np.clip(np.std(diff) * 0.45, 0.12, 0.45))
        return self

    def predict_split(
        self,
        split_data: dict[str, np.ndarray],
        seed: int = 42,
        window_offset_minutes: float = 30.0,
    ) -> BaselinePrediction:
        ctx = np.asarray(split_data["context"], dtype=np.float64)
        hrrr = np.asarray(split_data["hrrr_lead_qpf"], dtype=np.float64)
        zone_ids = np.asarray(split_data["zone_ids"], dtype=np.int32)
        pixel_weights = np.asarray(split_data["pixel_weights"], dtype=np.float64)
        n_zones = int(np.max(zone_ids)) + 1

        n_iss, n_leads, height, width = hrrr.shape
        rng = np.random.default_rng(seed)
        ens_grid = np.zeros((n_iss, n_leads, self.num_members, height, width), dtype=np.float64)
        det_grid = np.zeros((n_iss, n_leads, height, width), dtype=np.float64)

        for i in range(n_iss):
            r_m30 = ctx[i, _CH["mrms_r_m30"]]
            r_now = ctx[i, _CH["mrms_r_m00"]]
            vy, vx = estimate_lucas_kanade_flow(r_m30, r_now, dt_hours=0.5)

            # Time-correlated AR(1) velocity perturbations for each member across 6 hours
            dv_y = np.zeros(self.num_members, dtype=np.float64)
            dv_x = np.zeros(self.num_members, dtype=np.float64)
            rho = 0.80

            for k in range(n_leads):
                mid_hr = (window_offset_minutes + 60.0 * k + 30.0) / 60.0
                det_adv = advect_field_semi_lagrangian(r_now, vy, vx, lead_hours=mid_hr)
                # Exponential decay of pure radar extrapolation skill at longer leads
                decay = float(np.exp(-0.10 * max(0.0, mid_hr - 1.0)))
                det_adv = det_adv * decay

                if self.blend_with_hrrr:
                    w_rad = max(0.0, 1.0 - mid_hr / 3.0)
                    det_k = np.where(
                        np.isfinite(det_adv),
                        w_rad * det_adv + (1.0 - w_rad) * hrrr[i, k],
                        hrrr[i, k],
                    )
                else:
                    det_k = det_adv
                det_grid[i, k] = det_k

                dv_y = rho * dv_y + np.sqrt(1.0 - rho**2) * rng.normal(
                    0.0, self.motion_noise_std_px_hr_, size=self.num_members
                )
                dv_x = rho * dv_x + np.sqrt(1.0 - rho**2) * rng.normal(
                    0.0, self.motion_noise_std_px_hr_, size=self.num_members
                )
                for m in range(self.num_members):
                    mem_adv = advect_field_semi_lagrangian(
                        r_now, vy + dv_y[m], vx + dv_x[m], lead_hours=mid_hr
                    )
                    noise_field = gaussian_filter(
                        rng.normal(0.0, 1.0, size=(height, width)), sigma=2.5
                    )
                    noise_field = noise_field / max(float(np.std(noise_field)), 1e-6)
                    pert_scale = self.cascade_log_std_ * np.sqrt(min(mid_hr, 3.0))
                    mem_rain = np.where(
                        np.isfinite(mem_adv),
                        np.expm1(np.maximum(0.0, np.log1p(np.maximum(mem_adv * decay, 0.0)) + pert_scale * noise_field)),
                        np.nan,
                    )
                    if self.blend_with_hrrr:
                        w_rad = max(0.0, 1.0 - mid_hr / 3.0)
                        hrrr_pert = np.maximum(
                            0.0, hrrr[i, k] * float(np.exp(0.18 * noise_field.mean()))
                        )
                        mem_rain = np.where(
                            np.isfinite(mem_rain),
                            w_rad * mem_rain + (1.0 - w_rad) * hrrr_pert,
                            hrrr_pert,
                        )
                    ens_grid[i, k, m] = mem_rain

        agg = aggregate_zone_ensemble(
            ens_grid,
            zone_ids=zone_ids,
            num_zones=n_zones,
            pixel_weights=pixel_weights,
            thresholds_mm=self.thresholds_mm,
        )
        name = "hrrr_steps_blend" if self.blend_with_hrrr else "steps_optical_flow"
        return BaselinePrediction(
            model_name=name,
            member_zone_means=agg.member_zone_means,
            exceedance_probs=agg.exceedance_probs,
            quantiles=agg.quantiles,
            degraded=agg.degraded,
            deterministic_grid=det_grid,
            thresholds_mm=self.thresholds_mm,
        )


def _fit_l2_logistic(x: np.ndarray, y_bin: np.ndarray, l2_reg: float = 1.5) -> np.ndarray:
    """Exact analytic-gradient L2-regularized binary logistic regression via SciPy L-BFGS-B."""
    n_samples, n_feat = x.shape
    w0 = np.zeros(n_feat, dtype=np.float64)
    pos_rate = float(np.clip(np.mean(y_bin), 1e-4, 1.0 - 1e-4))
    w0[0] = float(np.log(pos_rate / (1.0 - pos_rate)))

    def _loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        logits = np.clip(x @ w, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        # log(1 + exp(logits)) - y * logits
        softplus = np.where(logits > 0, logits + np.log1p(np.exp(-logits)), np.log1p(np.exp(logits)))
        nll = float(np.mean(softplus - y_bin * logits))
        reg_pen = 0.5 * (l2_reg / max(n_samples, 1)) * float(np.sum(w[1:] ** 2))
        grad = (x.T @ (probs - y_bin)) / max(n_samples, 1)
        grad[1:] += (l2_reg / max(n_samples, 1)) * w[1:]
        return nll + reg_pen, grad

    res = minimize(_loss_and_grad, w0, method="L-BFGS-B", jac=True, options={"maxiter": 200})
    return res.x


def _fit_huber_quantile(
    x: np.ndarray,
    y: np.ndarray,
    tau: float,
    l2_reg: float = 1.0,
    delta: float = 0.25,
) -> np.ndarray:
    """Smooth Huberized pinball quantile regression solved with exact gradient via L-BFGS-B."""
    n_samples, n_feat = x.shape
    w0 = np.zeros(n_feat, dtype=np.float64)
    w0[0] = float(np.quantile(y, tau))

    def _loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        pred = x @ w
        u = y - pred
        abs_u = np.abs(u)
        quad = abs_u <= delta
        # Smooth Huber approximation to |u|, weighted asymmetrically by tau vs (1 - tau)
        asym_weight = np.where(u >= 0.0, tau, 1.0 - tau)
        huber_mag = np.where(quad, 0.5 * (u * u) / delta, abs_u - 0.5 * delta)
        loss = float(np.mean(asym_weight * huber_mag))
        reg_pen = 0.5 * (l2_reg / max(n_samples, 1)) * float(np.sum(w[1:] ** 2))

        dh_du = np.where(quad, u / delta, np.sign(u))
        dloss_dpred = -asym_weight * dh_du
        grad = (x.T @ dloss_dpred) / max(n_samples, 1)
        grad[1:] += (l2_reg / max(n_samples, 1)) * w[1:]
        return loss + reg_pen, grad

    res = minimize(_loss_and_grad, w0, method="L-BFGS-B", jac=True, options={"maxiter": 220})
    return res.x


class ZoneTabularProbabilisticBaseline:
    """L1: 10x10 km zone-level probabilistic & multi-quantile strong baseline with feature ablation.

    Feature ablation modes:
    - ``hrrr_precip_only``: Only delayed HRRR precipitation statistics & staleness.
    - ``hrrr_with_env``: Adds HRRR convective thermodynamic/kinematic environment (CAPE, CIN,
      0-6km wind shear, 850hPa moisture flux, 700-500hPa lapse rate).
    - ``full_latency_gap_fusion``: Adds real-time [T-60m, T] semi-Lagrangian advected MRMS rain &
      30-min intensification trend, GOES-R C13 brightness temperature & cloud-top cooling rate
      (-ΔTb/Δt), surface mesonet convergence/dewpoint/pressure jumps, and convective initiation
      physical interaction terms.
    """

    SUPPORTED_MODES = ("hrrr_precip_only", "hrrr_with_env", "full_latency_gap_fusion")
    QUANTILE_GRID = (0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95)

    def __init__(
        self,
        feature_mode: str = "full_latency_gap_fusion",
        thresholds_mm: Sequence[float] = (10.0, 20.0, 30.0),
        num_members: int = 16,
        prefer_lightgbm: bool = True,
    ) -> None:
        if feature_mode not in self.SUPPORTED_MODES:
            raise ValueError(f"Unsupported feature_mode {feature_mode!r}; expected {self.SUPPORTED_MODES}")
        self.feature_mode = feature_mode
        self.thresholds_mm = tuple(sorted(float(t) for t in thresholds_mm))
        self.num_members = int(num_members)
        self.use_lgbm = bool(prefer_lightgbm and _lgb is not None)

        self.feat_mean_: np.ndarray | None = None
        self.feat_std_: np.ndarray | None = None
        self.clf_models_: dict[float, Any] = {}
        self.quant_models_: dict[float, Any] = {}
        self.isotonic_calibrators_: dict[float, tuple[np.ndarray, np.ndarray]] = {}

    def _extract_zone_features(
        self,
        split_data: dict[str, np.ndarray],
        window_offset_minutes: float = 30.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build ``[N_iss, L, N_zones, D_feat]`` physical feature tensor and zone valid mask."""
        ctx = np.asarray(split_data["context"], dtype=np.float64)
        hrrr = np.asarray(split_data["hrrr_lead_qpf"], dtype=np.float64)
        zone_ids = np.asarray(split_data["zone_ids"], dtype=np.int32)
        pixel_weights = np.asarray(split_data["pixel_weights"], dtype=np.float64)
        n_zones = int(np.max(zone_ids)) + 1
        n_iss, n_leads, height, width = hrrr.shape

        def _zmean(arr_2d_or_nd: np.ndarray, min_frac: float = 0.50) -> np.ndarray:
            return compute_zone_areal_means(
                arr_2d_or_nd,
                zone_ids=zone_ids,
                num_zones=n_zones,
                pixel_weights=pixel_weights,
                min_valid_fraction=min_frac,
                forbid_negative=False,
            ).zone_means

        def _zmax(arr_nd: np.ndarray) -> np.ndarray:
            lead_s = arr_nd.shape[:-2]
            flat = arr_nd.reshape(-1, height * width)
            z_flat = zone_ids.ravel()
            out = np.zeros((flat.shape[0], n_zones), dtype=np.float64)
            for z in range(n_zones):
                sub = flat[:, z_flat == z]
                finite_any = np.isfinite(sub)
                safe = np.where(finite_any, sub, -1e9)
                mx = np.max(safe, axis=1)
                out[:, z] = np.where(np.any(finite_any, axis=1), mx, np.nan)
            return out.reshape(*lead_s, n_zones)

        hrrr_zm = _zmean(hrrr)  # [N, L, Z]
        hrrr_zmax = _zmax(hrrr)  # [N, L, Z]
        staleness = np.broadcast_to(
            _zmean(ctx[:, _CH["hrrr_staleness_min"]])[:, None, :], (n_iss, n_leads, n_zones)
        )
        lead_hrs = np.array(
            [(window_offset_minutes + 60.0 * k + 30.0) / 60.0 for k in range(n_leads)],
            dtype=np.float64,
        )
        lead_feat = np.broadcast_to(lead_hrs[None, :, None], (n_iss, n_leads, n_zones))
        lead_sq = lead_feat**2

        feats = [
            np.log1p(np.maximum(hrrr_zm, 0.0)),
            np.log1p(np.maximum(hrrr_zmax, 0.0)),
            np.sqrt(np.maximum(hrrr_zm, 0.0)),
            lead_feat,
            lead_sq,
            staleness / 60.0,
        ]

        if self.feature_mode in ("hrrr_with_env", "full_latency_gap_fusion"):
            cape_z = np.broadcast_to(_zmean(ctx[:, _CH["hrrr_sbcape_j_kg"]])[:, None, :], (n_iss, n_leads, n_zones))
            cin_z = np.broadcast_to(_zmean(ctx[:, _CH["hrrr_sbcin_j_kg"]])[:, None, :], (n_iss, n_leads, n_zones))
            shear_z = np.broadcast_to(_zmean(ctx[:, _CH["hrrr_shear_0_6km_m_s"]])[:, None, :], (n_iss, n_leads, n_zones))
            mflux_z = np.broadcast_to(_zmean(ctx[:, _CH["hrrr_moisture_flux_850"]])[:, None, :], (n_iss, n_leads, n_zones))
            lapse_z = np.broadcast_to(_zmean(ctx[:, _CH["hrrr_lapse_rate_700_500"]])[:, None, :], (n_iss, n_leads, n_zones))

            cape_norm = np.maximum(cape_z, 0.0) / 2000.0
            cin_inhib = np.abs(np.minimum(cin_z, 0.0)) / 50.0
            cape_shear = cape_norm * (shear_z / 20.0)
            cape_over_cin = cape_norm / (1.0 + cin_inhib)
            feats.extend([cape_norm, cin_inhib, shear_z / 20.0, mflux_z, lapse_z, cape_shear, cape_over_cin])

        if self.feature_mode == "full_latency_gap_fusion":
            # Advect latency-gap real-time observations along estimated storm motion vector
            adv_mrms = np.zeros((n_iss, n_leads, height, width), dtype=np.float64)
            adv_trend = np.zeros((n_iss, n_leads, height, width), dtype=np.float64)
            adv_cool = np.zeros((n_iss, n_leads, height, width), dtype=np.float64)
            adv_tb_dep = np.zeros((n_iss, n_leads, height, width), dtype=np.float64)
            adv_conv = np.zeros((n_iss, n_leads, height, width), dtype=np.float64)
            adv_dtd = np.zeros((n_iss, n_leads, height, width), dtype=np.float64)
            adv_dp = np.zeros((n_iss, n_leads, height, width), dtype=np.float64)

            for i in range(n_iss):
                r_m30 = ctx[i, _CH["mrms_r_m30"]]
                r_now = ctx[i, _CH["mrms_r_m00"]]
                trend = ctx[i, _CH["mrms_trend_30m"]]
                cool = np.maximum(0.0, -ctx[i, _CH["goes_cooling_rate_k_30m"]])
                tb_dep = np.maximum(0.0, 272.0 - ctx[i, _CH["goes_tb_c13_k"]])
                s_conv = ctx[i, _CH["sfc_convergence_1e4"]]
                s_dtd = ctx[i, _CH["sfc_dewpoint_change_k"]]
                s_dp = ctx[i, _CH["sfc_pressure_jump_hpa"]]

                # Use radar optical flow when radar valid fraction >= 50%, else GOES cloud-top gradient motion / environment drift
                if float(np.mean(np.isfinite(r_now))) >= 0.50:
                    vy, vx = estimate_lucas_kanade_flow(r_m30, r_now, dt_hours=0.5)
                else:
                    vy = np.zeros((height, width), dtype=np.float64)
                    vx = np.full((height, width), 6.0, dtype=np.float64)

                for k, mid_hr in enumerate(lead_hrs):
                    # Storm propagation vector is typically ~0.85x echo motion for CI trigger zones
                    adv_mrms[i, k] = advect_field_semi_lagrangian(r_now, vy, vx, lead_hours=mid_hr)
                    adv_trend[i, k] = advect_field_semi_lagrangian(trend, vy, vx, lead_hours=mid_hr)
                    adv_cool[i, k] = advect_field_semi_lagrangian(cool, 0.85 * vy, 0.85 * vx, lead_hours=mid_hr - 0.35)
                    adv_tb_dep[i, k] = advect_field_semi_lagrangian(tb_dep, 0.85 * vy, 0.85 * vx, lead_hours=mid_hr - 0.35)
                    adv_conv[i, k] = advect_field_semi_lagrangian(s_conv, 0.85 * vy, 0.85 * vx, lead_hours=mid_hr - 0.35)
                    adv_dtd[i, k] = advect_field_semi_lagrangian(s_dtd, 0.85 * vy, 0.85 * vx, lead_hours=mid_hr - 0.35)
                    adv_dp[i, k] = advect_field_semi_lagrangian(s_dp, vy, vx, lead_hours=mid_hr - 0.25)

            obs_cov = np.broadcast_to(_zmean(ctx[:, _CH["valid_obs_mask"]], min_frac=0.01)[:, None, :], (n_iss, n_leads, n_zones))
            terrain_z = np.broadcast_to(_zmean(ctx[:, _CH["terrain_elevation_m"]])[:, None, :] / 500.0, (n_iss, n_leads, n_zones))

            # Where radar is missing (NaN), replace missing radar feature with 0 *and* pass explicit radar_missing indicator
            mrms_zm_raw = _zmean(adv_mrms, min_frac=0.50)
            mrms_zmax_raw = _zmax(adv_mrms)
            trend_zm_raw = _zmean(adv_trend, min_frac=0.50)
            radar_avail = np.isfinite(mrms_zm_raw).astype(np.float64)

            mrms_zm = np.where(np.isfinite(mrms_zm_raw), np.maximum(mrms_zm_raw, 0.0), 0.0)
            mrms_zmax = np.where(np.isfinite(mrms_zmax_raw), np.maximum(mrms_zmax_raw, 0.0), 0.0)
            trend_zm = np.where(np.isfinite(trend_zm_raw), trend_zm_raw, 0.0)

            cool_zm = np.nan_to_num(_zmean(adv_cool), nan=0.0)
            cool_zmax = np.nan_to_num(_zmax(adv_cool), nan=0.0)
            tb_zm = np.nan_to_num(_zmean(adv_tb_dep), nan=0.0)
            conv_zm = np.nan_to_num(_zmean(adv_conv), nan=0.0)
            dtd_zm = np.nan_to_num(_zmean(adv_dtd), nan=0.0)
            dp_zm = np.nan_to_num(_zmean(adv_dp), nan=0.0)

            # Physical interaction terms:
            # 1) CI trigger index: high CAPE * rapid GOES cloud-top cooling * boundary-layer moisture convergence
            ci_lifecycle = np.exp(-0.12 * (lead_feat - 1.8) ** 2)
            ci_trigger = np.log1p(
                cape_norm * (cool_zm / 12.0) * (1.0 + np.maximum(conv_zm, 0.0) / 3.0) * ci_lifecycle
            )
            ci_peak_trigger = np.log1p(
                cape_norm * (cool_zmax / 12.0) * (1.0 + np.maximum(dtd_zm, 0.0) / 2.5) * ci_lifecycle
            )
            # 2) MCS gust-front propagation index (log1p-scaled to match log1p target space without exp blowup)
            mcs_index = np.log1p(mrms_zm * (1.0 + np.maximum(dp_zm, 0.0) / 3.0) * np.exp(-0.06 * lead_feat))
            # 3) Latency-gap surprise in log1p rain space
            radar_minus_hrrr = (np.log1p(mrms_zm) - np.log1p(np.maximum(hrrr_zm, 0.0))) * radar_avail

            feats.extend(
                [
                    np.log1p(mrms_zm),
                    np.log1p(mrms_zmax),
                    np.sqrt(mrms_zm),
                    np.tanh(trend_zm / 15.0),
                    cool_zm / 15.0,
                    cool_zmax / 15.0,
                    tb_zm / 40.0,
                    conv_zm,
                    dtd_zm,
                    dp_zm,
                    ci_trigger,
                    ci_peak_trigger,
                    mcs_index,
                    radar_minus_hrrr,
                    radar_avail,
                    obs_cov,
                    terrain_z,
                ]
            )

        feat_tensor = np.stack(feats, axis=-1)  # [N, L, Z, D]
        degraded = np.asarray(split_data["zone_degraded"], dtype=bool)
        return feat_tensor, degraded

    def _design_matrix(self, raw_x: np.ndarray, fit_scaler: bool = False) -> np.ndarray:
        safe_x = np.nan_to_num(raw_x, nan=0.0, posinf=0.0, neginf=0.0)
        if fit_scaler:
            self.feat_mean_ = np.mean(safe_x, axis=0)
            std = np.std(safe_x, axis=0)
            self.feat_std_ = np.where(std > 1e-6, std, 1.0)
        assert self.feat_mean_ is not None and self.feat_std_ is not None
        norm_x = (safe_x - self.feat_mean_) / self.feat_std_
        ones = np.ones((norm_x.shape[0], 1), dtype=np.float64)
        return np.concatenate([ones, norm_x], axis=1)

    def fit(
        self,
        train_split: dict[str, np.ndarray],
        cal_prob_split: dict[str, np.ndarray] | None = None,
        seed: int = 42,
    ) -> ZoneTabularProbabilisticBaseline:
        feat_tr, deg_tr = self._extract_zone_features(train_split)
        y_tr = np.asarray(train_split["zone_target_mm"], dtype=np.float64)
        valid_tr = (~deg_tr) & np.isfinite(y_tr)

        x_flat_raw = feat_tr[valid_tr]
        y_flat = np.log1p(np.maximum(y_tr[valid_tr], 0.0))
        y_mm = np.maximum(y_tr[valid_tr], 0.0)
        x_mat = self._design_matrix(x_flat_raw, fit_scaler=True)

        self.clf_models_.clear()
        self.quant_models_.clear()
        self.isotonic_calibrators_.clear()

        for thr in self.thresholds_mm:
            y_bin = (y_mm >= thr).astype(np.float64)
            if self.use_lgbm:
                clf = _lgb.LGBMClassifier(
                    n_estimators=120,
                    learning_rate=0.05,
                    num_leaves=15,
                    min_child_samples=25,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    random_state=seed,
                    verbose=-1,
                )
                clf.fit(x_mat[:, 1:], y_bin.astype(int))
                self.clf_models_[thr] = clf
            else:
                self.clf_models_[thr] = _fit_l2_logistic(x_mat, y_bin, l2_reg=2.0)

        for tau in self.QUANTILE_GRID:
            if self.use_lgbm:
                q_reg = _lgb.LGBMRegressor(
                    objective="quantile",
                    alpha=tau,
                    n_estimators=120,
                    learning_rate=0.05,
                    num_leaves=15,
                    min_child_samples=25,
                    random_state=seed,
                    verbose=-1,
                )
                q_reg.fit(x_mat[:, 1:], y_flat)
                self.quant_models_[tau] = q_reg
            else:
                self.quant_models_[tau] = _fit_huber_quantile(x_mat, y_flat, tau=tau, l2_reg=1.5)

        if cal_prob_split is not None:
            feat_cal, deg_cal = self._extract_zone_features(cal_prob_split)
            y_cal = np.asarray(cal_prob_split["zone_target_mm"], dtype=np.float64)
            valid_cal = (~deg_cal) & np.isfinite(y_cal)
            if np.any(valid_cal):
                x_cal = self._design_matrix(feat_cal[valid_cal], fit_scaler=False)
                y_cal_mm = y_cal[valid_cal]
                for thr in self.thresholds_mm:
                    raw_p = self._raw_prob(thr, x_cal)
                    y_bin_cal = (y_cal_mm >= thr).astype(np.float64)
                    if np.sum(y_bin_cal) >= 3:
                        self.isotonic_calibrators_[thr] = _isotonic_pav_1d(raw_p, y_bin_cal)

        return self

    def _raw_prob(self, thr: float, x_mat: np.ndarray) -> np.ndarray:
        model = self.clf_models_[thr]
        if self.use_lgbm:
            return np.asarray(model.predict_proba(x_mat[:, 1:])[:, 1], dtype=np.float64)
        logits = np.clip(x_mat @ model, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-logits))

    def _raw_log_quantile(self, tau: float, x_mat: np.ndarray) -> np.ndarray:
        model = self.quant_models_[tau]
        if self.use_lgbm:
            return np.asarray(model.predict(x_mat[:, 1:]), dtype=np.float64)
        return np.asarray(x_mat @ model, dtype=np.float64)

    def predict_split(self, split_data: dict[str, np.ndarray], **_: Any) -> BaselinePrediction:
        if self.feat_mean_ is None:
            raise RuntimeError("ZoneTabularProbabilisticBaseline must be fitted first")

        feat_tensor, deg = self._extract_zone_features(split_data)
        n_iss, n_leads, n_zones, n_feat = feat_tensor.shape
        x_mat = self._design_matrix(feat_tensor.reshape(-1, n_feat), fit_scaler=False)

        # 1. Calibrated exceedance probabilities with guaranteed multi-threshold monotonicity
        prob_cols = []
        for thr in self.thresholds_mm:
            p = self._raw_prob(thr, x_mat)
            if thr in self.isotonic_calibrators_:
                kx, ky = self.isotonic_calibrators_[thr]
                p = np.interp(p, kx, ky)
            prob_cols.append(p)
        probs_flat = enforce_probability_monotonicity(np.stack(prob_cols, axis=-1))
        probs = probs_flat.reshape(n_iss, n_leads, n_zones, len(self.thresholds_mm))
        probs = np.where(deg[..., None], np.nan, probs)

        # 2. Non-crossing quantile curves -> 16 coherent ensemble members via inverse-CDF sampling
        q_log_cols = [np.clip(self._raw_log_quantile(tau, x_mat), 0.0, 4.35) for tau in self.QUANTILE_GRID]
        q_mm_raw = np.expm1(np.stack(q_log_cols, axis=-1))
        # Enforce non-crossing quantiles via cumulative max across ascending tau
        q_mm_sorted = np.maximum.accumulate(q_mm_raw, axis=-1)

        u_members = (np.arange(self.num_members, dtype=np.float64) + 0.5) / self.num_members
        tau_knots = np.array([0.0, *self.QUANTILE_GRID, 1.0], dtype=np.float64)
        q_ext = np.concatenate(
            [
                np.maximum(0.0, 0.5 * q_mm_sorted[:, :1]),
                q_mm_sorted,
                q_mm_sorted[:, -1:] * 1.12,
            ],
            axis=-1,
        )
        # Vectorized piecewise-linear interpolation across knots for all zone-lead samples
        members_flat = np.zeros((q_mm_sorted.shape[0], self.num_members), dtype=np.float64)
        for m_idx, u_val in enumerate(u_members):
            right_idx = int(np.searchsorted(tau_knots, u_val, side="right"))
            right_idx = min(max(right_idx, 1), len(tau_knots) - 1)
            left_idx = right_idx - 1
            w = (u_val - tau_knots[left_idx]) / max(tau_knots[right_idx] - tau_knots[left_idx], 1e-9)
            members_flat[:, m_idx] = (1.0 - w) * q_ext[:, left_idx] + w * q_ext[:, right_idx]

        members = np.moveaxis(
            members_flat.reshape(n_iss, n_leads, n_zones, self.num_members), -1, 2
        )  # [N, L, M, Z]
        members = np.where(deg[:, :, None, :], np.nan, members)

        # Extract P10, P50, P90 directly from quantile grid indices (0.10 -> idx 1, 0.50 -> idx 3, 0.90 -> idx 5)
        quants = q_mm_sorted[:, [1, 3, 5]].reshape(n_iss, n_leads, n_zones, 3)
        quants = np.where(deg[..., None], np.nan, quants)

        # Reconstruct smooth spatial median field for multi-scale 1/5/20 km FSS evaluation
        zone_ids = np.asarray(split_data["zone_ids"], dtype=np.int32)
        hrrr = np.asarray(split_data["hrrr_lead_qpf"], dtype=np.float64)
        height, width = hrrr.shape[-2], hrrr.shape[-1]
        p50_zones = quants[..., 1]  # [N, L, Z]
        det_grid = np.zeros_like(hrrr)
        for i in range(n_iss):
            for k in range(n_leads):
                z_map_field = p50_zones[i, k][zone_ids]
                valid_z = np.isfinite(z_map_field)
                smooth = gaussian_filter(np.where(valid_z, z_map_field, 0.0), sigma=1.4)
                w_smooth = gaussian_filter(valid_z.astype(np.float64), sigma=1.4)
                det_grid[i, k] = np.where(valid_z & (w_smooth > 1e-4), smooth / np.maximum(w_smooth, 1e-4), np.nan)

        model_tag = {
            "hrrr_precip_only": "l1_hrrr_precip",
            "hrrr_with_env": "l1_hrrr_env",
            "full_latency_gap_fusion": "l1_full_fusion",
        }[self.feature_mode]
        return BaselinePrediction(
            model_name=model_tag,
            member_zone_means=members,
            exceedance_probs=probs,
            quantiles=quants,
            degraded=deg,
            deterministic_grid=det_grid,
            thresholds_mm=self.thresholds_mm,
        )


MODEL_REGISTRY: tuple[str, ...] = (
    "climatology",
    "hrrr_raw",
    "steps_optical_flow",
    "hrrr_steps_blend",
    "l1_hrrr_precip",
    "l1_hrrr_env",
    "l1_full_fusion",
)


def build_baseline_model(model_name: str, num_members: int = 16) -> Any:
    """Instantiate a registered L0 or L1 baseline model by canonical name."""
    if model_name == "climatology":
        return ClimatologyBaseline(num_members=num_members)
    if model_name == "hrrr_raw":
        return OperationalHRRRBaseline(num_members=num_members)
    if model_name == "steps_optical_flow":
        return OpticalFlowStepsBaseline(num_members=num_members, blend_with_hrrr=False)
    if model_name == "hrrr_steps_blend":
        return OpticalFlowStepsBaseline(num_members=num_members, blend_with_hrrr=True)
    if model_name == "l1_hrrr_precip":
        return ZoneTabularProbabilisticBaseline(feature_mode="hrrr_precip_only", num_members=num_members)
    if model_name == "l1_hrrr_env":
        return ZoneTabularProbabilisticBaseline(feature_mode="hrrr_with_env", num_members=num_members)
    if model_name == "l1_full_fusion":
        return ZoneTabularProbabilisticBaseline(feature_mode="full_latency_gap_fusion", num_members=num_members)
    raise ValueError(f"Unknown model_name {model_name!r}; available: {MODEL_REGISTRY}")
