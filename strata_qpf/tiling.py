"""STRATA overlapping spatial tile extraction, 2D raised-cosine / Tukey blending window,
seamless partition-of-unity stitching, and training-only convective oversampling.

Reference:
Hu et al. (2026), STRATA: Scaling Storm-Resolving Atmospheric AI Simulation to the Entire Planet,
arXiv:2606.31248.
"""

from __future__ import annotations

import numpy as np

from strata_qpf.protocol import ProtocolViolationError


def _cosine_taper_1d(length: int, overlap: float, min_edge_weight: float = 1e-4) -> np.ndarray:
    if length <= 0:
        raise ValueError("Tile length must be positive")
    if not (0.0 <= overlap < 0.9):
        raise ValueError("overlap must lie in [0.0, 0.9)")
    margin = int(round(length * overlap))
    if margin <= 0:
        return np.ones(length, dtype=np.float64)
    margin = min(margin, length // 2)
    weights = np.ones(length, dtype=np.float64)
    if margin > 0:
        # Smooth C^1 raised-cosine ramp from min_edge_weight at outer boundary to 1.0 at interior margin
        t = (np.arange(margin, dtype=np.float64) + 0.5) / float(margin)
        ramp = 0.5 * (1.0 - np.cos(np.pi * t))
        ramp = min_edge_weight + (1.0 - min_edge_weight) * ramp
        weights[:margin] = ramp
        weights[-margin:] = ramp[::-1]
    return weights


def cosine_window_2d(
    tile_size: int | tuple[int, int],
    overlap: float = 0.25,
    min_edge_weight: float = 1e-4,
) -> np.ndarray:
    """Construct a separable 2D raised-cosine (Tukey) blending window of shape ``(H_t, W_t)``."""
    if isinstance(tile_size, int):
        th, tw = tile_size, tile_size
    else:
        th, tw = int(tile_size[0]), int(tile_size[1])
    wy = _cosine_taper_1d(th, overlap, min_edge_weight=min_edge_weight)
    wx = _cosine_taper_1d(tw, overlap, min_edge_weight=min_edge_weight)
    return wy[:, None] * wx[None, :]


def compute_tile_starts(length: int, tile_size: int, overlap: float = 0.25) -> list[int]:
    """Compute deterministic 1D tile start indices covering ``[0, length)`` completely."""
    if tile_size <= 0 or length <= 0:
        raise ValueError("length and tile_size must be positive")
    if tile_size > length:
        raise ValueError(f"tile_size ({tile_size}) cannot exceed domain length ({length})")
    if not (0.0 <= overlap < 0.9):
        raise ValueError("overlap must lie in [0.0, 0.9)")
    margin = int(round(tile_size * overlap))
    stride = max(1, tile_size - margin)
    starts = list(range(0, length - tile_size + 1, stride))
    if not starts or starts[-1] != length - tile_size:
        starts.append(length - tile_size)
    return starts


def extract_overlapping_tiles(
    field: np.ndarray,
    tile_size: int | tuple[int, int] = 128,
    overlap: float = 0.25,
) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Slice an array of shape ``[..., H, W]`` into overlapping spatial tiles.

    Returns:
        tiles: ``[N_tiles, ..., H_t, W_t]``
        coords: list of ``(y0, x0)`` top-left pixel coordinates in the full domain.
    """
    arr = np.asarray(field)
    if arr.ndim < 2:
        raise ValueError("field must have at least 2 spatial dimensions [..., H, W]")
    th, tw = (tile_size, tile_size) if isinstance(tile_size, int) else (int(tile_size[0]), int(tile_size[1]))
    height, width = arr.shape[-2], arr.shape[-1]
    y_starts = compute_tile_starts(height, th, overlap=overlap)
    x_starts = compute_tile_starts(width, tw, overlap=overlap)

    tiles = []
    coords: list[tuple[int, int]] = []
    for y0 in y_starts:
        for x0 in x_starts:
            tiles.append(arr[..., y0 : y0 + th, x0 : x0 + tw])
            coords.append((y0, x0))
    return np.stack(tiles, axis=0), coords


def stitch_overlapping_tiles(
    tiles: np.ndarray,
    coords: list[tuple[int, int]],
    full_shape: tuple[int, ...],
    overlap: float = 0.25,
) -> np.ndarray:
    """Seamlessly blend overlapping spatial tiles back to ``full_shape`` via cosine-window
    partition-of-unity normalization:
        ``F(y, x) = (sum_k W_k(y, x) * T_k(y, x)) / (sum_k W_k(y, x))``.
    """
    tile_arr = np.asarray(tiles, dtype=np.float64)
    if tile_arr.ndim < 3:
        raise ValueError("tiles must have shape [N_tiles, ..., H_t, W_t]")
    if len(coords) != tile_arr.shape[0]:
        raise ValueError("coords length must equal tiles.shape[0]")
    if len(full_shape) != tile_arr.ndim - 1:
        raise ValueError(
            f"full_shape {full_shape} rank must match single-tile rank {tile_arr.ndim - 1}"
        )

    th, tw = tile_arr.shape[-2], tile_arr.shape[-1]
    height, width = full_shape[-2], full_shape[-1]
    window = cosine_window_2d((th, tw), overlap=overlap)

    numerator = np.zeros(full_shape, dtype=np.float64)
    denominator = np.zeros((height, width), dtype=np.float64)
    nan_present = np.isnan(tile_arr).any()

    if not nan_present:
        for idx, (y0, x0) in enumerate(coords):
            if y0 < 0 or x0 < 0 or y0 + th > height or x0 + tw > width:
                raise ValueError(f"Tile coordinate {(y0, x0)} exceeds full_shape {(height, width)}")
            numerator[..., y0 : y0 + th, x0 : x0 + tw] += tile_arr[idx] * window
            denominator[y0 : y0 + th, x0 : x0 + tw] += window
        if np.any(denominator <= 0.0):
            raise ValueError("Tile coordinates do not cover the entire output domain")
        stitched = numerator / denominator
    else:
        weight_accum = np.zeros(full_shape, dtype=np.float64)
        coverage = np.zeros((height, width), dtype=np.bool_)
        for idx, (y0, x0) in enumerate(coords):
            if y0 < 0 or x0 < 0 or y0 + th > height or x0 + tw > width:
                raise ValueError(f"Tile coordinate {(y0, x0)} exceeds full_shape {(height, width)}")
            t_slice = tile_arr[idx]
            valid = np.isfinite(t_slice)
            w_eff = np.where(valid, window, 0.0)
            numerator[..., y0 : y0 + th, x0 : x0 + tw] += np.where(valid, t_slice, 0.0) * window
            weight_accum[..., y0 : y0 + th, x0 : x0 + tw] += w_eff
            coverage[y0 : y0 + th, x0 : x0 + tw] = True
        if not np.all(coverage):
            raise ValueError("Tile coordinates do not cover the entire output domain")
        stitched = np.where(weight_accum > 0.0, numerator / np.maximum(weight_accum, 1e-12), np.nan)

    return stitched.astype(tiles.dtype if np.issubdtype(tiles.dtype, np.floating) else np.float64)


def sample_local_training_tiles(
    inputs: np.ndarray,
    targets: np.ndarray,
    split: str,
    tile_size: int = 128,
    num_tiles: int = 32,
    extreme_threshold_mm: float = 20.0,
    extreme_oversample_weight: float = 5.0,
    min_valid_fraction: float = 0.70,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Sample STRATA local spatial training tiles with optional convective extreme oversampling.

    Protocol rule (Issue #4 Section 4):
    Extreme oversampling (``extreme_oversample_weight != 1.0``) is strictly forbidden outside
    ``split == 'train'``. Validation, calibration, and test splits must preserve natural frequency.
    """
    if split != "train" and abs(extreme_oversample_weight - 1.0) > 1e-9:
        raise ProtocolViolationError(
            f"Extreme tile oversampling is strictly restricted to split='train', got split={split!r}"
        )
    if extreme_oversample_weight < 1.0:
        raise ValueError("extreme_oversample_weight must be >= 1.0")

    x_arr = np.asarray(inputs)
    y_arr = np.asarray(targets, dtype=np.float64)
    if x_arr.ndim != 4 or y_arr.ndim != 4:
        raise ValueError("inputs [N, C, H, W] and targets [N, L, H, W] must be 4D arrays")
    if x_arr.shape[0] != y_arr.shape[0] or x_arr.shape[-2:] != y_arr.shape[-2:]:
        raise ValueError("inputs and targets batch/spatial dimensions must match")

    n_cases, _, height, width = x_arr.shape
    if tile_size > height or tile_size > width:
        raise ValueError(f"tile_size ({tile_size}) exceeds spatial grid ({height}, {width})")

    rng = np.random.default_rng(seed)
    stride = max(1, tile_size // 4)
    y_candidates = compute_tile_starts(height, tile_size, overlap=max(0.0, 1.0 - stride / tile_size))
    x_candidates = compute_tile_starts(width, tile_size, overlap=max(0.0, 1.0 - stride / tile_size))

    catalog: list[tuple[int, int, int]] = []
    weights: list[float] = []
    for case_idx in range(n_cases):
        for y0 in y_candidates:
            for x0 in x_candidates:
                patch_y = y_arr[case_idx, :, y0 : y0 + tile_size, x0 : x0 + tile_size]
                valid = np.isfinite(patch_y)
                if float(np.mean(valid)) < min_valid_fraction:
                    continue
                # Use 95th percentile / max finite rain in tile to identify localized convective cores
                peak_mm = float(np.nanmax(patch_y)) if np.any(valid) else 0.0
                is_extreme = peak_mm >= extreme_threshold_mm
                w = extreme_oversample_weight if is_extreme else 1.0
                catalog.append((case_idx, y0, x0))
                weights.append(w)

    if not catalog:
        raise ValueError("No candidate tiles satisfied min_valid_fraction")

    probs = np.asarray(weights, dtype=np.float64)
    probs /= np.sum(probs)
    chosen = rng.choice(len(catalog), size=num_tiles, replace=True, p=probs)

    sampled_x = []
    sampled_y = []
    sampled_coords = []
    for idx in chosen:
        c_idx, y0, x0 = catalog[int(idx)]
        sampled_x.append(x_arr[c_idx, :, y0 : y0 + tile_size, x0 : x0 + tile_size])
        sampled_y.append(y_arr[c_idx, :, y0 : y0 + tile_size, x0 : x0 + tile_size])
        sampled_coords.append((c_idx, y0, x0))

    return {
        "inputs": np.stack(sampled_x, axis=0),
        "targets": np.stack(sampled_y, axis=0),
        "coords": np.asarray(sampled_coords, dtype=np.int32),
        "sampling_probabilities": probs[chosen],
    }
