"""Time-aware Hampel outlier rejection and log-space split-window zero-phase smoothing."""

from __future__ import annotations

import numpy as np


def _clamp_box(box: list[float], width: int, height: int) -> list[float]:
    x1 = float(np.clip(box[0], 0.0, width - 1))
    y1 = float(np.clip(box[1], 0.0, height - 1))
    x2 = float(np.clip(box[2], x1 + 1.0, width))
    y2 = float(np.clip(box[3], y1 + 1.0, height))
    return [x1, y1, x2, y2]


def hampel_outlier_mask(
    values: np.ndarray,
    frame_indices: np.ndarray | None = None,
    window: int = 7,
    max_dt: int = 6,
    min_neighbors: int = 4,
    n_sigma: float = 3.5,
    min_mad: float = 0.015,
) -> np.ndarray:
    """Return boolean mask of Hampel outliers using true frame-time neighborhoods."""
    n = len(values)
    mask = np.zeros(n, dtype=bool)
    if n < min_neighbors:
        return mask

    r = window // 2
    for i in range(n):
        if frame_indices is not None:
            fi = int(frame_indices[i])
            seg = values[np.abs(frame_indices - fi) <= max_dt]
            if len(seg) < min_neighbors:
                continue
        else:
            lo, hi = max(0, i - r), min(n, i + r + 1)
            seg = values[lo:hi]

        med = float(np.median(seg))
        mad = float(np.median(np.abs(seg - med)))
        sigma = 1.4826 * max(mad, min_mad)
        if abs(float(values[i]) - med) > n_sigma * sigma:
            mask[i] = True
    return mask


def reject_relative_outliers(
    rel_obs: dict[int, list[float]],
    window: int = 7,
    max_dt: int = 6,
    n_sigma: float = 3.5,
) -> dict[int, list[float]]:
    """Reject sudden glitch frames in vehicle-relative (rcx, rcy, log rw, log rh) space.

    Operating in vehicle-relative space with time-bounded neighborhoods prevents both
    camera-shake false rejections and cross-gap median contamination.
    """
    frames = sorted(rel_obs)
    if len(frames) < 5:
        return dict(rel_obs)

    f_arr = np.array(frames, dtype=np.int64)
    arr = np.array([rel_obs[f] for f in frames], dtype=np.float64)
    rcx = (arr[:, 0] + arr[:, 2]) * 0.5
    rcy = (arr[:, 1] + arr[:, 3]) * 0.5
    log_rw = np.log(np.maximum(1e-4, arr[:, 2] - arr[:, 0]))
    log_rh = np.log(np.maximum(1e-4, arr[:, 3] - arr[:, 1]))

    bad = (
        hampel_outlier_mask(
            rcx, f_arr, window=window, max_dt=max_dt, n_sigma=n_sigma, min_mad=0.025
        )
        | hampel_outlier_mask(
            rcy, f_arr, window=window, max_dt=max_dt, n_sigma=n_sigma, min_mad=0.025
        )
        | hampel_outlier_mask(
            log_rw, f_arr, window=window, max_dt=max_dt, n_sigma=n_sigma, min_mad=0.06
        )
        | hampel_outlier_mask(
            log_rh, f_arr, window=window, max_dt=max_dt, n_sigma=n_sigma, min_mad=0.06
        )
    )
    cleaned = {f: rel_obs[f] for i, f in enumerate(frames) if not bad[i]}
    return cleaned if len(cleaned) >= 2 else dict(rel_obs)


def smooth_dense_track(
    dense: dict[int, list[float]],
    width: int,
    height: int,
    center_win: int = 5,
    size_win: int = 15,
) -> dict[int, list[float]]:
    """Zero-phase smoothing: linear-space short window for center, log-space median+tri for size."""
    frames = sorted(dense)
    if len(frames) < 3:
        return dense

    segments: list[list[int]] = [[frames[0]]]
    for f in frames[1:]:
        if f == segments[-1][-1] + 1:
            segments[-1].append(f)
        else:
            segments.append([f])

    def _tri_smooth(x: np.ndarray, win: int) -> np.ndarray:
        r = win // 2
        w = np.concatenate([np.arange(1, r + 2), np.arange(r, 0, -1)]).astype(np.float32)
        out = np.empty_like(x)
        n = len(x)
        for i in range(n):
            lo, hi = max(0, i - r), min(n, i + r + 1)
            ws = w[r - (i - lo) : r + (hi - i)]
            out[i] = float(np.dot(x[lo:hi], ws) / np.sum(ws))
        return out

    def _med_smooth(x: np.ndarray, win: int) -> np.ndarray:
        r = win // 2
        out = np.empty_like(x)
        n = len(x)
        for i in range(n):
            lo, hi = max(0, i - r), min(n, i + r + 1)
            out[i] = float(np.median(x[lo:hi]))
        return out

    smoothed: dict[int, list[float]] = {}
    for seg in segments:
        if len(seg) < 3:
            for f in seg:
                smoothed[f] = list(dense[f])
            continue
        arr = np.array([dense[f] for f in seg], dtype=np.float32)
        cx = (arr[:, 0] + arr[:, 2]) * 0.5
        cy = (arr[:, 1] + arr[:, 3]) * 0.5
        log_bw = np.log(np.maximum(1.0, arr[:, 2] - arr[:, 0]))
        log_bh = np.log(np.maximum(1.0, arr[:, 3] - arr[:, 1]))

        scx = _tri_smooth(cx, center_win)
        scy = _tri_smooth(cy, center_win)
        eff_sz_win = min(size_win, len(seg) if len(seg) % 2 == 1 else len(seg) - 1)
        if eff_sz_win >= 5:
            sbw = np.exp(_tri_smooth(_med_smooth(log_bw, eff_sz_win), eff_sz_win))
            sbh = np.exp(_tri_smooth(_med_smooth(log_bh, eff_sz_win), eff_sz_win))
        else:
            sbw = np.exp(_tri_smooth(log_bw, center_win))
            sbh = np.exp(_tri_smooth(log_bh, center_win))

        for i, f in enumerate(seg):
            smoothed[f] = _clamp_box(
                [
                    float(scx[i] - sbw[i] * 0.5),
                    float(scy[i] - sbh[i] * 0.5),
                    float(scx[i] + sbw[i] * 0.5),
                    float(scy[i] + sbh[i] * 0.5),
                ],
                width,
                height,
            )
    return smoothed
