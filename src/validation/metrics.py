"""Scores, error breakdown and per-tree shadow lengths."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from src.config import VALIDATION_TOLERANCE_M
from src.validation.grid import Scene, ray_cast


def _tile_counts(scene, mask):
    return np.bincount(scene.tile_id[mask], minlength=len(scene.tiles)).astype(float)


def _rates(tp, fp, fn):
    with np.errstate(invalid="ignore", divide="ignore"):
        p, r = tp / (tp + fp), tp / (tp + fn)
        return {"iou": tp / (tp + fp + fn), "precision": p, "recall": r, "f1": 2 * tp / (2 * tp + fp + fn)}


def counts(scene: Scene, obs, pred, domain) -> np.ndarray:
    """(3, n_tiles) array of TP, FP, FN pixel counts."""
    return np.stack([_tile_counts(scene, domain & a) for a in (obs & pred, ~obs & pred, obs & ~pred)])


def boot_index(n_tiles: int, n_boot: int = 2000, seed: int = 42) -> np.ndarray:
    """Shared tile resamples, so differences between methods are paired."""
    return np.random.default_rng(seed).integers(0, n_tiles, (n_boot, n_tiles))


def summarise(c: np.ndarray, boot: np.ndarray) -> dict:
    out = {k: float(v) for k, v in _rates(*c.sum(axis=1)).items()}
    b = _rates(*c[:, boot].sum(axis=2))
    out["iou_low"], out["iou_high"] = (float(x) for x in np.nanpercentile(b["iou"], [2.5, 97.5]))
    return out


def iou_difference(c_a, c_b, boot) -> dict:
    """IoU(a) - IoU(b) with a paired tile-bootstrap 95% interval."""
    d = _rates(*c_a[:, boot].sum(axis=2))["iou"] - _rates(*c_b[:, boot].sum(axis=2))["iou"]
    lo, hi = np.nanpercentile(d, [2.5, 97.5])
    return {"diff": float(_rates(*c_a.sum(axis=1))["iou"] - _rates(*c_b.sum(axis=1))["iou"]),
            "low": float(lo), "high": float(hi)}


def tolerant(scene: Scene, obs, pred, domain, tol_m: float = VALIDATION_TOLERANCE_M) -> dict:
    """Precision / recall where a pixel counts as right if the other mask is within tol_m."""
    it = max(1, round(tol_m / scene.res))
    disk = np.hypot(*np.mgrid[-it:it + 1, -it:it + 1]) <= it
    grow = lambda m: ndi.binary_dilation(m, disk)
    p = (pred & domain & grow(obs)).sum() / max((pred & domain).sum(), 1)
    r = (obs & domain & grow(pred)).sum() / max((obs & domain).sum(), 1)
    return {"precision_tol": float(p), "recall_tol": float(r), "f1_tol": float(2 * p * r / max(p + r, 1e-9))}


def breakdown(error_px: np.ndarray, causes: list[tuple[str, np.ndarray]], other: str) -> dict:
    """Share of error pixels per cause; each pixel goes to the FIRST cause that explains it."""
    left, total, out = error_px.copy(), max(int(error_px.sum()), 1), {}
    for name, mask in causes:
        hit = left & mask
        out[name] = float(hit.sum() / total)
        left &= ~hit
    out[other] = float(left.sum() / total)
    return out


def isolated_tree_lengths(scene: Scene, crowns, obs, pred, certain, azimuth: float, elevation: float,
                          max_reach_m: float = 45.0) -> pd.DataFrame:
    """Shadow tip distance, observed and predicted, for trees whose shadow stands alone.

    Distances run from the crown's highest nDOM cell (in its core) away from the sun. A tree qualifies if its
    shadow path crosses only open, confidently classified ground that nothing else shades.
    observed_height_m = tip distance x tan(elevation) is a photo-only height estimate.
    """
    from rasterio.features import geometry_mask
    from rasterio.windows import Window, transform as win_transform

    res, tan = scene.res, math.tan(math.radians(elevation))
    a = math.radians((azimuth + 180) % 360)
    ux, uy = math.sin(a), -math.cos(a)
    H, W = scene.shape
    obstacles = np.where(scene.tree | scene.structure, scene.ndom, 0)
    half = int(max_reach_m / res) + 5
    inv = ~scene.transform
    rows = []
    for c in crowns.itertuples():
        col, row = (int(v) for v in inv * (c.geometry.centroid.x, c.geometry.centroid.y))
        if not (half <= row < H - half and half <= col < W - half):
            continue
        win = (slice(row - half, row + half + 1), slice(col - half, col + half + 1))
        tr = win_transform(Window(col - half, row - half, 2 * half + 1, 2 * half + 1), scene.transform)
        own = geometry_mask([c.geometry.buffer(1.0)], (2 * half + 1,) * 2, tr, invert=True)
        z = np.where(own, scene.ndom[win], 0)
        if z.max() < 3:
            continue
        r0, c0 = np.unravel_index(int(np.argmax(ndi.uniform_filter(z, 3))), z.shape)
        dist = np.arange(0, max_reach_m - 15, res / 2)
        rr, cc = np.round(r0 + dist / res * uy).astype(int), np.round(c0 + dist / res * ux).astype(int)
        ok = (rr >= 0) & (rr < z.shape[0]) & (cc >= 0) & (cc < z.shape[1])
        rr, cc, dist = rr[ok], cc[ok], dist[ok]
        edge = np.where(own[rr, cc])[0]
        if len(edge) == 0 or edge[-1] + 5 >= len(dist):
            continue
        beyond = slice(edge[-1] + 1, None)

        def tip(mask):
            """Distance to the end of the shadow that starts at the crown, tolerating 1 m gaps."""
            lit = ~mask[win][rr, cc][beyond]
            gap = max(1, round(1.0 / (res / 2)))
            run = np.convolve(lit, np.ones(gap), "valid") >= gap
            return float(dist[beyond][np.argmax(run)]) if run.any() and not run[0] else np.nan

        t_obs, t_pred = tip(obs), tip(pred)
        if not np.isfinite(t_obs):
            continue
        # Open, certain, otherwise unshaded ground up to 3 m past the longer of the two tips.
        stop = np.searchsorted(dist, np.nanmax([t_obs, t_pred, z.max() / tan]) + 3)
        if stop >= len(dist):
            continue
        path = (rr[edge[-1] + 1:stop], cc[edge[-1] + 1:stop])
        if (~scene.ground[win][path]).mean() > 0.02 or (~certain[win][path]).mean() > 0.15:
            continue
        others = ray_cast(np.where(own, 0, obstacles[win]), azimuth, elevation, res)
        if others[path].mean() > 0.02:
            continue
        rows.append({"uid": c.uid, "height_source": c.height_source, "pipeline_height_m": c.height_m,
                     "registry_height_m": c.registry_height_m, "ndom_top_m": float(z.max()),
                     "observed_tip_m": t_obs, "predicted_tip_m": t_pred,
                     "observed_height_m": t_obs * tan})
    return pd.DataFrame(rows)
