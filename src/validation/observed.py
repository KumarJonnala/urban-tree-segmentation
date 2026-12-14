"""Shadow actually visible in the orthophoto, and the hand-labelled check of that mask."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu

from src.config import SHADOW_BLUE_WEIGHT, SHADOW_UNCERTAIN_BAND, TERRAIN_NDVI_MIN
from src.validation.grid import Scene


def darkness(scene: Scene) -> np.ndarray:
    """Negative log brightness. NaN outside the photo."""
    return -np.log(scene.rgb.mean(axis=-1) + 1.0)


def shadow_score(scene: Scene, blue_weight: float = SHADOW_BLUE_WEIGHT) -> np.ndarray:
    """Per-pixel shadow evidence on open ground; 0 is the shadow / sun threshold.

    Darkness plus a blue-ratio cue (shade is lit by blue skylight, dark asphalt is not),
    standardised and thresholded separately for vegetated and bare ground, because sunlit
    grass can be as dark as shaded paving. Predictions are never consulted.
    """
    d = darkness(scene)
    blue = np.log((scene.rgb[..., 2] + 1) / (scene.rgb[..., 0] + 1))
    out = np.full(scene.shape, np.nan, np.float32)
    veg = scene.ndvi > TERRAIN_NDVI_MIN
    for surface in (veg, ~veg):
        m = scene.ground & surface & np.isfinite(d)
        if m.sum() < 100:
            continue
        z = lambda a: (a - np.median(a[m])) / (np.subtract(*np.percentile(a[m], [84, 16])) / 2)
        s = z(d) + blue_weight * z(blue)
        s = ndi.uniform_filter(np.where(np.isfinite(s), s, 0), 3)     # suppress single-pixel texture
        out[m] = s[m] - threshold_otsu(s[m])
    return out


def observed_shadow(score: np.ndarray, offset: float = 0.0, band: float = SHADOW_UNCERTAIN_BAND):
    """(shadow, certain) masks from the score. Pixels within `band` of the threshold are uncertain."""
    s = np.nan_to_num(score, nan=-99) - offset
    return s > 0, np.isfinite(score) & (np.abs(s) >= band)
