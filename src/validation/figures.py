"""Figures for the shadow validation."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from src.config import AREAS
from src.shadow.viz import draw_shadow_render, shadow_time_label

HIT, MISSED, FALSE = (0.10, 0.45, 0.85), (0.95, 0.60, 0.05), (0.80, 0.15, 0.50)


def agreement_rgb(out: dict, model: str, variant: str) -> np.ndarray:
    """Greyed photo with hit / missed / false shadow pixels on the evaluated ground."""
    sc, dom, obs, pred = out["scene"], out["domain"], out["observed"], out["masks"][(model, variant)]
    grey = np.nan_to_num(sc.rgb).mean(axis=-1, keepdims=True) / 255
    img = np.repeat(0.35 + 0.65 * grey, 3, axis=2)
    for mask, colour in ((obs & pred, HIT), (obs & ~pred, MISSED), (~obs & pred, FALSE)):
        img[dom & mask] = 0.25 * img[dom & mask] + 0.75 * np.array(colour)
    return img


def draw_panels(axes, out: dict, model: str, variant: str, window=None) -> None:
    """Pipeline input | pipeline output | validation overlay, on three axes.

    The output panel is the picture `pipeline.py render` draws, with shadows cast for the
    moment the photo was taken. window = (west, east, south, north) in EPSG:25832 zooms in.
    """
    sc, layer = out["scene"], out["layers"][(model, variant)]
    photo = np.nan_to_num(sc.rgb) / 255
    west, north = sc.transform * (0, 0)
    east, south = sc.transform * (sc.shape[1], sc.shape[0])
    extent = [west, east, south, north]

    axes[0].imshow(photo, extent=extent)
    axes[0].set_title("Input: orthophoto", fontsize=13)
    draw_shadow_render(axes[1], photo, extent, layer["trees"], out["buildings"], layer["shadows"], model)
    axes[1].set_title(f"Pipeline output: segmentation + shadows [{model}]\n"
                      f"{shadow_time_label(layer['shadows'], AREAS[sc.area])}", fontsize=13)
    axes[2].imshow(agreement_rgb(out, model, variant), extent=extent, interpolation="nearest")
    axes[2].set_title("Validation overlay (scored ground only)", fontsize=13)
    axes[2].legend(handles=[Patch(color=HIT, label="hit"), Patch(color=MISSED, label="missed (in photo only)"),
                            Patch(color=FALSE, label="false (predicted only)")],
                   loc="lower right", framealpha=0.85)
    for ax in axes:
        ax.set_xlim((window or extent)[:2])
        ax.set_ylim((window or extent)[2:])
        ax.ticklabel_format(useOffset=False, style="plain")
        ax.set_xlabel("Easting (m, EPSG:25832)")
        ax.tick_params(labelleft=ax is axes[0])
    axes[0].set_ylabel("Northing (m, EPSG:25832)")


def agreement_map(out: dict, model: str, variant: str, path) -> None:
    """Save the three-panel validation figure for one method and variant."""
    s = out["scores"].set_index(["method", "variant"]).loc[(model, variant)]
    r = out["results"]
    fig, axes = plt.subplots(1, 3, figsize=(33, 13), layout="constrained")
    draw_panels(axes, out, model, variant)
    fig.suptitle(f"{model}, {variant.replace('_', ' ')}   |   {r['area']} @ {r['tile_size']}m tiles   |   "
                 f"IoU {s.iou:.2f}   precision {s.precision:.2f}   recall {s.recall:.2f}", fontsize=17)
    fig.savefig(path, dpi=150)
    plt.close(fig)
