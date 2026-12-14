from __future__ import annotations
"""Shadow overlay visualisation."""

from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from src.segmentation.overlay import CLASS_COLORS, CLASS_LABELS, _OVERLAY_ALPHA

SHADOW_COLOR = [0.10, 0.10, 0.30]
SHADOW_ALPHA = 0.55


def save_shadow_overlay(
    img: np.ndarray,
    seg_map: np.ndarray,
    shadow_mask: np.ndarray,
    out_path: Path,
    title: str | None = None,
) -> Path:
    """Save orthophoto with segmentation + shadow overlay as a PNG.

    Rendering order: class colours first (trees green, roads grey, buildings red),
    then shadow layer on top (dark navy). Tree pixels are excluded from the shadow
    mask by the caller, so there is no colour conflict.

    Parameters
    ----------
    img : np.ndarray
        uint8 (H, W, 3) RGB orthophoto.
    seg_map : np.ndarray
        uint8 (H, W) segmentation map (same class encoding as overlay.py).
    shadow_mask : np.ndarray
        bool (H, W) — True where shadow falls.
    out_path : Path
        Full output path including filename (e.g. .../shadows/tile_0_0_shadow.png).
    title : str, optional
        Figure title.

    Returns
    -------
    Path
        Resolved out_path.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    H, W = seg_map.shape
    n_classes = max(CLASS_COLORS) + 1
    rgb_lut = np.array([CLASS_COLORS[k] for k in range(n_classes)], dtype=float)
    alpha_lut = np.array([_OVERLAY_ALPHA[k] for k in range(n_classes)], dtype=float)

    overlay_rgb = rgb_lut[seg_map]
    overlay_alpha = alpha_lut[seg_map, np.newaxis]
    overlay_rgba = np.concatenate([overlay_rgb, overlay_alpha], axis=-1)

    # Apply shadow layer on top
    overlay_rgba[shadow_mask] = [*SHADOW_COLOR, SHADOW_ALPHA]

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(img)
    ax.imshow(overlay_rgba)
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=10)

    legend_patches = [
        mpatches.Patch(color=CLASS_COLORS[k], label=CLASS_LABELS[k])
        for k in sorted(CLASS_LABELS)
    ]
    legend_patches.append(mpatches.Patch(color=SHADOW_COLOR, label="Shadow"))
    ax.legend(handles=legend_patches, loc="lower right", fontsize=8,
              framealpha=0.8, ncol=2)

    fig.tight_layout(pad=0)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return out_path


def dissolve_for_render(gdf: "gpd.GeoDataFrame", snap_m: float = 0.3) -> "gpd.GeoDataFrame":
    """Merge touching polygons to remove watershed ridge and tile-boundary seams for rendering.

    buffer(+snap) closes 1-pixel gaps → unary_union merges touching polygons →
    buffer(-snap) restores the original boundary extent.
    Returns a geometry-only GeoDataFrame; attributes are not preserved.
    snap_m=0.3 is just above the 0.2 m/pixel DOP20 resolution.
    """
    import geopandas as gpd
    from shapely.ops import unary_union
    union = unary_union(gdf.geometry.buffer(snap_m))
    dissolved = gpd.GeoDataFrame(
        geometry=gpd.GeoSeries([union], crs=gdf.crs).explode(index_parts=False),
        crs=gdf.crs,
    ).reset_index(drop=True)
    dissolved["geometry"] = dissolved.geometry.buffer(-snap_m)
    return dissolved


def shadow_time_label(shadow_gdf, area: dict) -> str:
    """'2026-06-21 12:00 UTC (14:00 CEST) — sun 60.1° high, azimuth 206°' from a shadow layer.

    Reads the datetime_utc the shadow step stored on every polygon, so the label always
    matches the shadows drawn rather than whatever time the render happens to run.
    """
    import datetime as dt
    from zoneinfo import ZoneInfo
    from src.shadow.solar import sun_position

    if shadow_gdf is None or "datetime_utc" not in shadow_gdf.columns or len(shadow_gdf) == 0:
        return "shadow time unknown"
    stamps = sorted(set(shadow_gdf["datetime_utc"].dropna().astype(str)))
    if len(stamps) != 1:
        return f"shadow times: {', '.join(stamps)}"
    when = dt.datetime.fromisoformat(stamps[0].replace("Z", "+00:00"))
    local = when.astimezone(ZoneInfo("Europe/Berlin"))
    lat = (area["north"] + area["south"]) / 2
    lon = (area["east"] + area["west"]) / 2
    az, el = sun_position(lat, lon, when)
    return (f"shadows for {when:%Y-%m-%d %H:%M} UTC ({local:%H:%M %Z}) — "
            f"sun {el:.1f}° high, azimuth {az:.0f}°")


def draw_shadow_render(ax, img, extent, trees_gdf, buildings_gdf, shadow_gdf, vegetation_model: str) -> None:
    """Draw trees, buildings and cast shadows over the orthophoto.

    Shared by `pipeline.py render` and the shadow validation, so both show the same picture.
    extent is [west, east, south, north] in EPSG:25832. Polygons are dissolved for display only.
    """
    import matplotlib.patches as mpatches

    terrain = vegetation_model == "terrain"
    # Terrain crowns are drawn as delineated: dissolving would fuse a park into one shape.
    trees = trees_gdf if terrain or len(trees_gdf) == 0 else dissolve_for_render(trees_gdf)
    ax.imshow(img, extent=extent, origin="upper", aspect="equal")
    if buildings_gdf is not None and len(buildings_gdf) > 0:
        buildings_gdf.plot(ax=ax, facecolor="#d94747", edgecolor="none", alpha=0.55, zorder=2)
    if len(shadow_gdf) > 0:
        dissolve_for_render(shadow_gdf).plot(ax=ax, facecolor="#1a1a4d", edgecolor="none", alpha=0.50, zorder=3)
    if len(trees) > 0:
        trees.plot(ax=ax, facecolor="#267326", edgecolor="#c5f5c5" if terrain else "#90ee90",
                   linewidth=0.3 if terrain else 0.4, alpha=0.65, zorder=4)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.legend(handles=[
        mpatches.Patch(color="#267326", label=f"Trees ({len(trees_gdf)})"),
        mpatches.Patch(color="#d94747", label=f"Buildings ({len(buildings_gdf) if buildings_gdf is not None else 0})"),
        mpatches.Patch(color="#1a1a4d", label=f"Shadows ({len(shadow_gdf)})"),
    ], loc="lower right", fontsize=9, framealpha=0.85)
