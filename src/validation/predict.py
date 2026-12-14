"""Predicted shadows on the validation grid, from the pipeline's own cast_tree_shadows."""
from __future__ import annotations

import math

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import rasterize
from shapely.geometry import box

from src.config import MAX_SHADOW_FACTOR, OUTPUT_DIR
from src.shadow.casting import cast_tree_shadows, vectorize_shadows
from src.validation.grid import Scene, tile_bounds

# Each method's own height estimate, as opposed to height_m, which holds the registry height
# wherever a crown was matched to a registry tree.
OWN_HEIGHT = {"terrain": "ndom_height_m"}
VARIANTS = ("as_shipped", "method_only")


def load_crowns(scene: Scene, model: str, variant: str = "as_shipped") -> gpd.GeoDataFrame:
    """All crowns of one method with the heights of one variant; `tile` is the owning tile."""
    seg_dir = segment_dir(scene, model)
    parts = []
    for i, t in enumerate(scene.tiles):
        p = seg_dir / f"{scene.area}_tile_{t['ix']}_{t['iy']}_{model}_trees.fgb"
        if not p.exists():
            raise FileNotFoundError(f"{p} missing - run: python pipeline.py segment --vegetation-model "
                                    f"{model} --area {scene.area} --tile-size {scene.tile_size}")
        g = gpd.read_file(p)
        if len(g):
            parts.append(g.assign(tile=i))
    crowns = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=parts[0].crs)
    if variant == "method_only":
        crowns["height_m"] = crowns[OWN_HEIGHT.get(model, "allometric_height_m")]
        crowns["crown_radius_m"] = np.sqrt(crowns["crown_area_m2"] / math.pi)
    crowns["uid"] = np.arange(1, len(crowns) + 1)
    return crowns


def segment_dir(scene: Scene, model: str):
    size = f"{scene.tile_size}m"
    return OUTPUT_DIR / "segments" / (f"{size}_terrain" if model == "terrain" else size)


def load_segmentation(scene: Scene, model: str) -> list[np.ndarray]:
    d = segment_dir(scene, model)
    return [np.load(d / f"{scene.area}_tile_{t['ix']}_{t['iy']}_{model}_seg.npy") for t in scene.tiles]


def pipeline_shadow(scene: Scene, model: str, crowns: gpd.GeoDataFrame, segs: list, when,
                    buildings_block: bool = True, polygons: list | None = None) -> np.ndarray:
    """Exactly what `pipeline.py shadow` casts, tile by tile, resampled to the grid.

    Like cmd_shadow: image models use the tile's own crowns, terrain also borrows
    neighbouring crowns that overhang the tile. Pass a list as `polygons` to also collect the
    shadow polygons the shadow step would write for each tile.
    """
    out = np.zeros(scene.shape, bool)
    for i, (t, seg) in enumerate(zip(scene.tiles, segs)):
        c = crowns[crowns.intersects(box(*tile_bounds(t)))] if model == "terrain" else crowns[crowns.tile == i]
        if len(c) == 0:
            continue                # cast_tree_shadows would fall back to re-deriving crowns
        if not buildings_block:
            seg = np.where(seg == 3, 0, seg)
        mask = cast_tree_shadows(seg, t, when, tree_gdf=c.assign(tree_id=c.uid))
        if polygons is not None:
            polygons.append(vectorize_shadows(mask, t, when, model))
        out |= np.nan_to_num(scene.put(mask, t)) >= 0.5
    return out


def burn(scene: Scene, crowns: gpd.GeoDataFrame, values) -> np.ndarray:
    """Rasterise one value per crown (largest wins where crowns overlap)."""
    order = np.argsort(np.asarray(values))
    v = np.asarray(values, float)[order]
    return rasterize(zip(crowns.geometry.iloc[order], v), scene.shape, transform=scene.transform,
                     fill=0, dtype=np.float32)


def shadow_length(height_m, crown_radius_m, elevation_deg: float, cap: bool = True) -> np.ndarray:
    """Shadow length as computed inside cast_tree_shadows."""
    L = np.asarray(height_m, float) / math.tan(math.radians(elevation_deg))
    return np.minimum(L, MAX_SHADOW_FACTOR * np.asarray(crown_radius_m, float)) if cap else L
