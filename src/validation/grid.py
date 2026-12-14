"""Common raster grid for shadow validation: photo, heights, surface masks, ray casting."""
from __future__ import annotations

import math
from dataclasses import dataclass

import geopandas as gpd
import numpy as np
import rasterio
from PIL import Image
from pyproj import Transformer
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject
from scipy import ndimage as ndi

from src.config import (
    AREAS, OUTPUT_DIR, TERRAIN_DIR, TERRAIN_NDVI_MIN, VALIDATION_GROUND_MAX_M, VALIDATION_RES_M,
)
from src.data_preprocessing.tiling import tiles_for_area

UTM = "EPSG:25832"
_to_utm = Transformer.from_crs("EPSG:4326", UTM, always_xy=True)


def tile_bounds(t: dict) -> tuple[float, float, float, float]:
    """(west, south, east, north) of a tile in metres, matching casting._bbox_to_transform."""
    return (*_to_utm.transform(t["west"], t["south"]), *_to_utm.transform(t["east"], t["north"]))


@dataclass
class Scene:
    """Everything known about one area on the common grid. Arrays share shape (H, W)."""
    area: str
    tile_size: int
    tiles: list
    transform: object
    res: float
    lat: float
    lon: float
    rgb: np.ndarray          # (H, W, 3) float32, NaN outside the saved tiles
    ndom: np.ndarray         # height above ground, m
    ndvi: np.ndarray
    tile_id: np.ndarray      # index into tiles, -1 outside
    structure: np.ndarray    # buildings and other tall non-vegetation
    tree: np.ndarray         # tall vegetation

    @property
    def shape(self):
        return self.ndom.shape

    @property
    def ground(self) -> np.ndarray:
        """Open ground covered by the photo: not tall, not a mapped building."""
        return (self.ndom < VALIDATION_GROUND_MAX_M) & ~self.structure & (self.tile_id >= 0)

    def put(self, arr: np.ndarray, t: dict, resampling=Resampling.average) -> np.ndarray:
        """Resample one tile-sized array onto the grid (NaN where the tile has no data)."""
        out = np.full(self.shape, np.nan, np.float32)
        reproject(arr.astype(np.float32), out,
                  src_transform=from_bounds(*tile_bounds(t), arr.shape[1], arr.shape[0]), src_crs=UTM,
                  dst_transform=self.transform, dst_crs=UTM, resampling=resampling, dst_nodata=np.nan)
        return out


def load_scene(area: str, tile_size: int) -> Scene:
    ndom_path = TERRAIN_DIR / f"{area}_ndom20.tif"
    if not ndom_path.exists():
        raise FileNotFoundError(f"{ndom_path} missing - run: python pipeline.py segment "
                                f"--vegetation-model terrain --area {area} --tile-size {tile_size}")
    res = VALIDATION_RES_M
    with rasterio.open(ndom_path) as ds:
        b = ds.bounds
        H, W = int((b.top - b.bottom) / res), int((b.right - b.left) / res)
        transform = rasterio.transform.from_origin(b.left, b.top, res, res)

        def regrid(src):
            out = np.zeros((H, W), np.float32)
            reproject(np.nan_to_num(src.read(1)), out, src_transform=src.transform, src_crs=UTM,
                      dst_transform=transform, dst_crs=UTM, resampling=Resampling.average)
            return out
        ndom = regrid(ds)
    with rasterio.open(TERRAIN_DIR / f"{area}_ndvi20.tif") as ds:
        ndvi = regrid(ds)

    bld = gpd.read_file(OUTPUT_DIR / f"buildings_{area}.fgb").to_crs(UTM)
    shapes = [(g, 1) for g in bld.geometry if g is not None and g.geom_type.endswith("Polygon")]
    osm = rasterize(shapes, (H, W), transform=transform).astype(bool) if shapes else np.zeros((H, W), bool)
    tall = ndom >= 2.0
    # Sheds, walls and new buildings absent from OSM also cast shadows that are not tree shadows.
    other = ndi.binary_opening(tall & ~osm & (ndvi < TERRAIN_NDVI_MIN), np.ones((3, 3)), iterations=2)
    structure = osm | other

    a = AREAS[area]
    tiles = tiles_for_area(a, tile_size)
    scene = Scene(area, tile_size, tiles, transform, res, (a["south"] + a["north"]) / 2,
                  (a["west"] + a["east"]) / 2, np.full((H, W, 3), np.nan, np.float32), ndom, ndvi,
                  np.full((H, W), -1, np.int16), structure, tall & ~structure)
    for i, t in enumerate(tiles):
        p = OUTPUT_DIR / area / f"{tile_size}m" / f"{area}_tile_{t['ix']}_{t['iy']}.png"
        if not p.exists():
            print(f"  [skip] {p.name} not found")
            continue
        img = np.array(Image.open(p).convert("RGB"))
        bands = np.stack([scene.put(img[..., c], t) for c in range(3)], axis=-1)
        ok = np.isfinite(bands).all(axis=-1)
        scene.rgb[ok], scene.tile_id[ok] = bands[ok], i
    return scene


def shift(a: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """Translate an array by whole pixels, filling with zero."""
    H, W = a.shape
    out = np.zeros_like(a)
    if abs(dr) < H and abs(dc) < W:
        out[max(0, dr):H + min(0, dr), max(0, dc):W + min(0, dc)] = \
            a[max(0, -dr):H - max(0, dr), max(0, -dc):W - max(0, dc)]
    return out


def _steps(azimuth_deg: float, max_len_m: float, res: float):
    """Yield (distance_m, drow, dcol) away from the sun, one pixel at a time."""
    a = math.radians((azimuth_deg + 180.0) % 360.0)
    ux, uy = math.sin(a), -math.cos(a)                 # column / row direction of the shadow
    k_per_px = 1.0 / max(abs(ux), abs(uy))             # Chebyshev stepping leaves no gaps
    for k in range(1, int(max_len_m / (res * k_per_px)) + 2):
        d = k * k_per_px
        yield d * res, int(round(d * uy)), int(round(d * ux))


def ray_cast(height: np.ndarray, azimuth_deg: float, elevation_deg: float, res: float) -> np.ndarray:
    """Ground shadow of a height raster: true where the ray to the sun hits something."""
    tan = math.tan(math.radians(elevation_deg))
    out = np.zeros(height.shape, bool)
    for dist, dr, dc in _steps(azimuth_deg, float(height.max()) / tan, res):
        out |= shift(height, dr, dc) > dist * tan
    return out


def shadeable_from_outside(inside: np.ndarray, azimuth_deg: float, elevation_deg: float, res: float,
                           max_height_m: float) -> np.ndarray:
    """Pixels whose ray to the sun leaves the mapped area below max_height_m."""
    out = ~inside
    for _, dr, dc in _steps(azimuth_deg, max_height_m / math.tan(math.radians(elevation_deg)), res):
        out |= ~shift(inside, dr, dc)
    return out


def sweep(length_m: np.ndarray, azimuth_deg: float, res: float) -> np.ndarray:
    """Sweep crown footprints by their own shadow length, as cast_tree_shadows does, but for
    the whole area at once: no tile edges and no building cut-off."""
    out = length_m > 0
    for dist, dr, dc in _steps(azimuth_deg, float(length_m.max()), res):
        out |= shift(length_m, dr, dc) >= dist
    return out
