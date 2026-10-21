from __future__ import annotations
"""Tree crowns and heights from elevation data — the `terrain` vegetation model.

An alternative to the image models (TCD SegFormer and the rest), selected with
`--vegetation-model terrain`. Instead of classifying orthophoto pixels and inferring
height from crown area, it works from two LVermGeo elevation products:

  DGM1    bare-earth terrain, 1 m, via WCS
  DOM1    top surface, 1 m, via WCS (written out for reference; not used for crowns)
  bDOM20  image-matched top surface, 20 cm, LAZ point tiles with red/green/blue/NIR

  nDOM = bDOM20 − DGM1      height above ground (trees and roofs alike)
  NDVI = (NIR − red) / (NIR + red) from the same bDOM points, which separates canopy
         from roofs without an image model

Per tile:  vegetation = NDVI > TERRAIN_NDVI_MIN  and  nDOM > TERRAIN_MIN_HEIGHT_M
           treetops   = local maxima of the smoothed nDOM inside the vegetation
           crowns     = watershed on the inverted nDOM, seeded at the treetops
           height     = nDOM at the treetop  (measured — no allometric model)

Crowns are delineated on a window padded by TERRAIN_TILE_MARGIN_M and each is kept by
the one tile that contains its treetop, so a crown on a tile edge is neither cut in two
nor counted twice. The output GeoDataFrame has the same columns as vectorize_trees(),
plus ndom_height_m / ndom_p95_m / treetop_x / treetop_y, so the rest of the pipeline
(BK enrichment, merge, shadow, render) handles it like any other model.

Raw bDOM tiles (~260 MB each) are cached in TERRAIN_CACHE_DIR (gitignored); the per-area
rasters — DGM1, DOM1, bDOM20, NDVI20, nDOM1 and nDOM20 — are written to TERRAIN_DIR with the same names and window as
test_notebooks/terrain_models.ipynb, so the two share one cache.
"""

import email
import json
import math
import re
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import requests
from pyproj import Transformer
from rasterio.features import shapes as rio_shapes
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from scipy import ndimage as ndi
from shapely.geometry import shape as sg_shape
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

from src.config import (
    ALLOMETRIC_A, ALLOMETRIC_B, ALLOMETRIC_PROFILES, MIN_COMPONENT_PIXELS,
    TERRAIN_DIR, TERRAIN_CACHE_DIR, WCS_DGM1_URL, WCS_DOM1_URL, BDOM_PAGE_URL, BDOM_PREPARE_URL,
    TERRAIN_NDVI_MIN, TERRAIN_MIN_HEIGHT_M, TERRAIN_SMOOTH_SIGMA_M,
    TERRAIN_TREETOP_MIN_DIST_M, TERRAIN_TREETOP_MIN_HEIGHT_M, TERRAIN_TILE_MARGIN_M,
)

UTM = "EPSG:25832"
DGM_RES_M = 1.0
BDOM_RES_M = 0.2
# The LVermGeo services reject requests without a browser-like User-Agent (HTTP 403).
_HEADERS = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                          "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0 Safari/537.36"}
_to_utm = Transformer.from_crs("EPSG:4326", UTM, always_xy=True)


# --------------------------------------------------------------------------------------
# Area window and data access
# --------------------------------------------------------------------------------------

def area_window(area: dict) -> tuple[int, int, int, int]:
    """The area bbox in EPSG:25832, snapped outward to whole metres: (west, south, east, north).

    Both DGM1 and the bDOM sit on whole-metre-aligned grids, so a snapped window gives
    whole pixels and lets the 20 cm grid nest exactly inside the 1 m grid (5 x 5 cells).
    """
    w, s = _to_utm.transform(area["west"], area["south"])
    e, n = _to_utm.transform(area["east"], area["north"])
    return math.floor(w), math.floor(s), math.ceil(e), math.ceil(n)


def _matches(path: Path, west: int, north: int, width: int, height: int, res: float) -> bool:
    if not path.exists():
        return False
    with rasterio.open(path) as ds:
        t = ds.transform
        return (ds.width, ds.height) == (width, height) and (t.c, t.f, t.a) == (west, north, res)


def _wcs_tiff_bytes(resp: requests.Response) -> bytes:
    """The WCS answers multipart/related (GML + GeoTIFF); return the GeoTIFF part."""
    ct = resp.headers.get("content-type", "")
    if not ct.startswith("multipart"):
        return resp.content
    msg = email.message_from_bytes(b"Content-Type: " + ct.encode() + b"\r\n\r\n" + resp.content)
    for part in msg.walk():
        if part.get_content_type() == "image/tiff":
            return part.get_payload(decode=True)
    raise RuntimeError("WCS response has no image/tiff part")


def _fetch_wcs_1m(base_url: str, product: str, area_name: str, area: dict) -> Path:
    """A 1 m LVermGeo coverage for the area window as float32 GeoTIFF (cached if it matches)."""
    W, S, E, N = area_window(area)
    path = TERRAIN_DIR / f"{area_name}_{product.lower()}.tif"
    if _matches(path, W, N, E - W, N - S, DGM_RES_M):
        return path
    TERRAIN_DIR.mkdir(parents=True, exist_ok=True)
    url = (f"{base_url}?SERVICE=WCS&VERSION=2.0.1&REQUEST=GetCoverage&COVERAGEID=Coverage1"
           f"&FORMAT=image/tiff&SUBSET=x({W},{E})&SUBSET=y({S},{N})")
    r = requests.get(url, headers=_HEADERS, timeout=300)
    r.raise_for_status()
    if r.content[:5] == b"<?xml":
        raise RuntimeError(f"{product} WCS returned an exception:\n{r.text[:400]}")
    with MemoryFile(_wcs_tiff_bytes(r)) as mem, mem.open() as src:
        # The coverage TIFF carries no CRS tag; write EPSG:25832 explicitly.
        prof = src.profile | {"driver": "GTiff", "crs": UTM, "compress": "deflate", "predictor": 3}
        with rasterio.open(path, "w", **prof) as dst:
            dst.write(src.read())
    print(f"  {product}: fetched {path.name}")
    return path


def fetch_dgm1(area_name: str, area: dict) -> Path:
    """DGM1 (bare-earth terrain) for the area window."""
    return _fetch_wcs_1m(WCS_DGM1_URL, "DGM1", area_name, area)


def fetch_dom1(area_name: str, area: dict) -> Path:
    """DOM1 (top surface, 1 m — the bDOM aggregated to 1 m) for the area window."""
    return _fetch_wcs_1m(WCS_DOM1_URL, "DOM1", area_name, area)


def _write_float(path: Path, arr: np.ndarray, west: int, north: int, res: float) -> None:
    prof = dict(driver="GTiff", width=arr.shape[1], height=arr.shape[0], count=1, dtype="float32",
                crs=UTM, transform=from_origin(west, north, res, res), nodata=np.nan,
                compress="deflate", predictor=3, tiled=True)
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr.astype(np.float32), 1)


def _bdom_tile_labels(W: int, S: int, E: int, N: int) -> list[str]:
    """Labels of the 2 km bDOM tiles intersecting the window ("32" + easting km + northing km)."""
    xs = range(W // 2000 * 2, (E - 1) // 2000 * 2 + 1, 2)
    ys = range(S // 2000 * 2, (N - 1) // 2000 * 2 + 1, 2)
    return [f"32{x:03d}{y:04d}" for x in xs for y in ys]


def _cached_tiles(label: str) -> list[Path]:
    return sorted(TERRAIN_CACHE_DIR.glob(f"bdom20*_32_{label[2:5]}_{label[5:]}_*.laz"))


def ensure_bdom_tiles(W: int, S: int, E: int, N: int) -> list[Path]:
    """Return the bDOM LAZ tiles covering the window, downloading missing ones.

    The LVermGeo map downloader is a plain HTTP protocol: the product page embeds a
    GeoJSON of selectable tiles (label -> id), and a GET to the prepare URL with
    items=<ids>&format=zip returns a link to a ready-made zip of LAZ files.
    """
    labels = _bdom_tile_labels(W, S, E, N)
    missing = [l for l in labels if not _cached_tiles(l)]
    if missing:
        TERRAIN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        page = requests.get(BDOM_PAGE_URL, headers=_HEADERS, timeout=120).text
        m = re.search(r"MapDownloadSelector\(\s*'[^']*'\s*,\s*'(\{.*?\})'\s*,", page, re.S)
        if not m:
            raise RuntimeError("bDOM tile index not found on the downloader page")
        ids = {f["properties"]["label"]: f["properties"]["id"] for f in json.loads(m.group(1))["features"]}
        unknown = [l for l in missing if l not in ids]
        if unknown:
            raise RuntimeError(f"bDOM tiles not offered by the downloader: {unknown}")
        print(f"  bDOM: downloading tiles {missing} (~260 MB each) ...")
        link = requests.get(f"{BDOM_PREPARE_URL}items={','.join(ids[l] for l in missing)}&format=zip",
                            headers=_HEADERS, timeout=900).text.strip()
        zpath = TERRAIN_CACHE_DIR / "bdom20_download.zip"
        with requests.get(link, headers=_HEADERS, stream=True, timeout=3600) as r:
            r.raise_for_status()
            with open(zpath, "wb") as fh:
                for chunk in r.iter_content(1 << 20):
                    fh.write(chunk)
        with zipfile.ZipFile(zpath) as z:
            for name in z.namelist():
                if name.endswith(".laz"):
                    z.extract(name, TERRAIN_CACHE_DIR)
        zpath.unlink()
    files = [f for l in labels for f in _cached_tiles(l)]
    if not files:
        raise RuntimeError(f"no bDOM tiles available for window {W},{S} -> {E},{N}")
    return files


def build_bdom_rasters(area_name: str, area: dict) -> tuple[Path, Path]:
    """Rasterise the bDOM points onto the area's 20 cm window: surface height and NDVI.

    The bDOM is a regular 20 cm grid of single points, so with a whole-metre window each
    cell receives exactly one point — no interpolation.
    """
    import laspy  # optional dependency, only needed for the terrain model

    W, S, E, N = area_window(area)
    nc, nr = round((E - W) / BDOM_RES_M), round((N - S) / BDOM_RES_M)
    z_path = TERRAIN_DIR / f"{area_name}_bdom20.tif"
    v_path = TERRAIN_DIR / f"{area_name}_ndvi20.tif"
    if _matches(z_path, W, N, nc, nr, BDOM_RES_M) and _matches(v_path, W, N, nc, nr, BDOM_RES_M):
        return z_path, v_path

    files = ensure_bdom_tiles(W, S, E, N)
    z = np.full(nr * nc, np.nan, np.float32)
    red = np.zeros(nr * nc, np.float32)
    nir = np.zeros(nr * nc, np.float32)
    for f in files:
        with laspy.open(f) as lf:
            for pts in lf.chunk_iterator(10_000_000):
                x, y = np.asarray(pts.x), np.asarray(pts.y)
                m = (x >= W) & (x < E) & (y > S) & (y <= N)
                if not m.any():
                    continue
                c = ((x[m] - W) / BDOM_RES_M).astype(np.int64)
                r = ((N - y[m]) / BDOM_RES_M).astype(np.int64)
                ok = (c >= 0) & (c < nc) & (r >= 0) & (r < nr)
                idx = r[ok] * nc + c[ok]
                z[idx] = np.asarray(pts.z)[m][ok]
                red[idx] = np.asarray(pts.red)[m][ok]
                nir[idx] = np.asarray(pts.nir)[m][ok]
    ndvi = np.where(np.isfinite(z), (nir - red) / np.maximum(nir + red, 1), np.nan).astype(np.float32)

    TERRAIN_DIR.mkdir(parents=True, exist_ok=True)
    tf = from_origin(W, N, BDOM_RES_M, BDOM_RES_M)
    prof = dict(driver="GTiff", width=nc, height=nr, count=1, dtype="float32", crs=UTM,
                transform=tf, nodata=np.nan, compress="deflate", predictor=3, tiled=True)
    for path, arr in ((z_path, z.reshape(nr, nc)), (v_path, ndvi.reshape(nr, nc))):
        with rasterio.open(path, "w", **prof) as dst:
            dst.write(arr, 1)
    print(f"  bDOM: wrote {z_path.name} and {v_path.name} "
          f"({nc} x {nr} px, {100 * np.isfinite(z).mean():.1f}% filled)")
    return z_path, v_path


def _save_raster_image(path: Path, arr: np.ndarray, extent: tuple, kind: str,
                       vmin: float, vmax: float, title: str, source_note: str = "") -> None:
    """PNG of one area raster in its own UTM extent, with a labelled colour scale.

    kind "elevation": metres above NHN (DHHN2016), terrain colours.
    kind "height":    metres above ground, clipped at 0 (small negatives are noise).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if kind == "height":
        shown, cmap, label = np.clip(arr, 0, None), "YlGn", "height above ground (m)"
    else:
        shown, cmap, label = arr, "terrain", "elevation above NHN (m)"
    v = arr[np.isfinite(arr)]
    stats = (f"min {v.min():.1f}  median {np.median(v):.1f}  p99 {np.percentile(v, 99):.1f}  "
             f"max {v.max():.1f} m  |  {arr.shape[1]} x {arr.shape[0]} px")
    fig, ax = plt.subplots(figsize=(10, 10.5))
    im = ax.imshow(shown, extent=[extent[0], extent[1], extent[2], extent[3]], origin="upper",
                   cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    fig.colorbar(im, ax=ax, fraction=.046, pad=.02, label=label)
    ax.set_title(f"{title}\n{stats}", fontsize=11)
    ax.set_xlabel("easting (m, EPSG:25832)"); ax.set_ylabel("northing (m)")
    ax.ticklabel_format(style="plain", useOffset=False); ax.tick_params(labelsize=8)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.text(0.99, 0.005, f"© GeoBasis-DE / LVermGeo ST, dl-de/by-2-0{'; ' + source_note if source_note else ''}", ha="right",
             fontsize=7, color="#555")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Area canopy: nDOM + NDVI on the 20 cm grid
# --------------------------------------------------------------------------------------

class AreaCanopy:
    """nDOM and NDVI for one area on the 20 cm window grid, ready for per-tile sampling."""

    def __init__(self, area_name: str, area: dict):
        self.area_name = area_name
        self.W, self.S, self.E, self.N = area_window(area)
        dgm_path = fetch_dgm1(area_name, area)
        dom_path = fetch_dom1(area_name, area)
        z_path, v_path = build_bdom_rasters(area_name, area)
        with rasterio.open(dgm_path) as ds:
            dgm = ds.read(1).astype(np.float32)
        with rasterio.open(dom_path) as ds:
            dom = ds.read(1).astype(np.float32)
            if ds.nodata is not None:
                dom[dom == ds.nodata] = np.nan
        with rasterio.open(z_path) as ds:
            bdom = ds.read(1)
        with rasterio.open(v_path) as ds:
            self.ndvi = ds.read(1)
        k = round(DGM_RES_M / BDOM_RES_M)        # each DGM pixel covers exactly k x k bDOM cells
        self.ndom = bdom - np.repeat(np.repeat(dgm, k, axis=0), k, axis=1)

        # Height-above-ground products for the area, written alongside the inputs:
        # nDOM20 is the surface the crowns and heights are taken from; nDOM1 is the
        # coarser DOM1-based equivalent (crown edges ~0.5 m wider) kept for comparison.
        ndom1_path = TERRAIN_DIR / f"{area_name}_ndom1.tif"
        ndom20_path = TERRAIN_DIR / f"{area_name}_ndom20.tif"
        _write_float(ndom1_path, dom - dgm, self.W, self.N, DGM_RES_M)
        _write_float(ndom20_path, self.ndom, self.W, self.N, BDOM_RES_M)
        self.products = {"DGM1": dgm_path, "DOM1": dom_path, "bDOM20": z_path, "NDVI20": v_path,
                         "nDOM1": ndom1_path, "nDOM20": ndom20_path}

        # Images of the surfaces used, next to the rasters. DOM1 and bDOM20 share one
        # elevation colour scale so they compare directly; both nDOMs share 0–30 m.
        lo, hi = float(np.nanpercentile(dgm, 0.5)), float(np.nanpercentile(bdom, 99.5))
        images = {
            # DGM gets its own colour range: on the shared 45–75 m scale the ~10 m of ground
            # relief would render as one flat colour.
            "DGM1":   (dgm,         DGM_RES_M,  "elevation",
                       float(np.nanpercentile(dgm, 0.5)), float(np.nanpercentile(dgm, 99.5)),
                       "DGM1 — bare-earth terrain, 1 m (LVermGeo WCS; own colour range)"),
            "DOM1":   (dom,         DGM_RES_M,  "elevation", lo, hi,
                       "DOM1 — top surface, 1 m (LVermGeo WCS)"),
            "bDOM20": (bdom,        BDOM_RES_M, "elevation", lo, hi,
                       "bDOM20 — top surface from aerial-image matching, 20 cm"),
            "nDOM1":  (dom - dgm,   DGM_RES_M,  "height",    0.0, 30.0,
                       "nDOM1 = DOM1 − DGM1 — height above ground, 1 m"),
            "nDOM20": (self.ndom,   BDOM_RES_M, "height",    0.0, 30.0,
                       "nDOM20 = bDOM20 − DGM1 — height above ground, 20 cm (used for crowns + heights)"),
        }
        # Acquisition dates for ovgu_bbox's tiles (DOP/bDOM flight-date layer and the DGM
        # currency map); other areas may differ, so the note names the source of each layer.
        notes = {"DGM1": "terrain from airborne laser scanning (DGM currency map: 2022 for Magdeburg)",
                 "DOM1": "DOM1 is the bDOM aggregated to 1 m (aerial flight 2024)",
                 "bDOM20": "aerial-image matching, flight 2024",
                 "nDOM1": "DOM1 (2024) minus DGM1 (2022)",
                 "nDOM20": "bDOM20 (2024) minus DGM1 (2022)"}
        for name, (arr, res, kind, vmin, vmax, title) in images.items():
            png = TERRAIN_DIR / f"{area_name}_{name.lower()}.png"
            _save_raster_image(png, arr, (self.W, self.E, self.S, self.N), kind, vmin, vmax,
                               f"{area_name} — {title}", notes.get(name, ""))
            self.products[f"{name} image"] = png

        for name, p in self.products.items():
            print(f"    {name:<13} {p.relative_to(TERRAIN_DIR.parents[1])}  ({p.stat().st_size / 1e6:.1f} MB)")
        del bdom, dgm, dom

    def sample(self, x0: float, y0_top: float, px: float, py: float, width: int, height: int):
        """nDOM and NDVI at the pixel centres of a grid (origin top-left), nearest cell."""
        xs = x0 + (np.arange(width) + 0.5) * px
        ys = y0_top - (np.arange(height) + 0.5) * py
        c = np.floor((xs - self.W) / BDOM_RES_M).astype(np.int64)
        r = np.floor((self.N - ys) / BDOM_RES_M).astype(np.int64)
        cin = (c >= 0) & (c < self.ndom.shape[1])
        rin = (r >= 0) & (r < self.ndom.shape[0])
        ndom = np.full((height, width), np.nan, np.float32)
        ndvi = np.full((height, width), np.nan, np.float32)
        rr, cc = np.ix_(np.where(rin)[0], np.where(cin)[0])
        ndom[rr, cc] = self.ndom[r[rin][:, None], c[cin][None, :]]
        ndvi[rr, cc] = self.ndvi[r[rin][:, None], c[cin][None, :]]
        return ndom, ndvi


# --------------------------------------------------------------------------------------
# Per-tile crown delineation
# --------------------------------------------------------------------------------------

_COLUMNS = ["tree_id", "geometry", "height_m", "allometric_height_m", "crown_radius_m",
            "crown_area_m2", "vegetation_model", "ndom_height_m", "ndom_p95_m",
            "treetop_x", "treetop_y"]


def segment_tile(
    canopy: AreaCanopy,
    bbox: dict,
    shape: tuple[int, int],
    tile_id_offset: int = 0,
    vegetation_model: str = "terrain",
    dominant_genus: str | None = None,
    min_component_pixels: int = MIN_COMPONENT_PIXELS,
) -> tuple[np.ndarray, gpd.GeoDataFrame]:
    """Tree mask (on the tile image grid) and crown polygons with nDOM heights for one tile.

    shape is the tile image's (H, W); the mask is returned on exactly that grid so it can
    go into save_segmentation() like any image model's mask. tile_id_offset makes tree_id
    unique across tiles, which the shadow step relies on when it borrows crowns from
    neighbouring tiles.
    """
    H, W = shape
    west, south = _to_utm.transform(bbox["west"], bbox["south"])
    east, north = _to_utm.transform(bbox["east"], bbox["north"])
    px, py = (east - west) / W, (north - south) / H         # same mapping as casting._bbox_to_transform
    mx, my = round(TERRAIN_TILE_MARGIN_M / px), round(TERRAIN_TILE_MARGIN_M / py)
    gw, gh = W + 2 * mx, H + 2 * my
    gx0, gy0 = west - mx * px, north + my * py
    ndom, ndvi = canopy.sample(gx0, gy0, px, py, gw, gh)

    veg = (ndvi > TERRAIN_NDVI_MIN) & (ndom > TERRAIN_MIN_HEIGHT_M)
    veg = ndi.binary_opening(veg, iterations=2)              # drop speckle and roof-edge slivers
    smooth = ndi.gaussian_filter(np.where(veg, np.nan_to_num(ndom), 0.0),
                                 sigma=TERRAIN_SMOOTH_SIGMA_M / px)
    peaks = peak_local_max(smooth, min_distance=max(1, round(TERRAIN_TREETOP_MIN_DIST_M / px)),
                           threshold_abs=TERRAIN_TREETOP_MIN_HEIGHT_M,
                           labels=veg.astype(np.int32), exclude_border=False)
    tree_mask = veg[my:my + H, mx:mx + W].copy()
    if len(peaks) == 0:
        return tree_mask, gpd.GeoDataFrame(columns=_COLUMNS, geometry="geometry", crs=UTM)

    markers = np.zeros(veg.shape, np.int32)
    markers[peaks[:, 0], peaks[:, 1]] = np.arange(1, len(peaks) + 1)
    labels = watershed(-smooth, markers, mask=veg)

    # Keep each crown only in the tile that holds its treetop.
    own = (peaks[:, 0] >= my) & (peaks[:, 0] < my + H) & (peaks[:, 1] >= mx) & (peaks[:, 1] < mx + W)
    keep = set((np.arange(1, len(peaks) + 1))[own].tolist())

    A, B = ALLOMETRIC_PROFILES.get(dominant_genus, (ALLOMETRIC_A, ALLOMETRIC_B)) \
        if dominant_genus else (ALLOMETRIC_A, ALLOMETRIC_B)
    transform = from_origin(gx0, gy0, px, py)
    counts = np.bincount(labels.ravel(), minlength=len(peaks) + 1)
    polys: dict[int, object] = {}
    for geom, val in rio_shapes(labels, mask=labels > 0, transform=transform):
        v = int(val)
        if v in keep:
            g = sg_shape(geom)
            if v not in polys or g.area > polys[v].area:
                polys[v] = g

    records = []
    for v, geom in polys.items():
        n_px = int(counts[v])
        if n_px < min_component_pixels:
            continue
        pr, pc = peaks[v - 1]
        crown_area = n_px * px * py
        vals = ndom[labels == v]
        records.append({
            "tree_id": tile_id_offset + v,
            "geometry": geom,
            "height_m": float(ndom[pr, pc]),
            "allometric_height_m": float(math.exp(A + B * math.log(crown_area))),
            "crown_radius_m": math.sqrt(crown_area / math.pi),
            "crown_area_m2": crown_area,
            "vegetation_model": vegetation_model,
            "ndom_height_m": float(ndom[pr, pc]),
            "ndom_p95_m": float(np.nanpercentile(vals, 95)),
            "treetop_x": gx0 + (pc + 0.5) * px,
            "treetop_y": gy0 - (pr + 0.5) * py,
        })
    gdf = (gpd.GeoDataFrame(records, geometry="geometry", crs=UTM) if records
           else gpd.GeoDataFrame(columns=_COLUMNS, geometry="geometry", crs=UTM))
    return tree_mask, gdf
