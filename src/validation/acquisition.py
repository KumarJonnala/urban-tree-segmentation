"""When was the orthophoto taken? Date from the LVermGeo tile index, time from building shadows."""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import requests
from scipy import ndimage as ndi

from src.config import AREAS, DOP_ARCHIVE_URL, DOP_CYCLE, VALIDATION_DIR
from src.shadow.solar import sun_position
from src.validation.grid import Scene, _to_utm, ray_cast

_HEADERS = {"User-Agent": "Mozilla/5.0"}     # the portal rejects the default client name


def flight_date(area: str, refresh: bool = False) -> dt.date:
    """Published flight date of the saved tiles, cached in data/validation/."""
    cache = VALIDATION_DIR / f"{area}_acquisition.json"
    cycle = DOP_CYCLE[area]
    if cache.exists() and not refresh:
        c = json.loads(cache.read_text())
        if c["cycle"] == cycle:
            return dt.date.fromisoformat(c["date"])

    url = DOP_ARCHIVE_URL.format(cycle=cycle)
    r = requests.get(url, headers=_HEADERS, timeout=120)
    r.raise_for_status()
    a = AREAS[area]
    w, s = _to_utm.transform(a["west"], a["south"])
    e, n = _to_utm.transform(a["east"], a["north"])
    # Tile names are "32" + easting km + northing km of the south-west corner, 2 km grid.
    names = {f"32{x}{y}" for x in range(int(w // 2000) * 2, int(e // 1000) + 1, 2)
             for y in range(int(s // 2000) * 2, int(n // 1000) + 1, 2)}
    found = {f["properties"]["NAME"]: f["properties"]["BFDATUM"] for f in r.json()["features"]
             if f["properties"]["NAME"] in names}
    if set(found) != names:
        raise ValueError(f"Tiles missing from {url}: {sorted(names - set(found))}")
    if len(set(found.values())) != 1:
        raise ValueError(f"{area} spans several flight dates: {found}")
    date = dt.datetime.strptime(next(iter(found.values())), "%d.%m.%Y").date()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({"area": area, "cycle": cycle, "date": date.isoformat(),
                                 "tiles": found, "source": url}, indent=2) + "\n")
    return date


def _corr(n, sx, sy, sxx, syy, sxy):
    cov = n * sxy - sx * sy
    return cov / np.sqrt(np.maximum((n * sxx - sx ** 2) * (n * syy - sy ** 2), 1e-12))


def estimate_time(scene: Scene, darkness: np.ndarray, date: dt.date, start_h: float = 6.0,
                  end_h: float = 16.0, step_min: int = 2, n_boot: int = 1000,
                  min_tile_px: int = 3000, seed: int = 42) -> dict:
    """UTC time on `date` whose BUILDING shadows best match image darkness.

    Tree shadows never vote: ground that any tree could shade at any candidate time is
    excluded, so the trees being validated do not influence the time.
    """
    day = dt.datetime(date.year, date.month, date.day, tzinfo=dt.timezone.utc)
    suns = []
    for m in range(int(start_h * 60), int(end_h * 60) + 1, step_min):
        when = day + dt.timedelta(minutes=m)
        az, el = sun_position(scene.lat, scene.lon, when)
        if el > 10:
            suns.append((when, az, el))
    bld = np.where(scene.structure, scene.ndom, 0)
    trees = np.where(scene.tree, scene.ndom, 0)

    def search(candidates, window):
        """Score candidates on ground clear of tree shade throughout `window`."""
        near_tree = scene.tree.copy()
        for _, az, el in window[::max(1, 10 // step_min)] + window[-1:]:
            near_tree |= ray_cast(trees, az, el, scene.res)
        near_tree = ndi.binary_dilation(near_tree, iterations=max(1, round(1 / scene.res)))
        near_bld = ndi.binary_dilation(scene.structure, iterations=round(30 / scene.res))
        dom = scene.ground & np.isfinite(darkness) & near_bld & ~near_tree
        y, tid = darkness[dom].astype(float), scene.tile_id[dom]
        k = len(scene.tiles)
        n = np.bincount(tid, minlength=k).astype(float)
        sy, syy = np.bincount(tid, y, k), np.bincount(tid, y * y, k)
        stats = []
        for _, az, el in candidates:
            s = ray_cast(bld, az, el, scene.res)[dom].astype(float)
            sx = np.bincount(tid, s, k)
            stats.append((n, sx, sy, sx, syy, np.bincount(tid, s * y, k)))
        return np.array(stats), n                       # (candidate, statistic, tile)

    # Coarse pass over the day, then a fine pass around it: a narrow window frees far more
    # ground from potential tree shade than the whole day does.
    coarse = suns[::max(1, 20 // step_min)]
    st, _ = search(coarse, coarse)
    c0 = coarse[int(np.argmax(_corr(*st.sum(axis=2).T)))][0]
    fine = [s for s in suns if abs((s[0] - c0).total_seconds()) <= 3600]
    st, n = search(fine, fine)
    curve = _corr(*st.sum(axis=2).T)
    best = int(np.argmax(curve))

    rng = np.random.default_rng(seed)
    used = np.where(n > 0)[0]
    boot = [int(np.argmax(_corr(*st[:, :, rng.choice(used, len(used))].sum(axis=2).T)))
            for _ in range(n_boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5]).round().astype(int)
    per_tile = []
    for i in used:
        if n[i] >= min_tile_px:
            c = _corr(*st[:, :, i].T)
            j = int(np.argmax(c))
            t = scene.tiles[i]
            per_tile.append({"tile": f"{t['ix']}_{t['iy']}", "time_utc": fine[j][0].strftime("%H:%M"),
                             "corr": round(float(c[j]), 3), "n_px": int(n[i])})
    return {"when": fine[best][0], "low": fine[lo][0], "high": fine[hi][0],
            "azimuth": fine[best][1], "elevation": fine[best][2], "corr": float(curve[best]),
            "n_px": int(n.sum()), "per_tile": per_tile,
            "curve": [(s[0], float(c)) for s, c in zip(fine, curve)]}
