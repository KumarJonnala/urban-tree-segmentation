"""Synthetic checks: python -m pytest tests/  (or run this file directly)."""
import datetime as dt
import math
import sys
from pathlib import Path

import numpy as np
from rasterio.transform import from_origin

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.shadow.solar import sun_position
from src.validation.acquisition import estimate_time
from src.validation.grid import Scene, ray_cast, sweep

RES = 0.4


def test_block_shadow_length_and_direction():
    h = np.zeros((300, 300), np.float32)
    h[145:155, 145:155] = 10.0
    # Sun in the east at 45 deg: a 10 m block shades 10 m of ground to its west only.
    for s in (ray_cast(h, 90, 45, RES), sweep(h, 90, RES)):
        ground = s & (h == 0)
        rows, cols = np.where(ground)
        assert cols.max() < 145 and rows.min() >= 145 and rows.max() < 155
        assert abs((145 - cols.min()) * RES - 10.0) <= 2 * RES
    # Sun in the south at 30 deg: shadow points north, length 10 / tan(30).
    rows, _ = np.where(ray_cast(h, 180, 30, RES) & (h == 0))
    assert rows.max() < 145
    assert abs((145 - rows.min()) * RES - 10 / math.tan(math.radians(30))) <= 2 * RES


def test_time_is_recovered_from_building_shadows():
    rng = np.random.default_rng(0)
    ndom = np.zeros((700, 700), np.float32)
    for _ in range(25):
        r, c = rng.integers(40, 640, 2)
        ndom[r:r + 25, c:c + 35] = rng.uniform(8, 20)
    lat, lon, date = 52.1416, 11.646, dt.date(2024, 7, 21)
    truth = dt.datetime(2024, 7, 21, 13, 20, tzinfo=dt.timezone.utc)
    az, el = sun_position(lat, lon, truth)
    dark = ray_cast(ndom, az, el, RES) + rng.normal(0, 0.5, ndom.shape)
    tid = (np.arange(700)[:, None] // 350 * 2 + np.arange(700)[None] // 350).astype(np.int16)
    scene = Scene("synthetic", 140, [{"ix": i % 2, "iy": i // 2} for i in range(4)],
                  from_origin(0, 0, RES, RES), RES, lat, lon, np.zeros((700, 700, 3), np.float32),
                  ndom, np.zeros_like(ndom), tid, ndom > 0, np.zeros(ndom.shape, bool))
    got = estimate_time(scene, dark, date, n_boot=50)["when"]
    assert abs((got - truth).total_seconds()) <= 120


if __name__ == "__main__":
    test_block_shadow_length_and_direction()
    test_time_is_recovered_from_building_shadows()
    print("ok")
