"""End-to-end shadow validation for one area; used by `pipeline.py validate-shadows`."""
from __future__ import annotations

import datetime as dt
import json

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from src.config import OUTPUT_DIR, VALIDATION_DIR, VALIDATION_MAX_TREE_M
from src.shadow.solar import sun_position
from src.validation import labels, metrics, predict
from src.validation.acquisition import estimate_time, flight_date
from src.validation.grid import load_scene, ray_cast, shadeable_from_outside, sweep
from src.validation.observed import darkness, observed_shadow, shadow_score

MODELS = ("tcd_segformer", "terrain")


def validate(area: str, tile_size: int = 250, when: dt.datetime | None = None,
             models=MODELS, write: bool = True) -> dict:
    """Run the whole comparison. Returns results plus the masks needed for figures."""
    scene = load_scene(area, tile_size)
    date = flight_date(area)
    print(f"  flight date (LVermGeo tile index): {date}")
    timing = estimate_time(scene, darkness(scene), date)
    print(f"  time from building shadows: {timing['when']:%H:%M} UTC "
          f"(95% {timing['low']:%H:%M}-{timing['high']:%H:%M})")
    when = when or timing["when"]
    az, el = sun_position(scene.lat, scene.lon, when)
    print(f"  casting for {when:%Y-%m-%d %H:%M} UTC: sun azimuth {az:.1f}, elevation {el:.1f} deg")

    score = shadow_score(scene)
    label_check = labels.evaluate(scene, score)
    obs, certain = observed_shadow(score, offset=label_check["offset"] if label_check else 0.0)

    segs = {m: predict.load_segmentation(scene, m) for m in models}
    # One evaluation area for every method: open ground, under nobody's canopy or building,
    # and not shaded by a structure (the pipeline does not model building shadows).
    canopy = np.zeros(scene.shape, bool)
    for m in models:
        for t, s in zip(scene.tiles, segs[m]):
            canopy |= np.nan_to_num(scene.put((s == 1) | (s == 3), t)) > 0
    built = ray_cast(np.where(scene.structure, scene.ndom, 0), az, el, scene.res)
    built = ndi.binary_dilation(built, iterations=round(1 / scene.res))
    # Trees beyond the sunward edge are unknown to every method, so ground they could shade is out.
    edge = shadeable_from_outside(scene.tile_id >= 0, az, el, scene.res, VALIDATION_MAX_TREE_M)
    open_ground = scene.ground & ~canopy & ~edge
    domain = open_ground & ~built & certain
    shares = {"open_ground_share": float(open_ground.mean()),
              "removed_sunward_edge": float((scene.ground & ~canopy & edge).sum() / (scene.ground & ~canopy).sum()),
              "removed_building_shade": float((open_ground & built).sum() / open_ground.sum()),
              "removed_uncertain": float((open_ground & ~built & ~certain).sum() / (open_ground & ~built).sum()),
              "observed_shadow_share": float(obs[domain].mean()), "domain_px": int(domain.sum())}

    boot = metrics.boot_index(len(scene.tiles))
    rows, tiles, cnt, masks, layers, causes, trees = [], [], {}, {}, {}, {}, []

    def add(method, variant, mask, dom=domain):
        c = metrics.counts(scene, obs, mask, dom)
        cnt[(method, variant)] = c
        rows.append({"method": method, "variant": variant, **metrics.summarise(c, boot),
                     **metrics.tolerant(scene, obs, mask, dom)})
        return c

    tree_h = np.where(scene.tree, scene.ndom, 0)
    ndom_shadow = ray_cast(np.where(scene.tree | scene.structure, scene.ndom, 0), az, el, scene.res)
    add("ndom_raycast", "reference", ndom_shadow)

    for m in models:
        registry = predict.load_crowns(scene, m)
        registry_h = registry["height_m"].where(registry["height_source"] == "measured")
        for variant in predict.VARIANTS:
            crowns = predict.load_crowns(scene, m, variant).assign(registry_height_m=registry_h)
            polys = []
            mask = predict.pipeline_shadow(scene, m, crowns, segs[m], when, polygons=polys)
            layers[(m, variant)] = {"trees": crowns, "shadows": gpd.GeoDataFrame(
                pd.concat([p for p in polys if len(p)], ignore_index=True), crs=crowns.crs)}
            masks[(m, variant)] = mask
            c = add(m, variant, mask)
            for i, t in enumerate(scene.tiles):
                tiles.append({"method": m, "variant": variant, "tile": f"{t['ix']}_{t['iy']}",
                              "n_px": int(c[:, i].sum()), **metrics._rates(*c[:, i])})
            print(f"  {m:14s} {variant:12s} IoU {rows[-1]['iou']:.3f} "
                  f"[{rows[-1]['iou_low']:.3f}, {rows[-1]['iou_high']:.3f}]  "
                  f"P {rows[-1]['precision']:.3f}  R {rows[-1]['recall']:.3f}")

            L = predict.shadow_length(crowns.height_m, crowns.crown_radius_m, el)
            if variant == "method_only":
                # Same shadow geometry without tile edges or the building cut-off.
                add(m, "area_sweep", sweep(predict.burn(scene, crowns, L), az, scene.res))
            else:
                # Why is it wrong? Undo one simplification at a time, as shipped.
                top = predict.burn(scene, crowns, predict.shadow_length(
                    _crown_top(scene, crowns), crowns.crown_radius_m, el, cap=False))
                no_block = predict.pipeline_shadow(scene, m, crowns, segs[m], when, buildings_block=False)
                full = sweep(predict.burn(scene, crowns, L), az, scene.res)
                uncapped = sweep(predict.burn(scene, crowns, predict.shadow_length(
                    crowns.height_m, crowns.crown_radius_m, el, cap=False)), az, scene.res)
                right_h = sweep(top, az, scene.res)
                tree_rc = ray_cast(tree_h, az, el, scene.res)
                causes[m] = {
                    "missed": metrics.breakdown(domain & obs & ~mask, [
                        ("building cut-off", no_block), ("tile edge", full), ("length cap", uncapped),
                        ("height too low", right_h), ("crown missing or too small", tree_rc)],
                        "not explained by trees in nDOM"),
                    "false": metrics.breakdown(domain & ~obs & mask, [
                        ("height too high", ~right_h), ("crown shape (flat-top sweep, outline)", ~tree_rc)],
                        "nDOM also predicts shade")}
                near = metrics.isolated_tree_lengths(scene, crowns, obs, mask, certain, az, el)
                trees.append(near.assign(method=m))

    # Does the result survive the timing uncertainty?
    sens = []
    for label in ("low", "high"):
        for m in models:
            crowns = predict.load_crowns(scene, m, "method_only")
            mk = predict.pipeline_shadow(scene, m, crowns, segs[m], timing[label])
            sens.append({"method": m, "time_utc": f"{timing[label]:%H:%M}",
                         "iou": float(metrics._rates(*metrics.counts(scene, obs, mk, domain).sum(axis=1))["iou"])})

    diffs = {v: metrics.iou_difference(cnt[(models[1], v)], cnt[(models[0], v)], boot)
             for v in predict.VARIANTS} if len(models) == 2 else {}
    res = {"area": area, "tile_size": tile_size, "date": date.isoformat(), "used_utc": f"{when:%H:%M}",
           "time_utc": f"{timing['when']:%H:%M}", "time_low": f"{timing['low']:%H:%M}",
           "time_high": f"{timing['high']:%H:%M}", "sun_azimuth": az, "sun_elevation": el,
           "timing_corr": timing["corr"], "timing_per_tile": timing["per_tile"], **shares,
           "label_check": label_check or "pending - label data/validation/labels first",
           "iou_difference": diffs, "error_breakdown": causes, "time_sensitivity": sens}
    out = {"results": res, "scores": pd.DataFrame(rows), "tiles": pd.DataFrame(tiles),
           "trees": pd.concat(trees, ignore_index=True), "scene": scene, "timing": timing,
           "observed": obs, "certain": certain, "domain": domain, "masks": masks, "layers": layers,
           "buildings": gpd.read_file(OUTPUT_DIR / f"buildings_{area}.fgb")}

    if write:
        VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
        stem = VALIDATION_DIR / f"{area}_{tile_size}m"
        out["scores"].round(4).to_csv(f"{stem}_shadow_scores.csv", index=False)
        out["tiles"].round(4).to_csv(f"{stem}_shadow_tiles.csv", index=False)
        out["trees"].round(2).to_csv(f"{stem}_shadow_trees.csv", index=False)
        with open(f"{stem}_shadow_validation.json", "w") as f:
            json.dump(res, f, indent=2)
            f.write("\n")
        from src.validation.figures import agreement_map
        for (m, v), mask in masks.items():
            agreement_map(out, m, v, f"{stem}_{m}_{v}_agreement.png")
        labels.export(scene, score, masks, open_ground & ~built)
        print(f"  written to {VALIDATION_DIR.relative_to(OUTPUT_DIR.parents[1])}/")
    return out


def _crown_top(scene, crowns):
    """Highest nDOM (95th percentile) inside each crown; the crown's own height if not covered."""
    ids = predict.burn(scene, crowns, crowns.uid).astype(int)
    top = ndi.labeled_comprehension(scene.ndom, ids, crowns.uid.to_numpy(),
                                    lambda v: np.percentile(v, 95), float, np.nan)
    return np.where(np.isfinite(top) & (top > 0), top, crowns.height_m)
