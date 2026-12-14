"""Blind hand labels: an independent check of the observed-shadow mask."""
from __future__ import annotations

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from src.config import OUTPUT_DIR, TERRAIN_NDVI_MIN, VALIDATION_DIR
from src.validation.grid import Scene, tile_bounds
from src.validation.observed import observed_shadow

CHIP_M = 24.0


def _dir(scene):
    return VALIDATION_DIR / "labels" / scene.area


def _away_from_tile_edges(scene: Scene) -> np.ndarray:
    """Pixels whose whole chip lies inside one tile image."""
    out = np.zeros(scene.shape, bool)
    for t in scene.tiles:
        w, s, e, n = tile_bounds(t)
        c0, r0 = ~scene.transform * (w + CHIP_M / 2, n - CHIP_M / 2)
        c1, r1 = ~scene.transform * (e - CHIP_M / 2, s + CHIP_M / 2)
        if r1 > r0 and c1 > c0:
            out[max(0, int(np.ceil(r0))):max(0, int(r1)), max(0, int(np.ceil(c0))):max(0, int(c1))] = True
    return out


def export(scene: Scene, score, masks: dict, domain, n: int = 200, seed: int = 42) -> None:
    """Write image chips, an empty labels.csv and a labelling page. Never overwrites an export.

    Points are stratified by surface and by whether any method predicts shade there, but the
    strata go to a separate file so the labeller sees neither predictions nor the mask.
    """
    d = _dir(scene)
    if (d / "labels.csv").exists():
        return
    (d / "chips").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    veg, pred = scene.ndvi > TERRAIN_NDVI_MIN, np.any(list(masks.values()), axis=0)
    ok = domain & np.isfinite(score) & _away_from_tile_edges(scene)
    pts = []
    for v in (True, False):
        for p in (True, False):
            rr, cc = np.where(ok & (veg == v) & (pred == p))
            pick = rng.choice(len(rr), min(n // 4, len(rr)), replace=False)
            pts += [{"row": rr[i], "col": cc[i], "vegetated": v, "predicted": p,
                     "weight": len(rr) / len(pick)} for i in pick]
    key = pd.DataFrame(pts).sample(frac=1, random_state=seed).reset_index(drop=True)
    key.insert(0, "id", np.arange(1, len(key) + 1))
    for p in key.itertuples():
        x, y = scene.transform * (p.col + 0.5, p.row + 0.5)
        t = scene.tiles[scene.tile_id[p.row, p.col]]
        w, s, e, nn = tile_bounds(t)
        img = Image.open(OUTPUT_DIR / scene.area / f"{scene.tile_size}m" /
                         f"{scene.area}_tile_{t['ix']}_{t['iy']}.png").convert("RGB")
        px = (e - w) / img.width
        cx, cy, h = (x - w) / px, (nn - y) / ((nn - s) / img.height), CHIP_M / 2 / px
        chip = img.crop([int(cx - h), int(cy - h), int(cx + h), int(cy + h)]).resize((480, 480), Image.LANCZOS)
        ImageDraw.Draw(chip).ellipse([230, 230, 250, 250], outline=(255, 40, 40), width=2)
        chip.save(d / "chips" / f"{p.id:03d}.jpg", quality=92)
    key.to_csv(d / "key_do_not_open_while_labelling.csv", index=False)
    pd.DataFrame({"id": key.id, "label": ""}).to_csv(d / "labels.csv", index=False)
    (d / "label.html").write_text(_PAGE.replace("__N__", str(len(key))))


def evaluate(scene: Scene, score) -> dict | None:
    """Mask accuracy against the labels, or None until at least 50 points are labelled.

    Half the points choose the threshold offset, the other half measure accuracy, weighted
    back to the share of ground each stratum represents.
    """
    d = _dir(scene)
    if not (d / "labels.csv").exists():
        return None
    lab = pd.read_csv(d / "labels.csv", dtype={"label": "string"})
    df = lab.merge(pd.read_csv(d / "key_do_not_open_while_labelling.csv"), on="id")
    df = df[df.label.isin(["shadow", "sun"])]
    if len(df) < 50:
        return None
    s, y, w = score[df.row, df.col], (df.label == "shadow").to_numpy(), df.weight.to_numpy()
    tune = np.random.default_rng(0).permutation(len(df)) < len(df) // 2
    acc = lambda o, m: float((w[m] * ((s[m] > o) == y[m])).sum() / w[m].sum())
    grid = np.round(np.arange(-1, 1.01, 0.05), 2)
    a = np.array([acc(o, tune) for o in grid])
    best = grid[a >= a.max() - 1e-9]
    offset = float(best[np.argmin(np.abs(best))])
    certain = observed_shadow(score, offset)[1][df.row, df.col]
    return {"n_labelled": int(len(df)), "offset": offset, "held_out_accuracy": acc(offset, ~tune),
            "held_out_accuracy_certain_px": acc(offset, ~tune & certain)}


_PAGE = """<!doctype html><meta charset="utf-8"><title>Label shadow points</title>
<style>body{font:16px system-ui;max-width:560px;margin:24px auto;padding:0 16px}
img{width:480px;max-width:100%;display:block;margin:12px 0}button{font:inherit;padding:8px 14px;margin-right:6px}</style>
<h1>Is the ground inside the red circle in shadow?</h1>
<p>Keys: S = shadow, L = sunlit, U = unclear, Backspace = go back. Progress is kept in this browser.</p>
<p id="p"></p><img id="i" alt="Aerial photo chip"><div>
<button onclick="put('shadow')">Shadow (S)</button><button onclick="put('sun')">Sunlit (L)</button>
<button onclick="put('unclear')">Unclear (U)</button><button onclick="back()">Back</button></div>
<p><button onclick="save()">Download labels.csv</button> then replace the labels.csv in this folder with it.</p>
<script>
const N=__N__,K='labels:'+location.pathname;let a=JSON.parse(localStorage.getItem(K)||'[]');
function show(){const k=a.length;document.getElementById('p').textContent=k<N?`Point ${k+1} of ${N}`:'All done. Download the file.';
document.getElementById('i').src=k<N?`chips/${String(k+1).padStart(3,'0')}.jpg`:'';localStorage.setItem(K,JSON.stringify(a))}
function put(v){if(a.length<N){a.push(v);show()}}function back(){a.pop();show()}
function save(){let t='id,label\\n';for(let k=0;k<N;k++)t+=`${k+1},${a[k]||''}\\n`;
const l=document.createElement('a');l.href=URL.createObjectURL(new Blob([t],{type:'text/csv'}));l.download='labels.csv';l.click()}
onkeydown=e=>{const v={s:'shadow',l:'sun',u:'unclear'}[e.key.toLowerCase()];if(v)put(v);if(e.key==='Backspace'){e.preventDefault();back()}};show()
</script>"""
