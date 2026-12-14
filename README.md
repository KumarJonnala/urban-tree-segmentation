# Urban Shadow Analysis, Magdeburg

Urban satellite image segmentation and shadow modelling for shaded routing.

---

## Phases

1. **Data acquisition** — DOP20 orthophotos (Sachsen-Anhalt WMS, 20 cm/px) tiled at configurable sizes (100 / 250 / 500 / 1000 m); building and road footprints from OpenStreetMap
https://www.lvermgeo.sachsen-anhalt.de/de/gdp-geoinformationen.html
2. **Urban segmentation** — 4-class pixel map: `other | tree | road | building` using one of 7 vegetation models (default: TCD SegFormer)
https://huggingface.co/restor/tcd-segformer-mit-b5
3. **Shadow modelling** — Per-tree shadow projection using solar position, allometric height estimation, and watershed crown separation

---

## Usage

```bash
# Full pipeline at default tile size (250m)
python pipeline.py

# Full pipeline for all tile sizes [100, 250, 500, 1000]
python pipeline.py --all-sizes

# Download only — with preview
python pipeline.py download --dry-run --all-sizes
python pipeline.py download --tile-size 500

# Segment and shadow at a specific size
python pipeline.py segment --tile-size 250
python pipeline.py shadow --datetime-utc "2026-06-21T09:00:00" --tile-size 250

# Hourly shadow table for one tile across a day
python pipeline.py diurnal --date-utc "2026-06-21" --tile 1_1 --tile-size 250

# Merge per-tile FGBs into one full-area FGB (also runs automatically after segment/shadow)
python pipeline.py merge --all-sizes
python pipeline.py merge --layer trees --tile-size 250

# Check what has been computed
python pipeline.py status --all-sizes

# Reclaim the per-tile working set once the merged layers exist (~84% of data/orthophotos).
# Keeps merged FGBs, renders, figures, full-area images and the OSM layers; refuses to run
# for any area/size whose merged trees layer is missing. Undo with:
#   git restore data/orthophotos/
python pipeline.py cleanup --all-sizes --dry-run     # preview, deletes nothing
python pipeline.py cleanup --tile-size 250           # prompts before deleting
python pipeline.py cleanup --tile-size 250 --keep-masks   # keep _seg.npy for validation.ipynb §4
python pipeline.py all --tile-size 250 --cleanup     # run the pipeline, then clean up

# Alternative to TCD: crowns and heights from elevation data (DGM1 + bDOM20, LVermGeo).
# Downloads ~260 MB of bDOM per 2 km tile into cache/ on first use; outputs are labelled
# "terrain" and written to segments/{size}m_terrain/ and shadows/{size}m_terrain/, so TCD outputs
# are left untouched. The area rasters used (DGM1, DOM1, bDOM20, NDVI20, nDOM1, nDOM20) are
# written to data/terrain/{area}_*.tif.
python pipeline.py segment --vegetation-model terrain --area ovgu_bbox --tile-size 250
python pipeline.py shadow  --vegetation-model terrain --area ovgu_bbox --tile-size 250

# Benchmark all vegetation models side-by-side
python pipeline.py compare models

# Cross-size segmentation agreement (pairwise IoU, precision/recall)
python pipeline.py compare sizes
python pipeline.py compare sizes --resolution 0.5 --reference-size 250

# Validate predicted tree shadows against the shadows visible in the orthophotos
# (needs both TCD and terrain segment outputs; writes to data/validation/)
python pipeline.py validate-shadows --area ovgu_bbox --tile-size 250

# Tune hyperparameters for a model against a reference
python pipeline.py tune --model vari --tile 0_0

# All options
python pipeline.py --help
```

Interactive exploration: open `test_notebooks/shadow_analysis.ipynb` in Jupyter.

---

## Vegetation models

| Model | Type | Notes |
|---|---|---|
| `tcd_segformer` | Transformer (aerial) | **Default** — `restor/tcd-segformer-mit-b5` |
| `vari` | Spectral index | Fast, no GPU, tends to over-segment |
| `segformer_b5` | Transformer (ADE20K) | Broad greenness, over-segments |
| `samgeo` | SAM + VARI filter | Precise boundaries, slow |
| `deepforest` | Crown detector | Low recall on German urban trees |
| `ensemble` | VARI ∩ DeepForest | High precision, low recall |
| `terrain` | Elevation data (no image model) | Alternative to TCD: crowns from treetops in nDOM = bDOM20 − DGM1, vegetation from the bDOM's NDVI, **measured** heights. Sachsen-Anhalt only (LVermGeo data) |
| `deeplab` | CNN (VOC) | Not usable on aerial imagery |

**Model references**

- **TCD SegFormer** — SegFormer-MiT-B5 fine-tuned for tree cover delineation by Restor (restor.eco). Training data and metrics: [`restor/tcd-segformer-mit-b5`](https://huggingface.co/restor/tcd-segformer-mit-b5)
- **SegFormer** — Xie, S. et al. (2021). *SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers.* NeurIPS 2021. mIoU 51.8% on ADE20K (B5). HuggingFace: [`nvidia/segformer-b5-finetuned-ade-640-640`](https://huggingface.co/nvidia/segformer-b5-finetuned-ade-640-640)
- **SAM** — Kirillov, A. et al. (2023). *Segment Anything.* ICCV 2023. [`facebookresearch/segment-anything`](https://github.com/facebookresearch/segment-anything)
- **SamGeo** — Wu, Q. & Osco, L. (2023). *samgeo: A Python package for segmenting geospatial data with the Segment Anything Model (SAM).* Journal of Open Source Software, 8(89), 5663. [`opengeos/segment-geospatial`](https://github.com/opengeos/segment-geospatial)
- **DeepForest** — Weinstein, B.G. et al. (2020). *DeepForest: A Python package for RGB deep learning tree crown delineation.* Methods in Ecology and Evolution, 11(12), 1743–1751. F1 ≈ 0.66 on NEON benchmark. [`weecology/DeepForest`](https://github.com/weecology/DeepForest)
- **DeepLab** — Chen, L.-C. et al. (2017). *Rethinking Atrous Convolution for Semantic Image Segmentation.* arXiv:1706.05587. torchvision: `deeplabv3_resnet50`
- **VARI** — Gitelson, A.A. et al. (2002). *Novel algorithms for remote estimation of vegetation fraction.* Remote Sensing of Environment, 80(1), 76–87.

---

## Shadow modelling

**Height estimation** — allometric formula per crown cluster:
```
crown_radius = sqrt(area / π)
height       = 2 × crown_radius × 0.7
```

**Watershed split** — clusters with `crown_radius > MAX_CROWN_RADIUS_M` (default 8 m, set in `config.py`) are split into individual crowns via distance-transform watershed before height estimation, preventing sqrt(N) inflation from merged trees.

**Shadow projection** — sun azimuth and elevation from `pysolar`; shadow swept as a continuous pixel stripe from canopy edge to tip; propagation stops at building walls.

**Outputs per tile** — segmentation mask (`.npy`), overlay (`.png`), tree polygons with height and crown attributes (`.fgb`), shadow mask (`.png` + `.fgb`).

**Shadow modelling references**

- **Solar position** — Reda, I. & Andreas, A. (2004). *Solar position algorithm for solar radiation applications.* Solar Energy, 76(5), 577–589. Implemented via [`pysolar`](https://pysolar.readthedocs.io)
- **Allometric height** — Jucker, T. et al. (2017). *Allometric equations for integrating remote sensing imagery into forest monitoring programmes.* Global Change Biology, 23(1), 177–190. *(Provides the general RS-allometric framework; the specific H = 0.7 × crown_diameter ratio used here should be verified against urban tree allometry literature, e.g. Pretzsch et al.)*
- **Watershed crown delineation** — Beucher, S. & Meyer, F. (1993). *The morphological approach to segmentation: the watershed transformation.* In Mathematical Morphology in Image Processing, pp. 433–481. Distance-transform watershed applied via `scipy.ndimage` + `skimage.segmentation.watershed`.
- **Shadow geometry** — Lindberg, F. & Grimmond, C.S.B. (2011). *The influence of vegetation and building morphology on shadow patterns and mean radiant temperatures in urban areas.* Theoretical and Applied Climatology, 105(3–4), 311–323.

---

## Project structure

```
urban-shadow-analysis/
├── test_notebooks/         # exploratory Jupyter notebooks
├── src/
│   ├── config.py           # WMS settings, TILE_SIZE_M, TILE_SIZES_M, model defaults
│   ├── data_preprocessing/ # orthophoto fetching + tiling + OSM building/road fetch
│   ├── segmentation/       # vegetation models, overlay composition, comparison, tuning
│   ├── shadow/             # solar position, height estimation, shadow casting, viz
│   └── validation/         # predicted vs photographed shadows (validate-shadows)
├── data/
│   ├── orthophotos/
│   │   ├── {area}/
│   │   │   ├── {area}_full.png   # full-area overview image
│   │   │   ├── 100m/             # tile grids per size
│   │   │   ├── 250m/
│   │   │   └── ...
│   │   ├── segments/
│   │   │   ├── 100m/
│   │   │   ├── 250m/
│   │   │   └── ...
│   │   └── shadows/
│   │       ├── 100m/
│   │       │   └── diurnal/      # hourly outputs from `diurnal` command
│   │       ├── 250m/
│   │       └── ...
│   ├── sentinel2/          # Sentinel-2 time-series GeoTIFFs
│   └── sam_checkpoints/    # SAM ViT-B weights
├── pipeline.py             # CLI: download / segment / compare {models,sizes} / shadow / merge / diurnal / status / cleanup / tune / all
├── requirements.txt
└── README.md
```
