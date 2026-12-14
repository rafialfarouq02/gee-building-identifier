# `gee-building-identifier`

[![CI](https://github.com/rafialfarouq02/gee-building-identifier/actions/workflows/ci.yml/badge.svg)](https://github.com/rafialfarouq02/gee-building-identifier/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-D7FF64?logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A **cloud-native Google Earth Engine (GEE) Python toolkit** for vector-based building footprint and built-up cover identification, morphological analytics (KDB / height), accuracy benchmarking against official government housing registries, and static cartographic map rendering (`.jpg` / `.png` / `.svg`) — with zero local data file dependencies.

> **GEE Code Editor (JavaScript) Companion Repo:** [`rafialfarouq02/gee-building-identifier-js`](https://github.com/rafialfarouq02/gee-building-identifier-js)

---

## Architecture & Workflow

```mermaid
flowchart LR
    GEE["Google Earth Engine\n(Open Buildings V3/2.5D, S2 Cloud Score+, S1 SAR, Dynamic World)"] --> PY["Python Pipeline\n(gee-building-identifier)"]
    WFS["Cloud Gov APIs\n(Pemkot Bandung 1:5k WFS + DPKP Open Data)"] --> PY
    PY --> VEC["Vectorized Polygons\n(reduceToVectors, EPSG:32748)"]
    VEC --> IMG["Static Cartographic Maps (.jpg/.png/.svg)\n& Inline Jupyter Visuals"]
    VEC --> EXP["GeoPackage / GeoJSON / Drive Export\n(QGIS, PostGIS, WebGIS Ready)"]
```

---

## Four Identification Methods

| Method | Core GEE Datasets | Vector Output & Metrics | Best For |
| :--- | :--- | :--- | :--- |
| **1. Footprints + 2.5D Height** | `GOOGLE/Research/open-buildings/v3/polygons`<br>`GOOGLE/Research/open-buildings-temporal/v1` | Individual rooftop polygons, morphology tiers (`small`/`medium`/`large`), mean height (m), KDB (%) | Detailed building inventory, urban morphology, 3D WebGIS |
| **2. Spectral Indices (`IBI`)** | `COPERNICUS/S2_SR_HARMONIZED`<br>`GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED`<br>`GOOGLE/DYNAMICWORLD/V1` | Smoothed & vectorized built-up blocks (`reduceToVectors`, `EPSG:32748`) | Rapid periodic built-up monitoring & bare-soil separation |
| **3. Random Forest ML** | Sentinel-2 (+ optional Sentinel-1 SAR) + automated `Open Buildings V3` & `ESA WorldCover` labels | Validated building cover polygons + 70/30 Confusion Matrix (OA & Kappa) | Supervised building mapping calibrated to local urban texture |
| **4. Multi-Sensor Consensus** | `COPERNICUS/S1_GRD` (`VV` gated by `NDVI`) + Sentinel-2 `IBI` + Dynamic World V1 | Consensus building polygons + SAR structural density tiers | Cloud-prone tropical cities using radar + optical fusion |

---

## Visual Showcase (`gallery/`)

Browse all **16 cartographic maps** (4 methods × 4 views) and benchmark charts in [`gallery/`](gallery/README.md):

| Method 1: Gedebage (0.5 m Footprints) | Method 3: Cicendo (Random Forest Vectors) |
| :---: | :---: |
| ![Method 1 Gedebage](gallery/method_1_open_buildings/02_zoom_gedebage.jpg) | ![Method 3 Cicendo](gallery/method_3_random_forest/04_zoom_cicendo.jpg) |

![Bandung Top 3 Comparison](gallery/bandung_top3_comparison.png)

### Benchmark Summary: Top 3 Largest Bandung Kecamatan (1:5k WFS, `EPSG:32748`)
Evaluated against official **DPKP Kota Bandung** housing statistics (2021) and 10 m pixel-level `Open Buildings V3` reference:

| Kecamatan | Area (km²) | Gov Houses (2021) | M1 OpenBldg Polygons | KDB (%) | Mean Height (m) | M3 RF Holdout OA / Kappa | M3 F1 (vs OpenBldg) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Gedebage** | 9.74 | 8,583 | 15,051 (+75.36%) | 17.61% | 5.42 m | 0.8936 / 0.7869 | 0.5730 |
| **Cidadap** | 7.68 | 16,929 | 13,428 (-20.68%) | 19.62% | 6.48 m | 0.9286 / 0.8571 | 0.5455 |
| **Cicendo** | 7.57 | 25,884 | 20,454 (-20.98%) | 36.33% | 6.87 m | 0.9580 / 0.9152 | 0.6305 |

---

## Project Structure

```text
gee-building-identifier/
├── .github/workflows/ci.yml   # Automated Ruff lint + Pytest CI
├── src/gee_building_identifier/
│   ├── auth.py                # Safe .env-based Earth Engine initialization
│   ├── bandung.py             # Cloud-native Pemkot WFS & DPKP Open Data loaders
│   ├── config.py              # Verified GEE asset IDs, AOI presets, 2D geometry helpers
│   ├── datasets.py            # Open Buildings, S2 Cloud Score+, S1 SAR, DW, GHSL loaders
│   ├── indices.py             # NDVI, MNDWI, NDBI, SAVI, IBI, BSI spectral indices
│   ├── detector.py            # 4 building identification methods, vectorization, & accuracy
│   ├── export.py              # Static cartographic maps (.jpg/.png/.svg), inline plots, GPKG/Drive
│   └── cli.py                 # `gee-buildings` CLI
├── notebooks/
│   ├── 01_gee_building_identification_quickstart.ipynb
│   └── 02_bandung_top3_kecamatan_vector_analysis.ipynb
├── scripts/
│   ├── check_gee_env.py
│   ├── export_vector_maps.py  # Generates all 16 cartographic maps cloud-natively
│   └── fetch_bandung_data.py  # Optional local SHP/CSV exporter for QGIS
├── gallery/                   # Tracked visual gallery of all 16 vector maps & charts
├── docs/                      # GEE datasets & open-source references
└── tests/                     # Pytest unit test suite
```

---

## Quickstart (`uv` + Python 3.12)

> **Want to run this on your own city/district/Shapefile?** Follow the **[Universal Step-by-Step Guide](docs/UNIVERSAL_GUIDE.md)** using [`scripts/run_universal_aoi.py`](scripts/run_universal_aoi.py) or [`notebooks/03_universal_custom_aoi_template.ipynb`](notebooks/03_universal_custom_aoi_template.ipynb).

### 1. Install Dependencies
```bash
git clone https://github.com/rafialfarouq02/gee-building-identifier.git
cd gee-building-identifier
uv sync --python 3.12
```

### 2. Configure Earth Engine Credentials
```bash
cp .env.example .env
# Edit .env and set EE_PROJECT_ID=<your-gcp-project-id>
uv run earthengine authenticate
uv run gee-buildings doctor
```

### 3. Run via CLI
```bash
uv run gee-buildings presets
uv run gee-buildings footprints --preset bandung_center --map-out outputs/bandung_footprints.jpg
uv run gee-buildings spectral --preset bandung_center --map-out outputs/bandung_spectral.jpg
uv run gee-buildings classify --preset bandung_center --trees 100 --map-out outputs/bandung_rf.jpg
uv run gee-buildings consensus --preset bandung_center --map-out outputs/bandung_consensus.jpg
```

Generate all 16 Bandung study maps (`.jpg` / `.png` / `.svg`) without local data files:
```bash
uv run python scripts/export_vector_maps.py --format jpg
```

### 4. Run Notebooks Locally
```bash
uv run jupyter lab notebooks/02_bandung_top3_kecamatan_vector_analysis.ipynb
```

---

## Documentation
- [Universal Custom AOI Step-by-Step Guide](docs/UNIVERSAL_GUIDE.md)
- [GEE Datasets & Open-Source References](docs/REFERENCES.md)
