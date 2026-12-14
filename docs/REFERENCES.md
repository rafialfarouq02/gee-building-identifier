# Datasets, Open-Source Repositories, & Methodology References

This document lists the Google Earth Engine datasets, open-source repositories, and spectral index formulas used in `gee-building-identifier`.

---

## 1. Google Earth Engine Dataset Catalog

| Dataset | GEE Asset ID | Resolution | Purpose |
| :--- | :--- | :---: | :--- |
| **Google Open Buildings V3** | `GOOGLE/Research/open-buildings/v3/polygons` | ~0.5 m (vector) | Building footprint polygons with `confidence`, `area_in_meters`, and `full_plus_code`. Full coverage across Indonesia and the Global South. |
| **Google Open Buildings 2.5D Temporal V1** | `GOOGLE/Research/open-buildings-temporal/v1` | 0.5 m (annual 2016–2023) | Sentinel-2 derived `building_height` (m), `building_presence`, and `building_fractional_count`. |
| **Sentinel-2 SR Harmonized** | `COPERNICUS/S2_SR_HARMONIZED` | 10 m / 20 m | Surface reflectance bands (`B2, B3, B4, B8, B11, B12`) for spectral indices and supervised classification. |
| **Cloud Score+** | `GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED` | 10 m | Pixel-level cloud and cloud-shadow quality scores (`cs_cdf`), more reliable than `QA60` in humid tropical regions. |
| **Sentinel-1 SAR GRD** | `COPERNICUS/S1_GRD` | 10 m | Cloud-penetrating C-band radar backscatter (`VV`, `VH`) sensitive to urban double-bounce scattering. |
| **Google Dynamic World V1** | `GOOGLE/DYNAMICWORLD/V1` | 10 m | Near-real-time 9-class land cover probabilities (including `built`) per Sentinel-2 overpass. |
| **JRC GHSL P2023A** | `JRC/GHSL/P2023A/GHS_BUILT_S` | 10 m | Multi-epoch built-up surface area grids (1975–2030). |
| **ESA WorldCover 2021** | `ESA/WorldCover/v200/2021` | 10 m | Global 10 m land cover map (Class `50` = Built-up) used for automated non-building sampling. |
| **Microsoft Global ML Building Footprints** | `projects/sat-io/open-datasets/MSBuildings/...` | Vector | Alternative ML building footprint source hosted via the Awesome GEE Community Catalog. |

---

## 2. Related Open-Source Repositories

### A. Python GEE & Building Extraction
1. **[gee-community/geemap](https://github.com/gee-community/geemap)** — Python library for Earth Engine inspection, `ee_to_gdf` conversion, and Jupyter integration.
2. **[gee-community/awesome-gee-community-catalog](https://github.com/gee-community/awesome-gee-community-catalog)** — Community-maintained GEE dataset catalog (including Microsoft Building Footprints and administrative boundaries).
3. **[rhorom/ob_25d](https://github.com/rhorom/ob_25d)** — Python + GEE scripts to compute 100 m urban morphology metrics from Open Buildings 2.5D.
4. **[kunifujiwara/VoxCity](https://github.com/kunifujiwara/VoxCity)** — Builds 3D voxel city models from Open Buildings 2.5D via GEE for microclimate and solar simulations.
5. **[saiga143/google-2.5d-bulk-download](https://github.com/saiga143/google-2.5d-bulk-download)** — Utility to bulk-download Open Buildings 2.5D Cloud-Optimized GeoTIFFs directly.
6. **[Athithiyanmr/sentinel2_builtup_pipeline](https://github.com/Athithiyanmr/sentinel2_builtup_pipeline)** — Sentinel-2 built-up mapping pipeline using spectral indices and Random Forest.
7. **[opengeos/segment-geospatial](https://github.com/opengeos/segment-geospatial) (`samgeo`)** — Footprint segmentation on very-high-resolution aerial or UAV imagery using SAM.

### B. Downstream PostGIS, DuckDB, & WebGIS Tooling
1. **[OvertureMaps/overturemaps-py](https://github.com/OvertureMaps/overturemaps-py)** — Cloud-native GeoParquet access to Overture Buildings (merging Open Buildings, Microsoft, and OSM).
2. **[maplibre/martin](https://github.com/maplibre/martin)** — Rust Mapbox Vector Tile (`MVT`) server backed by PostGIS.
3. **[protomaps/PMTiles](https://github.com/protomaps/PMTiles)** — Single-file serverless vector tile archive format.
4. **[maplibre/maplibre-gl-js](https://github.com/maplibre/maplibre-gl-js)** — WebGL vector map renderer with 3D `fill-extrusion` support for building heights.

---

## 3. Spectral Indices & Coordinate Reference Systems

### Sentinel-2 Indices (`src/gee_building_identifier/indices.py`)
- **NDVI**: $(B8 - B4) / (B8 + B4)$
- **MNDWI**: $(B3 - B11) / (B3 + B11)$
- **NDBI**: $(B11 - B8) / (B11 + B8)$
- **SAVI** ($L = 0.5$): $1.5 \times (B8 - B4) / (B8 + B4 + 0.5)$
- **IBI** (*Index-based Built-up Index*, Xu 2008):
  $$\text{IBI} = \frac{\text{NDBI} - (\text{SAVI} + \text{MNDWI}) / 2}{\text{NDBI} + (\text{SAVI} + \text{MNDWI}) / 2}$$
- **BSI** (*Bare Soil Index*): $((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2))$

### CRS Guidelines
- **I/O, GeoJSON, & Web Tiles**: `EPSG:4326` (WGS 84) or `EPSG:3857` (Web Mercator).
- **Metric Area & Distance Calculations**: Local UTM zone auto-selected via `utm_epsg_from_lon_lat()` (e.g. `EPSG:32748` for West Java, `EPSG:32749` for East Java) or server-side `ee.Image.pixelArea()` / `geometry.area()`.
