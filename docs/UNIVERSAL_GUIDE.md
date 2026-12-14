# Universal Step-by-Step User Guide (`gee-building-identifier`)

This guide explains how anyone can adapt the **Universal Python Pipeline** ([`scripts/run_universal_aoi.py`](../scripts/run_universal_aoi.py)) or the **Universal Notebook Template** ([`notebooks/03_universal_custom_aoi_template.ipynb`](../notebooks/03_universal_custom_aoi_template.ipynb)) to their **own city, district, or study area anywhere in the world**.

---

## Step 1: Prerequisites & Data Requirements

### 1. Software & GEE Authentication
- Python `3.12` managed via [`uv`](https://docs.astral.sh/uv/):
  ```bash
  uv sync --python 3.12
  ```
- A **Google Cloud Project ID** registered for Google Earth Engine (`EE_PROJECT_ID`):
  ```bash
  cp .env.example .env
  # Edit .env -> set EE_PROJECT_ID=your-gcp-project-id
  uv run earthengine authenticate
  uv run gee-buildings doctor
  ```

### 2. Required Input Data (Choose One AOI Option)
You only need **one** of the following to define your Area of Interest (AOI):
- **Option A — Custom Vector Boundary (`.shp`, `.geojson`, `.gpkg`):**
  - Any polygon boundary file (single region or multi-district file).
  - If using `.shp`, keep `.shp`, `.shx`, `.dbf`, and `.prj` in the same folder.
  - Any input CRS (WGS84, UTM, etc.) and 2D/3D polygons (`Polygon Z`) are automatically handled (`force_2d` + reprojection + automatic local UTM EPSG detection).
  - If your file has multiple districts/sub-regions, check the column name (e.g., `WADMKC`, `NAME_2`, `district`) to pass via `--name-field`.
- **Option B — WGS84 Bounding Box (`--bbox`):**
  - Four comma-separated decimal degrees: `west,south,east,north` (e.g., `112.7320,-7.2680,112.7520,-7.2480` for Surabaya Center).

### 3. Optional Government / Ground-Truth Count CSV (`--gov-csv`)
To benchmark GEE building counts against your local census/municipal registry, prepare a simple CSV with two required column headers:
```csv
region_name,gov_count
District_A,12450
District_B,18920
```
*(Matching on `region_name` is case-insensitive and whitespace-trimmed.)*

### 4. Dataset Coverage Notes
- **Method 1 (`Open Buildings V3` & `2.5D Temporal`):** Covers Africa, South Asia, **Southeast Asia (including all of Indonesia)**, Latin America, and the Caribbean. If you run in Europe/North America where Open Buildings V3 has 0 features, `run_universal_aoi.py` automatically skips Method 1/M3 Open Buildings training cleanly without crashing.
- **Methods 2 & 4 (`Sentinel-2`, `Sentinel-1`, `Dynamic World`):** **Global coverage** (`2016–present`).

---

## Step 2: Running the Universal Pipeline (CLI)

### Example A — Using Your Own Multi-District Shapefile + Reference CSV
```bash
uv run python scripts/run_universal_aoi.py \
  --vector path/to/my_districts.shp \
  --name-field WADMKC \
  --gov-csv path/to/gov_counts.csv \
  --start 2024-01-01 \
  --end 2024-12-31 \
  --format jpg \
  --export-vectors \
  --out-dir outputs/my_city_study
```

### Example B — Using a Quick WGS84 Bounding Box (e.g., Surabaya, Indonesia)
```bash
uv run python scripts/run_universal_aoi.py \
  --bbox "112.7320,-7.2680,112.7520,-7.2480" \
  --aoi-name Surabaya_Center \
  --format jpg \
  --out-dir outputs/surabaya_study
```

---

## Step 3: Running via Interactive Jupyter Notebook
1. Start Jupyter Lab:
   ```bash
   uv run jupyter lab notebooks/03_universal_custom_aoi_template.ipynb
   ```
2. Edit the **User Configuration** cell (`AOI_VECTOR_PATH` or `AOI_BBOX`, `START_DATE`, `END_DATE`).
3. Run all cells — inline JPEG vector maps and accuracy/comparison tables appear directly beneath each code cell.

---

## Step 4: Inspecting Final Outputs

Inside `--out-dir` (e.g. `outputs/my_city_study/`), you will receive:
1. **`stats_summary.csv`**: Area (`km²`), auto-detected local `utm_crs`, Method 1 polygon count, KDB (%), mean height (m), optional difference vs. government count (`m1_vs_gov_diff`, `m1_vs_gov_diff_pct`), and vectorized built-up block counts & coverage (%) for Methods 2, 3, and 4.
2. **`accuracy_metrics.csv`**: Quantitative accuracy (`overall_accuracy`, `kappa`, `precision`, `recall`, `f1_score`) comparing Methods 2, 3, and 4 against `Open Buildings V3`, plus Method 3's internal 70/30 holdout validation.
3. **`maps/`**: Publication-grade cartographic images (`.jpg` / `.png` / `.svg`) for each method (`01_overview.<fmt>` when multi-region + `02_zoom_<region>.<fmt>`, etc.) with Esri satellite imagery, North Arrow, metric scale bar, legend, and summary card.
4. **`vectors/`** *(when `--export-vectors` is enabled)*: Local GeoPackage (`.gpkg`) vector files ready for QGIS or PostGIS ingestion (`ogr2ogr`).

---

## Step 5: Troubleshooting Large Regions
- **Best AOI Size:** Interactive runs work fastest on regions under `~25 km²` per polygon. For entire provinces or large regencies (`> 100 km²`), split by district/kecamatan using `--name-field` or export via `export_footprints_to_drive()` in Google Drive.
- **Persistent Cloud Masking Issues:** Adjust `--start` / `--end` to cover a full 12-month window (`2024-01-01` to `2024-12-31`) or rely on **Method 4 (SAR + Optical Consensus)**.
