# Referensi Dataset, Repositori Open Source, & Metodologi

Dokumen ini merangkum referensi tepercaya dari ekosistem **Google Earth Engine**, **GitHub open-source**, serta literatur penginderaan jauh yang menjadi landasan pengembangan `gee-building-identifier`.

---

## 1. Katalog Dataset Google Earth Engine (Terverifikasi)

| Dataset | GEE Asset ID | Resolusi | Kegunaan Utama |
| :--- | :--- | :---: | :--- |
| **Google Open Buildings V3** | `GOOGLE/Research/open-buildings/v3/polygons` | ~0.5 m (vektor) | Ekstraksi poligon tapak bangunan (*footprint*), skor `confidence`, `area_in_meters`, dan `full_plus_code`. Cakupan penuh di Indonesia. |
| **Google Open Buildings 2.5D Temporal V1** | `GOOGLE/Research/open-buildings-temporal/v1` | 0.5 m (raster tahunan 2016–2023) | Estimasi tinggi bangunan (`building_height` dalam meter), `building_presence`, dan `building_fractional_count` berbasis deret waktu Sentinel-2. |
| **Sentinel-2 SR Harmonized** | `COPERNICUS/S2_SR_HARMONIZED` | 10 m / 20 m | Citra optik multispektral permukaan (`B2, B3, B4, B8, B11, B12`) untuk indeks spektral bangunan & klasifikasi ML. |
| **Cloud Score+** | `GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED` | 10 m | Masking awan dan bayangan awan modern berbasis kualitas piksel (`cs_cdf`) yang lebih akurat di wilayah tropis Indonesia daripada `QA60`. |
| **Sentinel-1 SAR GRD** | `COPERNICUS/S1_GRD` | 10 m | Backscatter radar (`VV`, `VH`) yang tembus awan dan sensitif terhadap *double-bounce scattering* bangunan tinggi/padat. |
| **Google Dynamic World V1** | `GOOGLE/DYNAMICWORLD/V1` | 10 m | Probabilitas *near-real-time* tutupan lahan 9 kelas (termasuk kelas `built`) per lintasan Sentinel-2. |
| **JRC GHSL P2023A** | `JRC/GHSL/P2023A/GHS_BUILT_S` | 10 m | Data historis dan proyeksi luas permukaan terbangun multi-epoch (1975–2030). |
| **ESA WorldCover 2021** | `ESA/WorldCover/v200/2021` | 10 m | Peta tutupan lahan global resolusi 10 m (Kelas `50` = *Built-up*) untuk auto-sampling kelas non-bangunan. |
| **Microsoft Global ML Building Footprints** | `projects/sat-io/open-datasets/MSBuildings/...` | Vektor | Komparasi & konflasi poligon bangunan dari Microsoft (tersedia melalui *Awesome GEE Community Catalog*). |

---

## 2. Repositori GitHub & Open-Source Pilihan

### A. Ekosistem Python GEE & Ekstraksi Bangunan
1. **[gee-community/geemap](https://github.com/gee-community/geemap)** — Standar de-facto Python untuk eksplorasi interaktif GEE, konversi `ee_to_gdf`, dan visualisasi Jupyter/Folium.
2. **[gee-community/awesome-gee-community-catalog](https://github.com/gee-community/awesome-gee-community-catalog)** — Katalog dataset komunitas GEE (termasuk Microsoft Building Footprints, Overture, dan batas administrasi).
3. **[rhorom/ob_25d](https://github.com/rhorom/ob_25d)** — Skrip Python + GEE untuk mengolah Google Open Buildings 2.5D menjadi metrik morfologi kota (jumlah bangunan, volume, variasi tinggi, dan *temporal smoothing*).
4. **[kunifujiwara/VoxCity](https://github.com/kunifujiwara/VoxCity)** — Framework Python yang menarik data Open Buildings 2.5D dari GEE dan mengubahnya menjadi model kota voxel 3D untuk simulasi iklim mikro & bayangan.
5. **[saiga143/google-2.5d-bulk-download](https://github.com/saiga143/google-2.5d-bulk-download)** — Utilitas Python untuk mengunduh tile COG Open Buildings 2.5D secara massal tanpa terkena batas kuota export GEE.
6. **[Athithiyanmr/sentinel2_builtup_pipeline](https://github.com/Athithiyanmr/sentinel2_builtup_pipeline)** — Pipeline Python + GEE untuk deteksi area terbangun berbasis Sentinel-2, indeks spektral (`NDVI`, `NDBI`, `BSI`), dan Random Forest.
7. **[opengeos/segment-geospatial](https://github.com/opengeos/segment-geospatial) (`samgeo`)** — Ekstraksi tapak bangunan menggunakan *Segment Anything Model (SAM)* pada citra resolusi sangat tinggi (UAV/drone atau Maxar).

### B. Ekosistem Lanjutan: PostGIS, DuckDB, & WebGIS 3D
1. **[OvertureMaps/overturemaps-py](https://github.com/OvertureMaps/overturemaps-py)** — Akses GeoParquet bangunan global Overture Maps (menggabungkan Google Open Buildings + Microsoft + OpenStreetMap + atribut tinggi).
2. **[maplibre/martin](https://github.com/maplibre/martin)** — Server *Vector Tiles* (`MVT`) berbasis Rust yang membaca langsung tabel spasial **PostGIS** dengan performa sangat tinggi.
3. **[protomaps/PMTiles](https://github.com/protomaps/PMTiles)** — Format tile vektor arsip tunggal (*serverless*), cocok dipublikasikan di GitHub Pages / Cloudflare R2 / S3 tanpa server database aktif.
4. **[maplibre/maplibre-gl-js](https://github.com/maplibre/maplibre-gl-js)** — Library WebGIS modern untuk merender ratusan ribu poligon bangunan secara mulus termasuk mode ekstrusi 3D (`fill-extrusion`) menggunakan atribut tinggi bangunan.

---

## 3. Rumus Indeks Spektral & Panduan CRS

### Indeks Spektral Sentinel-2 yang Digunakan (`src/gee_building_identifier/indices.py`)
- **NDVI** (Vegetasi): $(B8 - B4) / (B8 + B4)$
- **MNDWI** (Air): $(B3 - B11) / (B3 + B11)$
- **NDBI** (Lahan Terbangun): $(B11 - B8) / (B11 + B8)$
- **SAVI** (Soil-Adjusted Vegetation, $L = 0.5$): $1.5 \times (B8 - B4) / (B8 + B4 + 0.5)$
- **IBI** (*Index-based Built-up Index*, Xu 2008 — memisahkan bangunan dari tanah terbuka):
  $$\text{IBI} = \frac{\text{NDBI} - (\text{SAVI} + \text{MNDWI}) / 2}{\text{NDBI} + (\text{SAVI} + \text{MNDWI}) / 2}$$
- **BSI** (*Bare Soil Index*): $((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2))$

### Panduan Sistem Koordinat (CRS)
- **I/O, GeoJSON, & WebGIS Tiles**: `EPSG:4326` (WGS 84) atau `EPSG:3857` (Web Mercator).
- **Perhitungan Luas & Jarak Akurat (Bandung & Jawa Barat)**: Gunakan proyeksi metrik lokal **UTM Zone 48S (`EPSG:32748`)** saat memproses lokal di GeoPandas/PostGIS, atau gunakan `ee.Image.pixelArea()` / `geometry.area()` di server GEE.
