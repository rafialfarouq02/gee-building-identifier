# Roadmap & Ide Pengembangan Proyek (`rafialfarouq02`)

Dokumen ini berisi rencana bertahap dan ide strategis untuk mengembangkan `gee-building-identifier` menjadi portofolio **GeoAI + PostGIS + 3D WebGIS** yang utuh di GitHub [`rafialfarouq02`](https://github.com/rafialfarouq02).

---

## Arsitektur Ekosistem End-to-End

```mermaid
flowchart LR
    GEE["Google Earth Engine\n(Open Buildings V3 + 2.5D + Sentinel-2/1)"] --> PY["Python Pipeline\n(gee-building-identifier)"]
    PY --> GPKG["GeoPackage / GeoParquet\n(CRS: EPSG:4326 & EPSG:32748)"]
    GPKG --> PG["PostGIS Database\n(GIST Index + ST_MakeValid + KDB/KLB)"]
    PG --> TILE["Martin MVT Server\natau Static PMTiles"]
    TILE --> WEB["MapLibre GL JS 3D WebGIS\n(Extrusi Tinggi Bangunan 2.5D)"]
```

---

## Tahapan Pengembangan (Phased Roadmap)

### Fase 1 — Fondasi Python & GEE Toolkit *(Selesai / Saat Ini)*
- Workspace Python 3.12 dengan `uv`, CLI (`gee-buildings`), modul GEE terstruktur, dan Jupyter Notebook.
- 3 metode identifikasi bangunan: Open Buildings V3 + 2.5D Height, Spectral Indices (IBI/NDBI), dan Random Forest (`smileRandomForest`) dengan Confusion Matrix & Kappa.

### Fase 2 — Analisis Morfologi Kota & KDB/KLB Otomatis
- **Ide Produk**: Tambahkan modul perhitungan otomatis **KDB (Koefisien Dasar Bangunan)** dan estimasi **KLB (Koefisien Lantai Bangunan)** per batas administrasi (Kelurahan/Kecamatan di Bandung atau wilayah studi lainnya).
- Menggabungkan `area_in_meters` dan `mean_height_m` (estimasi jumlah lantai $\approx \text{height} / 3.2\text{ m}$) untuk analisis kepadatan bangunan, deteksi permukiman padat/kumuh (*slum proxy*), atau pemodelan risiko banjir perkotaan.

### Fase 3 — Integrasi Spatial Database (PostGIS + SQL Analytics)
- **Ide Repo / Modul**: Buat skrip ETL (`ogr2ogr` / `geopandas` + `psycopg` / `SQLAlchemy`) untuk ingest output bangunan ke **PostgreSQL + PostGIS**.
- Implementasikan praktik terbaik PostGIS:
  - Normalisasi geometri (`ST_MakeValid`, konversi ke `MultiPolygon`).
  - Indexing spasial (`CREATE INDEX ... USING GIST (geom)`).
  - Query analitik spasial: *spatial join* bangunan dengan zona RTRW, radius fasilitas umum (isochrone/buffer), dan agregasi grid heksagonal (H3).

### Fase 4 — 3D WebGIS Viewer (MapLibre GL JS + FastAPI / Martin / PMTiles)
- **Ide Produk**: Bangun antarmuka WebGIS interaktif menggunakan **MapLibre GL JS** (`fill-extrusion`) yang menampilkan bangunan 3D berdasarkan data tinggi 2.5D dari GEE!
- **Opsi Ringan (Serverless)**: Konversi hasil bangunan ke format **PMTiles** dan deploy langsung ke **GitHub Pages** sebagai demo interaktif gratis di portofolio GitHub Anda.
- **Opsi Full-Stack**: Backend **FastAPI** + **PostGIS** + **Martin** (Rust MVT tile server) dengan fitur filter tinggi bangunan, statistik KDB real-time per bounding box, dan ekspor laporan.

### Fase 5 — Conflation Multi-Sumber & GeoAI Resolusi Tinggi
- **Multi-Source Building Conflation**: Gabungkan **Google Open Buildings V3**, **Microsoft Global ML Building Footprints**, **OpenStreetMap**, dan **Overture Maps** (via DuckDB GeoParquet) untuk mengisi area yang tidak terdeteksi oleh satu model saja.
- **Deteksi Perubahan Bangunan (*Building Change Detection*)**: Gunakan deret waktu `open-buildings-temporal/v1` (2016–2023) + Sentinel-1/2 terbaru (2024–2026) untuk mendeteksi pertumbuhan bangunan baru (*urban sprawl* di Bandung Raya / IKN / koridor industri).
- **GeoAI Citra Drone/UAV**: Integrasikan `segment-geospatial` (`samgeo`) sebagai modul opsional untuk mendigitalisasi atap bangunan dari citra drone resolusi sentimeter.

---

## Rekomendasi Branding Portofolio GitHub (`rafialfarouq02`)

Karena akun GitHub Anda saat ini belum memiliki repositori publik, langkah berikut akan langsung meningkatkan daya tarik profil Anda bagi rekruter maupun kolaborator riset:
1. **Profile README (`rafialfarouq02/rafialfarouq02`)**: Buat repo khusus bernama sama dengan username Anda untuk menampilkan bio Geomatics/GIS/Remote Sensing, tech stack (`Python`, `GEE`, `PostGIS`, `MapLibre`, `QGIS`), dan pinned projects.
2. **GitHub Actions CI**: Tambahkan workflow `.github/workflows/ci.yml` yang otomatis menjalankan `ruff check` dan `pytest` setiap kali ada `git push`.
3. **Visual Evidence di README**: Sertakan screenshot peta hasil identifikasi bangunan di Bandung dan diagram alur Mermaid agar pengunjung langsung paham nilai produk Anda dalam 10 detik pertama.
