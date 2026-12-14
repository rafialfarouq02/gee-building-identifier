"""Cloud-native acquisition of Kota Bandung administrative boundaries and housing statistics."""

from __future__ import annotations

import io

import geopandas as gpd
import httpx
import pandas as pd

BANDUNG_WFS_URL = (
    "https://geodata.bandung.go.id/geoserver/ows"
    "?service=WFS&version=1.0.0&request=GetFeature"
    "&typeName=geonode:administrasi_ar_5k&outputFormat=application/json"
)
BANDUNG_HOUSING_API_BASE = (
    "https://opendata.bandung.go.id/api/bigdata/"
    "dinas_perumahan_dan_kawasan_permukiman"
)


def fetch_bandung_kecamatan_boundaries(top_n: int | None = 3) -> gpd.GeoDataFrame:
    """Fetch official 1:5,000 Kota Bandung boundaries from Pemkot WFS directly in memory.

    Dissolves 151 kelurahan polygons into 30 kecamatan, computes exact metric area in
    ``EPSG:32748`` (UTM Zone 48S), and sorts descending by area.
    """
    resp = httpx.get(BANDUNG_WFS_URL, timeout=45)
    resp.raise_for_status()
    kel_gdf = gpd.read_file(io.BytesIO(resp.content))
    if kel_gdf.crs is None:
        kel_gdf = kel_gdf.set_crs("EPSG:4326")

    kec_gdf = kel_gdf.dissolve(by="wadmkc", as_index=False)[["wadmkc", "wadmkk", "geometry"]]
    kec_utm = kec_gdf.to_crs("EPSG:32748")
    kec_gdf["area_km2"] = (kec_utm.geometry.area / 1e6).round(4)
    kec_gdf["area_m2"] = kec_utm.geometry.area.round(2)
    kec_gdf = kec_gdf.sort_values("area_km2", ascending=False).reset_index(drop=True)
    kec_gdf["area_rank"] = kec_gdf.index + 1

    if top_n is not None:
        return kec_gdf.head(top_n).copy().reset_index(drop=True)
    return kec_gdf


def _fetch_paginated_bandung_api(table: str) -> list[dict]:
    """Fetch all paginated rows from an Open Data Kota Bandung BigData table."""
    rows: list[dict] = []
    page = 1
    while page <= 20:
        url = f"{BANDUNG_HOUSING_API_BASE}/{table}?limit=100&page={page}"
        resp = httpx.get(url, timeout=20)
        resp.raise_for_status()
        payload = resp.json()
        batch = payload.get("data", [])
        if not batch:
            break
        rows.extend(batch)
        pagination = payload.get("pagination") or {}
        if not pagination.get("has_next") and len(batch) < 100:
            break
        page += 1
    return rows


def fetch_bandung_gov_housing_stats() -> pd.DataFrame:
    """Fetch official DPKP Kota Bandung housing counts per kecamatan directly from cloud API."""
    rumah_rows = _fetch_paginated_bandung_api("jumlah_rumah_di_kota_bandung_2")
    layak_rows = _fetch_paginated_bandung_api("jumlah_rumah_layak_huni_di_kota_bandung_2")

    df_rumah = pd.DataFrame(rumah_rows)
    df_layak = pd.DataFrame(layak_rows)

    latest_rumah_yr = df_rumah["tahun"].max()
    rumah_agg = (
        df_rumah[df_rumah["tahun"] == latest_rumah_yr]
        .groupby("bps_nama_kecamatan", as_index=False)["jumlah_rumah"]
        .sum()
        .rename(
            columns={
                "bps_nama_kecamatan": "kecamatan_upper",
                "jumlah_rumah": "gov_total_houses",
            }
        )
    )
    rumah_agg["gov_houses_year"] = latest_rumah_yr

    latest_layak_yr = df_layak["tahun"].max()
    layak_agg = (
        df_layak[df_layak["tahun"] == latest_layak_yr]
        .groupby("bps_nama_kecamatan", as_index=False)["jumlah_rumah_layak_huni"]
        .sum()
        .rename(
            columns={
                "bps_nama_kecamatan": "kecamatan_upper",
                "jumlah_rumah_layak_huni": "gov_livable_houses",
            }
        )
    )
    layak_agg["gov_livable_year"] = latest_layak_yr

    return rumah_agg.merge(layak_agg, on="kecamatan_upper", how="outer")
