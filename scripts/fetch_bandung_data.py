"""Optional script to save official Kota Bandung WFS boundaries and DPKP stats locally."""

from __future__ import annotations

from pathlib import Path

from gee_building_identifier.bandung import (
    fetch_bandung_gov_housing_stats,
    fetch_bandung_kecamatan_boundaries,
)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_dir = root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    kec_gdf = fetch_bandung_kecamatan_boundaries(top_n=None)
    kec_gdf.to_file(data_dir / "bandung_all_kecamatan.geojson", driver="GeoJSON")
    kec_gdf.to_file(data_dir / "bandung_all_kecamatan.shp", driver="ESRI Shapefile")

    top3_gdf = kec_gdf.head(3).copy()
    top3_gdf.to_file(data_dir / "bandung_top3_kecamatan.geojson", driver="GeoJSON")
    top3_gdf.to_file(data_dir / "bandung_top3_kecamatan.shp", driver="ESRI Shapefile")

    gov_df = fetch_bandung_gov_housing_stats()
    merged = kec_gdf[["area_rank", "wadmkc", "area_km2", "area_m2"]].copy()
    merged["kecamatan_upper"] = merged["wadmkc"].str.upper().str.strip()
    merged = merged.merge(gov_df, on="kecamatan_upper", how="left")
    merged.to_csv(data_dir / "bandung_gov_housing_stats.csv", index=False)

    print("Saved optional local copies into data/:")
    print(
        merged.head(3)[["wadmkc", "area_km2", "gov_total_houses", "gov_houses_year"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()
