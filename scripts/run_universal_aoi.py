"""Universal region-agnostic GEE building identification script for any custom AOI.

Supports any custom Shapefile (.shp), GeoJSON (.geojson), GeoPackage (.gpkg),
or WGS84 bounding box worldwide with automatic local UTM EPSG selection.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import ee
import geopandas as gpd
import pandas as pd
import typer
from shapely.geometry import box

from gee_building_identifier import (
    evaluate_mask_against_open_buildings,
    identify_buildings_from_footprints,
    identify_buildings_sar_optical_consensus,
    identify_builtup_from_spectral,
    init_earth_engine,
    render_ee_vector_figure,
    save_figure,
    shapely_to_ee_geometry,
    train_rf_building_classifier,
    utm_epsg_from_lon_lat,
)
from gee_building_identifier.export import (
    download_footprints_local,
    fetch_esri_basemap,
    pad_bbox,
)

cli = typer.Typer(
    help="Universal GEE building cover & vector identification runner for any custom region."
)


@dataclass(frozen=True)
class MethodSpec:
    """Visual styling metadata for cartographic output rendering."""

    key: str
    folder_name: str
    title: str
    dataset_label: str
    stroke_hex: str
    fill_hex: str


METHOD_SPECS: list[MethodSpec] = [
    MethodSpec(
        key="m1",
        folder_name="method_1_open_buildings",
        title="Method 1: Google Open Buildings V3 (0.5 m Vector Footprints)",
        dataset_label="Open Buildings V3 Polygons (conf >= 0.70)",
        stroke_hex="00E5FF",
        fill_hex="00E5FF55",
    ),
    MethodSpec(
        key="m2",
        folder_name="method_2_spectral_ibi",
        title="Method 2: Sentinel-2 Spectral Built-up (IBI Vector Blocks)",
        dataset_label="Spectral IBI Vector Polygons (10 m)",
        stroke_hex="F97316",
        fill_hex="F9731655",
    ),
    MethodSpec(
        key="m3",
        folder_name="method_3_random_forest",
        title="Method 3: Supervised Random Forest (Building Cover Vector Blocks)",
        dataset_label="Random Forest Vector Polygons (100 trees, 10 m)",
        stroke_hex="EF4444",
        fill_hex="EF444455",
    ),
    MethodSpec(
        key="m4",
        folder_name="method_4_sar_optical_consensus",
        title="Method 4: SAR + Optical + Dynamic World Consensus (Vector Blocks)",
        dataset_label="Multi-Sensor Consensus Polygons (S1 + S2 + DW)",
        stroke_hex="A855F7",
        fill_hex="A855F755",
    ),
]


def _load_custom_aoi_gdf(
    vector_path: Path | None,
    bbox_str: str | None,
    aoi_name: str,
    name_field: str | None,
) -> tuple[gpd.GeoDataFrame, str]:
    """Load user-supplied vector boundaries or WGS84 bbox into a standardized GeoDataFrame."""
    if vector_path is not None:
        if not vector_path.exists():
            raise typer.BadParameter(f"Vector file not found: {vector_path}")
        gdf = gpd.read_file(vector_path)
        if gdf.empty:
            raise typer.BadParameter(f"Vector file contains zero features: {vector_path}")
        if gdf.crs is None:
            gdf = gdf.set_crs("EPSG:4326")
        else:
            gdf = gdf.to_crs("EPSG:4326")

        label_col = name_field if (name_field and name_field in gdf.columns) else "region_name"
        if label_col == "region_name" and "region_name" not in gdf.columns:
            gdf["region_name"] = [f"{aoi_name}_{i + 1}" for i in range(len(gdf))]
        elif label_col != "region_name":
            gdf["region_name"] = gdf[label_col].astype(str)

        gdf = gdf.dissolve(by="region_name", as_index=False)[["region_name", "geometry"]]
    elif bbox_str is not None:
        parts = [float(p.strip()) for p in bbox_str.split(",")]
        if len(parts) != 4:
            raise typer.BadParameter("--bbox must be formatted as 'west,south,east,north'")
        west, south, east, north = parts
        if not (-180.0 <= west < east <= 180.0 and -90.0 <= south < north <= 90.0):
            raise typer.BadParameter(f"Invalid WGS84 bbox coordinates: {parts}")
        gdf = gpd.GeoDataFrame(
            {"region_name": [aoi_name], "geometry": [box(west, south, east, north)]},
            crs="EPSG:4326",
        )
    else:
        raise typer.BadParameter("Provide either --vector (.shp/.geojson/.gpkg) or --bbox.")

    areas_km2: list[float] = []
    utm_codes: list[str] = []
    for geom in gdf.geometry:
        centroid = geom.centroid
        utm_crs = utm_epsg_from_lon_lat(centroid.x, centroid.y)
        area_m2 = gpd.GeoSeries([geom], crs="EPSG:4326").to_crs(utm_crs).area.iloc[0]
        areas_km2.append(round(float(area_m2) / 1e6, 4))
        utm_codes.append(utm_crs)

    gdf["area_km2"] = areas_km2
    gdf["utm_crs"] = utm_codes
    return gdf.sort_values("area_km2", ascending=False).reset_index(drop=True), "region_name"


@cli.command()
def run(
    vector: Annotated[
        Path | None,
        typer.Option("--vector", help="Path to custom AOI file (.shp, .geojson, or .gpkg)."),
    ] = None,
    bbox: Annotated[
        str | None,
        typer.Option("--bbox", help="Custom WGS84 bounding box: 'west,south,east,north'."),
    ] = None,
    aoi_name: Annotated[
        str, typer.Option("--aoi-name", help="Display name when using --bbox or single AOI.")
    ] = "Custom_Region",
    name_field: Annotated[
        str | None,
        typer.Option("--name-field", help="Column name in vector file identifying sub-regions."),
    ] = None,
    gov_csv: Annotated[
        Path | None,
        typer.Option("--gov-csv", help="Optional CSV with columns 'region_name,gov_count'."),
    ] = None,
    start_date: Annotated[
        str, typer.Option("--start", help="Satellite composite start date (YYYY-MM-DD).")
    ] = "2024-01-01",
    end_date: Annotated[
        str, typer.Option("--end", help="Satellite composite end date (YYYY-MM-DD).")
    ] = "2024-12-31",
    temporal_year: Annotated[
        int, typer.Option("--temporal-year", help="Open Buildings 2.5D year (2016-2023).")
    ] = 2023,
    img_format: Annotated[
        str, typer.Option("--format", help="Output map image format: jpg, png, or svg.")
    ] = "jpg",
    export_vectors: Annotated[
        bool,
        typer.Option(
            "--export-vectors", help="Save GeoPackage vectors locally when <= 5000 items."
        ),
    ] = False,
    out_dir: Annotated[
        Path, typer.Option("--out-dir", help="Output directory for CSV stats and map images.")
    ] = Path("outputs/universal_run"),
    project: Annotated[
        str | None, typer.Option("--project", help="Optional Google Cloud Project ID for GEE.")
    ] = None,
) -> None:
    """Run all 4 GEE building vectorization methods on any custom region and export maps + CSVs."""
    fmt = img_format.lower().lstrip(".")
    if fmt not in {"jpg", "jpeg", "png", "svg"}:
        raise typer.BadParameter("Format must be jpg, png, or svg.")

    init_earth_engine(project_id=project)
    aoi_gdf, label_col = _load_custom_aoi_gdf(vector, bbox, aoi_name, name_field)

    if gov_csv is not None:
        if not gov_csv.exists():
            raise typer.BadParameter(f"Reference CSV not found: {gov_csv}")
        ref_df = pd.read_csv(gov_csv)
        if not {"region_name", "gov_count"}.issubset(set(ref_df.columns)):
            raise typer.BadParameter("--gov-csv must contain columns: region_name, gov_count")
        aoi_gdf["region_key"] = aoi_gdf["region_name"].str.strip().str.lower()
        ref_df["region_key"] = ref_df["region_name"].astype(str).str.strip().str.lower()
        aoi_gdf = aoi_gdf.merge(ref_df[["region_key", "gov_count"]], on="region_key", how="left")
    else:
        aoi_gdf["gov_count"] = None

    out_dir.mkdir(parents=True, exist_ok=True)
    maps_dir = out_dir / "maps"

    overview_bbox = pad_bbox(tuple(aoi_gdf.total_bounds), pad_ratio=0.06)
    basemap_cache = {"overview": fetch_esri_basemap(overview_bbox, zoom=14)}

    subregions: list[
        tuple[str, str, tuple[float, float, float, float], ee.Geometry, pd.Series]
    ] = []
    for idx, row in aoi_gdf.iterrows():
        rname = str(row["region_name"])
        rbbox = pad_bbox(tuple(row.geometry.bounds), pad_ratio=0.08)
        basemap_cache[rname] = fetch_esri_basemap(rbbox, zoom=16)
        ee_geom = shapely_to_ee_geometry(row.geometry, source_crs="EPSG:4326", simplify_meters=5.0)
        safe_slug = "".join(c if c.isalnum() else "_" for c in rname.lower()).strip("_")
        subregions.append((rname, f"{idx + 2:02d}_zoom_{safe_slug}.{fmt}", rbbox, ee_geom, row))

    collections: dict[str, dict[str, ee.FeatureCollection]] = {m.key: {} for m in METHOD_SPECS}
    stats_rows: list[dict] = []
    acc_rows: list[dict] = []

    for rname, _, _, ee_geom, row in subregions:
        utm_crs = str(row["utm_crs"])
        print(f"Processing '{rname}' ({row['area_km2']:.2f} km2, UTM={utm_crs})...")

        m1 = identify_buildings_from_footprints(
            aoi=ee_geom, min_confidence=0.70, min_area_m2=10.0, enrich_height=False
        )
        has_open_buildings = int(m1.stats.get("building_count") or 0) > 0

        mean_height_m: float | None = None
        if has_open_buildings:
            h_img = (
                ee.ImageCollection("GOOGLE/Research/open-buildings-temporal/v1")
                .filterBounds(ee_geom)
                .filterDate(f"{temporal_year}-01-01", f"{temporal_year + 1}-01-01")
                .select("building_height")
                .mosaic()
                .clip(ee_geom)
            )
            h_dict = (
                h_img.selfMask()
                .reduceRegion(reducer=ee.Reducer.mean(), geometry=ee_geom, scale=4, maxPixels=1e9)
                .getInfo()
            )
            if h_dict.get("building_height") is not None:
                mean_height_m = round(float(h_dict["building_height"]), 2)

        m2 = identify_builtup_from_spectral(
            aoi=ee_geom, start_date=start_date, end_date=end_date, vectorize=True, crs=utm_crs
        )
        m4 = identify_buildings_sar_optical_consensus(
            aoi=ee_geom, start_date=start_date, end_date=end_date, crs=utm_crs
        )

        if has_open_buildings:
            m3 = train_rf_building_classifier(
                aoi=ee_geom, start_date=start_date, end_date=end_date, vectorize=True, crs=utm_crs
            )
            acc_m2 = evaluate_mask_against_open_buildings(
                aoi=ee_geom, predicted_mask=m2.builtup_mask
            )
            acc_m3 = evaluate_mask_against_open_buildings(
                aoi=ee_geom, predicted_mask=m3.classified_image.eq(1)
            )
            acc_m4 = evaluate_mask_against_open_buildings(
                aoi=ee_geom, predicted_mask=m4.consensus_mask
            )
            acc_rows.extend(
                [
                    {
                        "region_name": rname,
                        "method": "M2: Spectral IBI",
                        "holdout_oa": None,
                        "holdout_kappa": None,
                        **acc_m2,
                    },
                    {
                        "region_name": rname,
                        "method": "M3: Random Forest",
                        "holdout_oa": m3.metrics["overall_accuracy"],
                        "holdout_kappa": m3.metrics["kappa"],
                        **acc_m3,
                    },
                    {
                        "region_name": rname,
                        "method": "M4: SAR+Opt Consensus",
                        "holdout_oa": None,
                        "holdout_kappa": None,
                        **acc_m4,
                    },
                ]
            )
            m3_fc = m3.rf_vectors
            m3_count = int(m3.metrics["vector_polygon_count"])
            m3_pct = float(m3.metrics["vector_builtup_pct"])
            m3_oa = float(m3.metrics["overall_accuracy"])
        else:
            print(
                f"  Note: Open Buildings V3 has 0 polygons in '{rname}' "
                "(outside Global South coverage). Skipping M1/M3 Open Buildings training."
            )
            m3_fc = ee.FeatureCollection([])
            m3_count, m3_pct, m3_oa = 0, 0.0, 0.0

        collections["m1"][rname] = m1.footprints
        collections["m2"][rname] = m2.builtup_vectors
        collections["m3"][rname] = m3_fc
        collections["m4"][rname] = m4.consensus_vectors

        gov_val = None if pd.isna(row["gov_count"]) else int(row["gov_count"])
        m1_count = int(m1.stats.get("building_count") or 0)
        diff = (m1_count - gov_val) if gov_val is not None else None
        diff_pct = round((diff / gov_val) * 100.0, 2) if (diff is not None and gov_val) else None

        stats_rows.append(
            {
                "region_name": rname,
                "area_km2": float(row["area_km2"]),
                "utm_crs": utm_crs,
                "gov_reference_count": gov_val,
                "m1_open_buildings_count": m1_count,
                "m1_vs_gov_diff": diff,
                "m1_vs_gov_diff_pct": diff_pct,
                "m1_kdb_pct": m1.stats.get("building_coverage_ratio_pct"),
                "m1_mean_height_m": mean_height_m,
                "m2_ibi_block_polygons": int(m2.stats["vector_polygon_count"]),
                "m2_builtup_pct": float(m2.stats["vector_builtup_pct"]),
                "m3_rf_block_polygons": m3_count,
                "m3_builtup_pct": m3_pct,
                "m3_holdout_oa": m3_oa,
                "m4_sar_block_polygons": int(m4.stats["vector_polygon_count"]),
                "m4_builtup_pct": float(m4.stats["vector_builtup_pct"]),
            }
        )

        if export_vectors:
            vec_dir = out_dir / "vectors"
            for m_label, fc in (
                ("m2_spectral", m2.builtup_vectors),
                ("m3_rf", m3_fc),
                ("m4_consensus", m4.consensus_vectors),
            ):
                safe_r = "".join(c if c.isalnum() else "_" for c in rname.lower()).strip("_")
                try:
                    download_footprints_local(fc, vec_dir / f"{safe_r}_{m_label}.gpkg")
                except Exception as exc:
                    print(f"  Vector export skipped for {rname} {m_label}: {exc}")

    df_stats = pd.DataFrame(stats_rows)
    df_stats.to_csv(out_dir / "stats_summary.csv", index=False)
    if acc_rows:
        pd.DataFrame(acc_rows).to_csv(out_dir / "accuracy_metrics.csv", index=False)

    # Render cartographic maps for each method
    for spec in METHOD_SPECS:
        fcs = [collections[spec.key][r] for r, _, _, _, _ in subregions]
        merged = fcs[0]
        for fc in fcs[1:]:
            merged = merged.merge(fc)

        m_dir = maps_dir / spec.folder_name
        if len(subregions) > 1:
            ov_fig = render_ee_vector_figure(
                collection=merged,
                aoi=subregions[0][3],
                title=f"{spec.title} — Overview ({len(subregions)} Regions)",
                layer_label=spec.dataset_label,
                stroke_hex=spec.stroke_hex,
                fill_hex=spec.fill_hex,
                boundaries_gdf=aoi_gdf,
                label_field=label_col,
                view_bbox_wgs84=overview_bbox,
                basemap_cache=basemap_cache["overview"],
                dimensions=1800,
                stroke_width=1.4 if spec.key == "m1" else 1.8,
            )
            save_figure(ov_fig, m_dir / f"01_overview.{fmt}")

        for rname, slug, rbbox, ee_geom, _ in subregions:
            srow = df_stats[df_stats["region_name"] == rname].iloc[0]
            if spec.key == "m1":
                stat_txt = (
                    f"{rname} ({srow['area_km2']:.2f} km2)\n"
                    f"Polygons: {int(srow['m1_open_buildings_count']):,}\n"
                    f"KDB     : {srow['m1_kdb_pct']}%"
                )
            elif spec.key == "m2":
                stat_txt = (
                    f"{rname} ({srow['area_km2']:.2f} km2)\n"
                    f"Blocks  : {int(srow['m2_ibi_block_polygons']):,}\n"
                    f"Built-up: {srow['m2_builtup_pct']:.2f}%"
                )
            elif spec.key == "m3":
                stat_txt = (
                    f"{rname} ({srow['area_km2']:.2f} km2)\n"
                    f"Blocks  : {int(srow['m3_rf_block_polygons']):,}\n"
                    f"Built-up: {srow['m3_builtup_pct']:.2f}%"
                )
            else:
                stat_txt = (
                    f"{rname} ({srow['area_km2']:.2f} km2)\n"
                    f"Blocks  : {int(srow['m4_sar_block_polygons']):,}\n"
                    f"Built-up: {srow['m4_builtup_pct']:.2f}%"
                )

            fig = render_ee_vector_figure(
                collection=collections[spec.key][rname],
                aoi=ee_geom,
                title=f"{spec.title} — {rname}",
                layer_label=spec.dataset_label,
                stroke_hex=spec.stroke_hex,
                fill_hex=spec.fill_hex,
                stats_text=stat_txt,
                boundaries_gdf=aoi_gdf,
                label_field=label_col,
                highlight_name=rname,
                view_bbox_wgs84=rbbox,
                basemap_cache=basemap_cache[rname],
                dimensions=1600,
                stroke_width=1.4 if spec.key == "m1" else 2.0,
            )
            out_img = save_figure(fig, m_dir / slug)
            print(f"Saved {out_img}")

    print(f"\nDone! Statistics saved to {out_dir / 'stats_summary.csv'}")


if __name__ == "__main__":
    cli()
