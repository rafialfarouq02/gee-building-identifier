"""Cloud-native export of 16 static map images (4 methods x 4 views) without local data files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

import ee
import pandas as pd
import typer

from gee_building_identifier import (
    evaluate_mask_against_open_buildings,
    fetch_bandung_gov_housing_stats,
    fetch_bandung_kecamatan_boundaries,
    identify_buildings_from_footprints,
    identify_buildings_sar_optical_consensus,
    identify_builtup_from_spectral,
    init_earth_engine,
    shapely_to_ee_geometry,
    train_rf_building_classifier,
)
from gee_building_identifier.export import (
    fetch_esri_basemap,
    pad_bbox,
    render_ee_vector_figure,
    save_figure,
)

cli = typer.Typer()


@dataclass(frozen=True)
class MethodSpec:
    """Visual styling and naming configuration for each identification method."""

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
        dataset_label="Spectral IBI Vector Polygons (10 m, EPSG:32748)",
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


@cli.command()
def run(
    img_format: Annotated[
        str, typer.Option("--format", help="Output image format: jpg, png, or svg.")
    ] = "jpg",
    out_dir: Annotated[
        Path | None, typer.Option("--out-dir", help="Target output directory for maps.")
    ] = None,
) -> None:
    """Generate 16 static cartographic map images purely from cloud WFS/APIs and GEE."""
    fmt = img_format.lower().lstrip(".")
    if fmt not in {"jpg", "jpeg", "png", "svg"}:
        raise typer.BadParameter("Format must be jpg, png, or svg.")

    root = Path(__file__).resolve().parent.parent
    maps_root = out_dir or (root / "outputs" / "maps")

    init_earth_engine()
    print("Fetching Top 3 Bandung Kecamatan boundaries and DPKP stats from cloud...")
    top3_gdf = fetch_bandung_kecamatan_boundaries(top_n=3)
    gov_df = fetch_bandung_gov_housing_stats()
    top3_gdf["kecamatan_upper"] = top3_gdf["wadmkc"].str.upper().str.strip()
    study_gdf = top3_gdf.merge(gov_df, on="kecamatan_upper", how="left")

    overview_bbox = pad_bbox(tuple(study_gdf.total_bounds), pad_ratio=0.06)
    basemap_cache = {"overview": fetch_esri_basemap(overview_bbox, zoom=14)}

    kec_views: list[tuple[str, str, tuple[float, float, float, float], ee.Geometry, pd.Series]] = []
    for idx, row in study_gdf.iterrows():
        kec_name = str(row["wadmkc"])
        kec_bbox = pad_bbox(tuple(row.geometry.bounds), pad_ratio=0.08)
        basemap_cache[kec_name] = fetch_esri_basemap(kec_bbox, zoom=16)
        kec_ee = shapely_to_ee_geometry(row.geometry, source_crs="EPSG:4326", simplify_meters=5.0)
        file_slug = f"0{idx + 2}_zoom_{kec_name.lower()}.{fmt}"
        kec_views.append((kec_name, file_slug, kec_bbox, kec_ee, row))

    collections: dict[str, dict[str, ee.FeatureCollection]] = {m.key: {} for m in METHOD_SPECS}
    stats_lookup: dict[str, dict[str, dict]] = {m.key: {} for m in METHOD_SPECS}

    for kec_name, _, _, kec_ee, row in kec_views:
        print(f"Running GEE vector pipelines & stats for {kec_name}...")
        m1 = identify_buildings_from_footprints(
            aoi=kec_ee, min_confidence=0.70, min_area_m2=10.0, enrich_height=False
        )
        height_img = (
            ee.ImageCollection("GOOGLE/Research/open-buildings-temporal/v1")
            .filterBounds(kec_ee)
            .filterDate("2023-01-01", "2024-01-01")
            .select("building_height")
            .mosaic()
            .clip(kec_ee)
        )
        h_val = (
            height_img.selfMask()
            .reduceRegion(reducer=ee.Reducer.mean(), geometry=kec_ee, scale=4, maxPixels=1e9)
            .getInfo()
            .get("building_height")
        )
        m1_stats = dict(m1.stats)
        m1_stats["mean_height_m"] = round(float(h_val or 0.0), 2)

        m2 = identify_builtup_from_spectral(aoi=kec_ee, vectorize=True)
        acc_m2 = evaluate_mask_against_open_buildings(aoi=kec_ee, predicted_mask=m2.builtup_mask)

        m3 = train_rf_building_classifier(aoi=kec_ee, vectorize=True)
        acc_m3 = evaluate_mask_against_open_buildings(
            aoi=kec_ee, predicted_mask=m3.classified_image.eq(1)
        )

        m4 = identify_buildings_sar_optical_consensus(aoi=kec_ee)
        acc_m4 = evaluate_mask_against_open_buildings(aoi=kec_ee, predicted_mask=m4.consensus_mask)

        collections["m1"][kec_name] = m1.footprints
        collections["m2"][kec_name] = m2.builtup_vectors
        collections["m3"][kec_name] = m3.rf_vectors
        collections["m4"][kec_name] = m4.consensus_vectors

        gov_houses = int(row["gov_total_houses"])
        area_km2 = float(row["area_km2"])
        stats_lookup["m1"][kec_name] = {
            "count": int(m1_stats["building_count"]),
            "pct": float(m1_stats["building_coverage_ratio_pct"]),
            "gov": gov_houses,
            "area_km2": area_km2,
            "extra": f"\nMean Height    : {m1_stats['mean_height_m']:.2f} m",
        }
        for m_key, m_acc in (("m2", acc_m2), ("m3", acc_m3), ("m4", acc_m4)):
            oa_val = m_acc["overall_accuracy"]
            f1_val = m_acc["f1_score"]
            extra_str = f"\nOA / F1-Score  : {oa_val:.2f} / {f1_val:.2f}"
            stats_lookup[m_key][kec_name] = {
                "count": int(
                    m2.stats["vector_polygon_count"]
                    if m_key == "m2"
                    else m3.metrics["vector_polygon_count"]
                    if m_key == "m3"
                    else m4.stats["vector_polygon_count"]
                ),
                "pct": float(
                    m2.stats["vector_builtup_pct"]
                    if m_key == "m2"
                    else m3.metrics["vector_builtup_pct"]
                    if m_key == "m3"
                    else m4.stats["vector_builtup_pct"]
                ),
                "gov": gov_houses,
                "area_km2": area_km2,
                "extra": extra_str,
            }

    for spec in METHOD_SPECS:
        fcs = [collections[spec.key][k] for k, _, _, _, _ in kec_views]
        collections[spec.key]["overview"] = fcs[0].merge(fcs[1]).merge(fcs[2])

        m_dir = maps_root / spec.folder_name
        total_poly = sum(stats_lookup[spec.key][k]["count"] for k, _, _, _, _ in kec_views)
        mean_pct = sum(stats_lookup[spec.key][k]["pct"] for k, _, _, _, _ in kec_views) / 3.0
        total_gov = sum(stats_lookup[spec.key][k]["gov"] for k, _, _, _, _ in kec_views)
        ov_stats = (
            f"Top 3 Kecamatan Summary\n"
            f"Total Polygons : {total_poly:,}\n"
            f"Mean Coverage  : {mean_pct:.2f}%\n"
            f"Gov Houses 2021: {total_gov:,}"
        )

        ov_fig = render_ee_vector_figure(
            collection=collections[spec.key]["overview"],
            aoi=kec_views[0][3],
            title=f"{spec.title} — Overview: 3 Largest Bandung Kecamatan",
            layer_label=spec.dataset_label,
            stroke_hex=spec.stroke_hex,
            fill_hex=spec.fill_hex,
            stats_text=ov_stats,
            boundaries_gdf=study_gdf,
            highlight_name=None,
            view_bbox_wgs84=overview_bbox,
            basemap_cache=basemap_cache["overview"],
            dimensions=1800,
            stroke_width=1.3 if spec.key == "m1" else 1.8,
        )
        ov_path = save_figure(ov_fig, m_dir / f"01_overview_3_kecamatan.{fmt}")
        print(f"Saved {ov_path}")

        for kec_name, file_slug, kec_bbox, kec_ee, _ in kec_views:
            st = stats_lookup[spec.key][kec_name]
            k_stats = (
                f"Kecamatan {kec_name} ({st['area_km2']:.2f} km2)\n"
                f"Polygons       : {st['count']:,}\n"
                f"Built-up / KDB : {st['pct']:.2f}%\n"
                f"Gov Houses 2021: {st['gov']:,}"
                f"{st['extra']}"
            )
            k_fig = render_ee_vector_figure(
                collection=collections[spec.key][kec_name],
                aoi=kec_ee,
                title=f"{spec.title} — Zoom-In: Kecamatan {kec_name}",
                layer_label=spec.dataset_label,
                stroke_hex=spec.stroke_hex,
                fill_hex=spec.fill_hex,
                stats_text=k_stats,
                boundaries_gdf=study_gdf,
                highlight_name=kec_name,
                view_bbox_wgs84=kec_bbox,
                basemap_cache=basemap_cache[kec_name],
                dimensions=1600,
                stroke_width=1.4 if spec.key == "m1" else 2.0,
            )
            k_path = save_figure(k_fig, m_dir / file_slug)
            print(f"Saved {k_path}")


if __name__ == "__main__":
    cli()
