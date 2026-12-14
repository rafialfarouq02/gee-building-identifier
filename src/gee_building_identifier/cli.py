"""Command-line interface for GEE Building Identifier."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from . import __version__
from .auth import check_credentials_file, init_earth_engine, resolve_project_id
from .config import AOI_PRESETS, build_aoi_geometry
from .detector import (
    identify_buildings_from_footprints,
    identify_buildings_sar_optical_consensus,
    identify_builtup_from_spectral,
    train_rf_building_classifier,
)
from .export import (
    download_footprints_local,
    export_footprints_to_drive,
    render_ee_vector_figure,
    save_figure,
)

app = typer.Typer(
    name="gee-buildings",
    help="Google Earth Engine Python toolkit untuk identifikasi bangunan & tutupan terbangun.",
    no_args_is_help=True,
)
console = Console()


def _parse_bbox(bbox_str: str | None) -> list[float] | None:
    if not bbox_str:
        return None
    parts = [float(p.strip()) for p in bbox_str.split(",")]
    if len(parts) != 4:
        raise typer.BadParameter("Format --bbox harus 'west,south,east,north'")
    return parts


@app.command()
def doctor(
    project: Annotated[
        str | None, typer.Option("--project", help="GCP Project ID untuk GEE.")
    ] = None,
) -> None:
    """Periksa kesiapan environment Python, paket geospasial, dan autentikasi GEE."""
    table = Table(title=f"GEE Building Identifier Diagnostics (v{__version__})")
    table.add_column("Komponen", style="cyan")
    table.add_column("Status", style="green")
    table.add_column("Catatan", style="white")

    table.add_row("Python", sys.version.split()[0], sys.executable)

    for pkg in ("ee", "geemap", "geopandas", "shapely", "matplotlib", "PIL", "httpx"):
        try:
            mod = importlib.import_module(pkg)
            ver = getattr(mod, "__version__", "installed")
            table.add_row(f"Package: {pkg}", "OK", str(ver))
        except Exception as exc:
            table.add_row(f"Package: {pkg}", "[red]MISSING[/red]", str(exc))

    has_creds = check_credentials_file()
    table.add_row(
        "GEE Credentials",
        "FOUND" if has_creds else "[yellow]MISSING[/yellow]",
        "~/.config/earthengine/credentials",
    )

    resolved_project = resolve_project_id(project)
    table.add_row(
        "EE_PROJECT_ID",
        resolved_project or "[yellow]UNSET[/yellow]",
        "Set di file .env atau --project" if not resolved_project else "Siap digunakan",
    )

    try:
        init_earth_engine(project_id=project)
        import ee

        ping = ee.Number(1).add(1).getInfo()
        table.add_row("GEE Live Ping", "CONNECTED", f"ee.Number(1)+1 = {ping}")
    except Exception as exc:
        table.add_row("GEE Live Ping", "[yellow]NOT READY[/yellow]", str(exc).splitlines()[0])

    console.print(table)


@app.command()
def presets() -> None:
    """Tampilkan daftar AOI preset siap pakai (Bandung & Jakarta)."""
    table = Table(title="Daftar AOI Preset (WGS84 / EPSG:4326)")
    table.add_column("Nama", style="cyan")
    table.add_column("BBox (W, S, E, N)", style="magenta")
    table.add_column("UTM CRS", style="green")
    table.add_column("Deskripsi", style="white")

    for p in AOI_PRESETS.values():
        bbox_fmt = f"{p.west:.4f}, {p.south:.4f}, {p.east:.4f}, {p.north:.4f}"
        table.add_row(p.name, bbox_fmt, p.utm_crs, p.description)

    console.print(table)


@app.command()
def footprints(
    preset: Annotated[str, typer.Option("--preset", help="Nama AOI preset.")] = "bandung_center",
    bbox: Annotated[
        str | None, typer.Option("--bbox", help="BBox custom 'west,south,east,north'.")
    ] = None,
    vector: Annotated[
        Path | None, typer.Option("--vector", "--geojson", help="Path file SHP/GeoJSON AOI.")
    ] = None,
    min_confidence: Annotated[
        float, typer.Option("--min-conf", help="Ambang confidence (0-1).")
    ] = 0.70,
    min_area: Annotated[
        float, typer.Option("--min-area", help="Luas minimum bangunan (m^2).")
    ] = 10.0,
    no_height: Annotated[
        bool, typer.Option("--no-height", help="Lewati pengayaan tinggi 2.5D.")
    ] = False,
    local_out: Annotated[
        Path | None, typer.Option("--local-out", help="Simpan ke GeoJSON/GPKG.")
    ] = None,
    map_out: Annotated[
        Path | None, typer.Option("--map-out", help="Simpan peta gambar (.jpg/.png/.svg).")
    ] = None,
    export_drive: Annotated[
        bool, typer.Option("--export-drive", help="Kirim export ke Google Drive.")
    ] = False,
    project: Annotated[
        str | None, typer.Option("--project", help="GCP Project ID untuk GEE.")
    ] = None,
) -> None:
    """Metode 1: Identifikasi bangunan dari Google Open Buildings V3 & 2.5D Temporal."""
    init_earth_engine(project_id=project)
    aoi = build_aoi_geometry(preset=preset, bbox=_parse_bbox(bbox), vector_path=vector)

    res = identify_buildings_from_footprints(
        aoi=aoi,
        min_confidence=min_confidence,
        min_area_m2=min_area,
        enrich_height=not no_height,
    )

    table = Table(title="Ringkasan Identifikasi Bangunan (Open Buildings V3 + 2.5D)")
    table.add_column("Metrik", style="cyan")
    table.add_column("Nilai", style="green")
    for k, v in res.stats.items():
        table.add_row(k, str(v))
    console.print(table)

    if local_out is not None:
        saved = download_footprints_local(res.footprints, local_out)
        console.print(f"[green]Footprints disimpan ke:[/green] {saved}")

    if map_out is not None:
        stats_txt = (
            f"Count: {res.stats.get('building_count'):,}\n"
            f"KDB  : {res.stats.get('building_coverage_ratio_pct')}%"
        )
        fig = render_ee_vector_figure(
            collection=res.footprints,
            aoi=aoi,
            title=f"Method 1: Open Buildings V3 ({preset})",
            layer_label="Open Buildings V3 Polygons",
            stroke_hex="00E5FF",
            fill_hex="00E5FF55",
            stats_text=stats_txt,
        )
        saved_map = save_figure(fig, map_out)
        console.print(f"[green]Peta gambar disimpan ke:[/green] {saved_map}")

    if export_drive:
        task = export_footprints_to_drive(res.footprints, description=f"open_buildings_{preset}")
        console.print(f"[cyan]Export task dimulai di GEE:[/cyan] {task.id}")


@app.command()
def spectral(
    preset: Annotated[str, typer.Option("--preset", help="Nama AOI preset.")] = "bandung_center",
    bbox: Annotated[
        str | None, typer.Option("--bbox", help="BBox custom 'west,south,east,north'.")
    ] = None,
    vector: Annotated[
        Path | None, typer.Option("--vector", help="Path file SHP/GeoJSON AOI.")
    ] = None,
    start_date: Annotated[
        str, typer.Option("--start", help="Tanggal mulai YYYY-MM-DD.")
    ] = "2024-01-01",
    end_date: Annotated[
        str, typer.Option("--end", help="Tanggal akhir YYYY-MM-DD.")
    ] = "2024-12-31",
    ibi_threshold: Annotated[
        float, typer.Option("--ibi-min", help="Ambang minimum IBI.")
    ] = 0.05,
    map_out: Annotated[
        Path | None, typer.Option("--map-out", help="Simpan peta gambar (.jpg/.png/.svg).")
    ] = None,
    project: Annotated[
        str | None, typer.Option("--project", help="GCP Project ID untuk GEE.")
    ] = None,
) -> None:
    """Metode 2: Identifikasi & vektorisasi bangunan dengan indeks spektral Sentinel-2 (IBI)."""
    init_earth_engine(project_id=project)
    aoi = build_aoi_geometry(preset=preset, bbox=_parse_bbox(bbox), vector_path=vector)

    res = identify_builtup_from_spectral(
        aoi=aoi,
        start_date=start_date,
        end_date=end_date,
        ibi_threshold=ibi_threshold,
    )

    table = Table(title="Ringkasan Vektor Tutupan Bangunan Spektral (IBI + Dynamic World)")
    table.add_column("Metrik", style="cyan")
    table.add_column("Nilai", style="green")
    for k, v in res.stats.items():
        table.add_row(k, str(v))
    console.print(table)

    if map_out is not None and res.builtup_vectors is not None:
        stats_txt = (
            f"Polygons: {res.stats.get('vector_polygon_count'):,}\n"
            f"Built-up: {res.stats.get('vector_builtup_pct')}%"
        )
        fig = render_ee_vector_figure(
            collection=res.builtup_vectors,
            aoi=aoi,
            title=f"Method 2: Spectral IBI Vectors ({preset})",
            layer_label="Spectral IBI Vector Blocks",
            stroke_hex="F97316",
            fill_hex="F9731655",
            stats_text=stats_txt,
        )
        saved_map = save_figure(fig, map_out)
        console.print(f"[green]Peta gambar disimpan ke:[/green] {saved_map}")


@app.command()
def classify(
    preset: Annotated[str, typer.Option("--preset", help="Nama AOI preset.")] = "bandung_center",
    bbox: Annotated[
        str | None, typer.Option("--bbox", help="BBox custom 'west,south,east,north'.")
    ] = None,
    vector: Annotated[
        Path | None, typer.Option("--vector", help="Path file SHP/GeoJSON AOI.")
    ] = None,
    start_date: Annotated[
        str, typer.Option("--start", help="Tanggal mulai YYYY-MM-DD.")
    ] = "2024-01-01",
    end_date: Annotated[
        str, typer.Option("--end", help="Tanggal akhir YYYY-MM-DD.")
    ] = "2024-12-31",
    n_trees: Annotated[
        int, typer.Option("--trees", help="Jumlah pohon Random Forest.")
    ] = 100,
    use_s1: Annotated[
        bool, typer.Option("--use-s1", help="Gabungkan backscatter SAR Sentinel-1.")
    ] = False,
    map_out: Annotated[
        Path | None, typer.Option("--map-out", help="Simpan peta gambar (.jpg/.png/.svg).")
    ] = None,
    project: Annotated[
        str | None, typer.Option("--project", help="GCP Project ID untuk GEE.")
    ] = None,
) -> None:
    """Metode 3: Klasifikasi & vektorisasi bangunan berbasis Random Forest di GEE."""
    init_earth_engine(project_id=project)
    aoi = build_aoi_geometry(preset=preset, bbox=_parse_bbox(bbox), vector_path=vector)

    res = train_rf_building_classifier(
        aoi=aoi,
        start_date=start_date,
        end_date=end_date,
        n_trees=n_trees,
        use_sentinel1=use_s1,
    )

    table = Table(title="Evaluasi Klasifikasi & Vektor Bangunan Random Forest")
    table.add_column("Metrik", style="cyan")
    table.add_column("Nilai", style="green")
    for key in (
        "overall_accuracy",
        "kappa",
        "train_count",
        "test_count",
        "rf_builtup_area_ha",
        "rf_builtup_pct",
        "vector_polygon_count",
        "vector_builtup_pct",
    ):
        table.add_row(key, str(res.metrics.get(key)))
    console.print(table)

    if map_out is not None and res.rf_vectors is not None:
        stats_txt = (
            f"Polygons: {res.metrics.get('vector_polygon_count'):,}\n"
            f"OA / Kap: {res.metrics.get('overall_accuracy')} / {res.metrics.get('kappa')}"
        )
        fig = render_ee_vector_figure(
            collection=res.rf_vectors,
            aoi=aoi,
            title=f"Method 3: Random Forest Vectors ({preset})",
            layer_label="Random Forest Vector Blocks",
            stroke_hex="EF4444",
            fill_hex="EF444455",
            stats_text=stats_txt,
        )
        saved_map = save_figure(fig, map_out)
        console.print(f"[green]Peta gambar disimpan ke:[/green] {saved_map}")


@app.command()
def consensus(
    preset: Annotated[str, typer.Option("--preset", help="Nama AOI preset.")] = "bandung_center",
    bbox: Annotated[
        str | None, typer.Option("--bbox", help="BBox custom 'west,south,east,north'.")
    ] = None,
    vector: Annotated[
        Path | None, typer.Option("--vector", help="Path file SHP/GeoJSON AOI.")
    ] = None,
    start_date: Annotated[
        str, typer.Option("--start", help="Tanggal mulai YYYY-MM-DD.")
    ] = "2024-01-01",
    end_date: Annotated[
        str, typer.Option("--end", help="Tanggal akhir YYYY-MM-DD.")
    ] = "2024-12-31",
    map_out: Annotated[
        Path | None, typer.Option("--map-out", help="Simpan peta gambar (.jpg/.png/.svg).")
    ] = None,
    project: Annotated[
        str | None, typer.Option("--project", help="GCP Project ID untuk GEE.")
    ] = None,
) -> None:
    """Metode 4: Fusi vektor multi-sensor (Sentinel-1 SAR + Sentinel-2 IBI + Dynamic World)."""
    init_earth_engine(project_id=project)
    aoi = build_aoi_geometry(preset=preset, bbox=_parse_bbox(bbox), vector_path=vector)

    res = identify_buildings_sar_optical_consensus(
        aoi=aoi,
        start_date=start_date,
        end_date=end_date,
    )

    table = Table(title="Ringkasan Vektor Multi-Sensor SAR + Optical Consensus")
    table.add_column("Metrik", style="cyan")
    table.add_column("Nilai", style="green")
    for k, v in res.stats.items():
        table.add_row(k, str(v))
    console.print(table)

    if map_out is not None:
        stats_txt = (
            f"Polygons: {res.stats.get('vector_polygon_count'):,}\n"
            f"Built-up: {res.stats.get('vector_builtup_pct')}%"
        )
        fig = render_ee_vector_figure(
            collection=res.consensus_vectors,
            aoi=aoi,
            title=f"Method 4: SAR + Optical Consensus ({preset})",
            layer_label="Multi-Sensor Consensus Blocks",
            stroke_hex="A855F7",
            fill_hex="A855F755",
            stats_text=stats_txt,
        )
        saved_map = save_figure(fig, map_out)
        console.print(f"[green]Peta gambar disimpan ke:[/green] {saved_map}")


if __name__ == "__main__":
    app()
