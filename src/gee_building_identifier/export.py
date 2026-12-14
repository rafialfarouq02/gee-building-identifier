"""Export and static cartographic image utilities (.jpg / .png / .svg) for GEE outputs."""

from __future__ import annotations

import io
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ee
import geemap
import geopandas as gpd
import httpx
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from PIL import Image
from pyproj import Transformer

WEB_MERCATOR_HALF_WORLD = 20037508.342789244
ESRI_TILE_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/"
    "World_Imagery/MapServer/tile/{z}/{y}/{x}"
)
TO_3857 = Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)


def export_footprints_to_drive(
    collection: ee.FeatureCollection,
    description: str,
    folder: str = "GEE_Building_Identifier",
    file_format: str = "GeoJSON",
) -> ee.batch.Task:
    """Start a Google Earth Engine batch export of vector footprints to Google Drive."""
    task = ee.batch.Export.table.toDrive(
        collection=collection,
        description=description,
        folder=folder,
        fileFormat=file_format,
    )
    task.start()
    return task


def export_image_to_drive(
    image: ee.Image,
    aoi: ee.Geometry,
    description: str,
    folder: str = "GEE_Building_Identifier",
    scale: int = 10,
    crs: str = "EPSG:4326",
) -> ee.batch.Task:
    """Start a Google Earth Engine batch export of a raster layer (GeoTIFF) to Google Drive."""
    task = ee.batch.Export.image.toDrive(
        image=image,
        description=description,
        folder=folder,
        region=aoi,
        scale=scale,
        crs=crs,
        maxPixels=1e10,
        fileFormat="GeoTIFF",
    )
    task.start()
    return task


def download_footprints_local(
    collection: ee.FeatureCollection,
    output_path: str | Path,
    max_features: int = 5000,
) -> Path:
    """Download an Earth Engine FeatureCollection locally as GeoJSON or GeoPackage."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    count = int(collection.size().getInfo())
    if count > max_features:
        raise ValueError(
            f"Feature count ({count}) exceeds local download limit ({max_features}). "
            "Use a smaller AOI or `export_footprints_to_drive()` for batch export."
        )

    gdf = geemap.ee_to_gdf(collection)
    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")

    suffix = out.suffix.lower()
    if suffix == ".gpkg":
        gdf.to_file(out, driver="GPKG")
    else:
        gdf.to_file(out, driver="GeoJSON")
    return out


def pad_bbox(
    bounds: tuple[float, float, float, float], pad_ratio: float = 0.08
) -> tuple[float, float, float, float]:
    """Expand a WGS84 bounding box ``(west, south, east, north)`` by ``pad_ratio``."""
    west, south, east, north = bounds
    dx = (east - west) * pad_ratio
    dy = (north - south) * pad_ratio
    return (west - dx, south - dy, east + dx, north + dy)


def _deg2tile(lon: float, lat: float, zoom: int) -> tuple[int, int]:
    lat_rad = math.radians(lat)
    n = 2**zoom
    xtile = int((lon + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile


def _tile_bounds_3857(xtile: int, ytile: int, zoom: int) -> tuple[float, float, float, float]:
    n = 2**zoom
    tile_span = (2 * WEB_MERCATOR_HALF_WORLD) / n
    xmin = -WEB_MERCATOR_HALF_WORLD + xtile * tile_span
    xmax = xmin + tile_span
    ymax = WEB_MERCATOR_HALF_WORLD - ytile * tile_span
    ymin = ymax - tile_span
    return xmin, ymin, xmax, ymax


def _fetch_single_tile(args: tuple[int, int, int]) -> tuple[int, int, Image.Image]:
    z, x, y = args
    resp = httpx.get(ESRI_TILE_URL.format(z=z, x=x, y=y), timeout=20)
    resp.raise_for_status()
    return x, y, Image.open(io.BytesIO(resp.content)).convert("RGB")


def fetch_esri_basemap(
    bbox_wgs84: tuple[float, float, float, float], zoom: int = 15
) -> tuple[Image.Image, tuple[float, float, float, float]]:
    """Fetch and stitch cloud Esri World Imagery tiles for a WGS84 bounding box."""
    west, south, east, north = bbox_wgs84
    x_min, y_max = _deg2tile(west, south, zoom)
    x_max, y_min = _deg2tile(east, north, zoom)

    coords = [(zoom, x, y) for x in range(x_min, x_max + 1) for y in range(y_min, y_max + 1)]
    mosaic_w = (x_max - x_min + 1) * 256
    mosaic_h = (y_max - y_min + 1) * 256
    canvas = Image.new("RGB", (mosaic_w, mosaic_h))

    with ThreadPoolExecutor(max_workers=8) as pool:
        for x, y, tile_img in pool.map(_fetch_single_tile, coords):
            canvas.paste(tile_img, ((x - x_min) * 256, (y - y_min) * 256))

    left_xmin, _, _, top_ymax = _tile_bounds_3857(x_min, y_min, zoom)
    _, bot_ymin, right_xmax, _ = _tile_bounds_3857(x_max, y_max, zoom)
    return canvas, (left_xmin, bot_ymin, right_xmax, top_ymax)


def fetch_gee_vector_overlay(
    collection: ee.FeatureCollection,
    bbox_wgs84: tuple[float, float, float, float],
    stroke_hex: str = "00E5FF",
    fill_hex: str = "00E5FF55",
    dimensions: int = 1600,
    stroke_width: float = 1.6,
) -> Image.Image:
    """Render an Earth Engine FeatureCollection server-side as a transparent RGBA overlay."""
    west, south, east, north = bbox_wgs84
    region = ee.Geometry.Rectangle([west, south, east, north], proj="EPSG:4326", geodesic=False)
    styled = collection.style(color=stroke_hex, fillColor=fill_hex, width=stroke_width)
    url = styled.getThumbURL(
        {
            "region": region,
            "dimensions": dimensions,
            "crs": "EPSG:3857",
            "format": "png",
        }
    )
    resp = httpx.get(url, timeout=120)
    resp.raise_for_status()
    return Image.open(io.BytesIO(resp.content)).convert("RGBA")


def _add_scale_bar_and_north_arrow(
    ax: plt.Axes, xmin: float, xmax: float, ymin: float, ymax: float, center_lat: float
) -> None:
    """Draw a metric scale bar and North arrow onto Web Mercator axes."""
    width_m = xmax - xmin
    height_m = ymax - ymin
    cos_lat = math.cos(math.radians(center_lat))
    ground_width_m = width_m * cos_lat

    target_bar_ground = ground_width_m * 0.22
    nice_lengths = [100, 200, 250, 500, 1000, 2000, 3000, 5000]
    bar_ground_m = min(nice_lengths, key=lambda v: abs(v - target_bar_ground))
    bar_merc_m = bar_ground_m / cos_lat

    x0 = xmin + width_m * 0.04
    y0 = ymin + height_m * 0.055
    ax.plot([x0, x0 + bar_merc_m], [y0, y0], color="#FFFFFF", linewidth=4.5, zorder=10)
    ax.plot([x0, x0 + bar_merc_m], [y0, y0], color="#0F172A", linewidth=2.2, zorder=11)
    label = f"{bar_ground_m / 1000:.1f} km" if bar_ground_m >= 1000 else f"{bar_ground_m} m"
    ax.text(
        x0 + bar_merc_m / 2,
        y0 + height_m * 0.018,
        label,
        color="#FFFFFF",
        fontsize=9,
        fontweight="bold",
        ha="center",
        va="bottom",
        bbox={
            "boxstyle": "round,pad=0.2",
            "facecolor": "#0F172A",
            "alpha": 0.78,
            "edgecolor": "none",
        },
        zorder=12,
    )

    nx = xmax - width_m * 0.045
    ny = ymax - height_m * 0.10
    ax.annotate(
        "N",
        xy=(nx, ny + height_m * 0.055),
        xytext=(nx, ny),
        ha="center",
        va="center",
        fontsize=11,
        fontweight="bold",
        color="#FFFFFF",
        arrowprops={"facecolor": "#FFFFFF", "edgecolor": "#0F172A", "width": 4, "headwidth": 10},
        bbox={
            "boxstyle": "circle,pad=0.25",
            "facecolor": "#0F172A",
            "alpha": 0.80,
            "edgecolor": "#FFFFFF",
        },
        zorder=12,
    )


def render_ee_vector_figure(
    collection: ee.FeatureCollection,
    aoi: ee.Geometry,
    title: str,
    layer_label: str = "Detected Building Polygons",
    stroke_hex: str = "00E5FF",
    fill_hex: str = "00E5FF55",
    stats_text: str | None = None,
    boundaries_gdf: gpd.GeoDataFrame | None = None,
    label_field: str = "wadmkc",
    highlight_name: str | None = None,
    view_bbox_wgs84: tuple[float, float, float, float] | None = None,
    basemap_cache: tuple[Image.Image, tuple[float, float, float, float]] | None = None,
    zoom: int = 15,
    dimensions: int = 1600,
    stroke_width: float = 1.6,
) -> Figure:
    """Render an Earth Engine vector layer over Esri satellite imagery as a Matplotlib Figure."""
    if view_bbox_wgs84 is None:
        coords = aoi.bounds(maxError=1).coordinates().getInfo()[0]
        lons = [pt[0] for pt in coords]
        lats = [pt[1] for pt in coords]
        view_bbox_wgs84 = pad_bbox((min(lons), min(lats), max(lons), max(lats)), pad_ratio=0.06)

    if basemap_cache is None:
        basemap_img, basemap_ext = fetch_esri_basemap(view_bbox_wgs84, zoom=zoom)
    else:
        basemap_img, basemap_ext = basemap_cache

    gee_overlay = fetch_gee_vector_overlay(
        collection=collection,
        bbox_wgs84=view_bbox_wgs84,
        stroke_hex=stroke_hex,
        fill_hex=fill_hex,
        dimensions=dimensions,
        stroke_width=stroke_width,
    )

    west, south, east, north = view_bbox_wgs84
    v_xmin, v_ymin = TO_3857.transform(west, south)
    v_xmax, v_ymax = TO_3857.transform(east, north)
    aspect = (v_ymax - v_ymin) / (v_xmax - v_xmin)
    fig_w = 12.0
    fig_h = max(6.8, min(11.5, fig_w * aspect + 1.35))

    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=160)
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0F172A")

    b_xmin, b_ymin, b_xmax, b_ymax = basemap_ext
    ax.imshow(basemap_img, extent=[b_xmin, b_xmax, b_ymin, b_ymax], zorder=1)
    ax.imshow(gee_overlay, extent=[v_xmin, v_xmax, v_ymin, v_ymax], zorder=3)

    if boundaries_gdf is not None:
        boundaries_3857 = boundaries_gdf.to_crs("EPSG:3857")
        if highlight_name is None:
            boundaries_3857.boundary.plot(ax=ax, color="#FFFFFF", linewidth=1.8, zorder=5)
            for _, brow in boundaries_3857.iterrows():
                if label_field in brow and brow[label_field] is not None:
                    c = brow.geometry.centroid
                    ax.text(
                        c.x,
                        c.y,
                        str(brow[label_field]),
                        color="#FFFFFF",
                        fontsize=9.5,
                        fontweight="bold",
                        ha="center",
                        va="center",
                        bbox={
                            "boxstyle": "round,pad=0.25",
                            "facecolor": "#0F172A",
                            "alpha": 0.78,
                            "edgecolor": "#FFFFFF",
                            "linewidth": 0.8,
                        },
                        zorder=8,
                    )
        elif label_field in boundaries_3857.columns:
            others = boundaries_3857[boundaries_3857[label_field] != highlight_name]
            target = boundaries_3857[boundaries_3857[label_field] == highlight_name]
            if not others.empty:
                others.boundary.plot(
                    ax=ax, color="#94A3B8", linewidth=1.0, linestyle="--", alpha=0.7, zorder=4
                )
            target.boundary.plot(ax=ax, color="#FACC15", linewidth=2.4, zorder=6)
    else:
        aoi_rect = gpd.GeoSeries(
            [gpd.points_from_xy([west, east], [south, north])[0]], crs="EPSG:4326"
        )
        del aoi_rect
        ax.plot(
            [v_xmin, v_xmax, v_xmax, v_xmin, v_xmin],
            [v_ymin, v_ymin, v_ymax, v_ymax, v_ymin],
            color="#FACC15",
            linewidth=1.5,
            linestyle="--",
            zorder=5,
        )

    ax.set_xlim(v_xmin, v_xmax)
    ax.set_ylim(v_ymin, v_ymax)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")

    _add_scale_bar_and_north_arrow(
        ax, v_xmin, v_xmax, v_ymin, v_ymax, center_lat=(south + north) / 2.0
    )

    legend_handles = [
        mpatches.Patch(
            facecolor=f"#{stroke_hex}",
            edgecolor="#FFFFFF",
            alpha=0.75,
            label=layer_label,
        ),
        mpatches.Patch(
            facecolor="none",
            edgecolor="#FFFFFF" if highlight_name is None else "#FACC15",
            linewidth=1.8,
            label="AOI / Administrative Boundary",
        ),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper left",
        facecolor="#0F172A",
        edgecolor="#475569",
        labelcolor="#F8FAFC",
        fontsize=8.5,
        framealpha=0.88,
    )

    if stats_text:
        ax.text(
            0.985,
            0.025,
            stats_text,
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            fontsize=8.5,
            color="#F8FAFC",
            family="monospace",
            bbox={
                "boxstyle": "round,pad=0.45",
                "facecolor": "#0F172A",
                "alpha": 0.86,
                "edgecolor": "#475569",
            },
            zorder=12,
        )

    fig.suptitle(title, fontsize=13, fontweight="bold", color="#F8FAFC", y=0.97)
    ax.set_title(
        "CRS: EPSG:3857 (Web Mercator) | Basemap: Esri World Imagery | "
        "Source: Google Earth Engine (2024)",
        fontsize=8.8,
        color="#CBD5E1",
        pad=8,
    )
    plt.tight_layout(rect=[0, 0.01, 1, 0.94])
    return fig


def save_figure(fig: Figure, output_path: str | Path, dpi: int = 180) -> Path:
    """Save a Matplotlib figure to ``.jpg``, ``.png``, or ``.svg`` and close it."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    suffix = out.suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".svg"}:
        raise ValueError(f"Unsupported image extension '{suffix}'. Use .jpg, .png, or .svg.")
    kwargs: dict = {"dpi": dpi, "facecolor": fig.get_facecolor()}
    if suffix in {".jpg", ".jpeg"}:
        kwargs["pil_kwargs"] = {"quality": 95}
    fig.savefig(out, **kwargs)
    plt.close(fig)
    return out


def display_figure_inline(fig: Figure, dpi: int = 130, quality: int = 88) -> None:
    """Display a Matplotlib figure inline inside a Jupyter cell as a compact JPEG image."""
    from IPython.display import Image as IPyImage
    from IPython.display import display

    buf = io.BytesIO()
    fig.savefig(
        buf,
        format="jpeg",
        dpi=dpi,
        facecolor=fig.get_facecolor(),
        pil_kwargs={"quality": quality},
    )
    plt.close(fig)
    display(IPyImage(data=buf.getvalue(), format="jpeg"))
