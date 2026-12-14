"""Configuration, verified GEE asset IDs, AOI presets, and geometry helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import ee
import geopandas as gpd
from shapely import force_2d
from shapely.geometry import mapping
from shapely.geometry.base import BaseGeometry

# Official & Community Google Earth Engine Asset IDs
OPEN_BUILDINGS_V3 = "GOOGLE/Research/open-buildings/v3/polygons"
OPEN_BUILDINGS_TEMPORAL_V1 = "GOOGLE/Research/open-buildings-temporal/v1"
SENTINEL2_SR = "COPERNICUS/S2_SR_HARMONIZED"
CLOUD_SCORE_PLUS = "GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
SENTINEL1_GRD = "COPERNICUS/S1_GRD"
DYNAMIC_WORLD = "GOOGLE/DYNAMICWORLD/V1"
GHSL_BUILT_S = "JRC/GHSL/P2023A/GHS_BUILT_S"
ESA_WORLDCOVER = "ESA/WorldCover/v200/2021"

# Default CRS guidance: WGS84 for I/O, UTM 48S for Bandung/West Java metric operations
DEFAULT_IO_CRS = "EPSG:4326"
BANDUNG_UTM_CRS = "EPSG:32748"


@dataclass(frozen=True)
class AOIPreset:
    """Predefined Area of Interest (AOI) bounding box in WGS84 (EPSG:4326)."""

    name: str
    description: str
    west: float
    south: float
    east: float
    north: float
    utm_crs: str = BANDUNG_UTM_CRS

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """Return (west, south, east, north) tuple."""
        return (self.west, self.south, self.east, self.north)

    @property
    def center(self) -> tuple[float, float]:
        """Return (lat, lon) center coordinates for map centering."""
        return ((self.south + self.north) / 2.0, (self.west + self.east) / 2.0)

    def to_ee_geometry(self) -> ee.Geometry:
        """Convert preset bounding box to an Earth Engine Rectangle geometry."""
        return ee.Geometry.Rectangle([self.west, self.south, self.east, self.north])


AOI_PRESETS: dict[str, AOIPreset] = {
    "bandung_center": AOIPreset(
        name="bandung_center",
        description="Pusat Kota Bandung (Gedung Sate - Braga - Alun-Alun, ~2.2 x 2.2 km)",
        west=107.6000,
        south=-6.9250,
        east=107.6200,
        north=-6.9050,
        utm_crs="EPSG:32748",
    ),
    "bandung_dago_itb": AOIPreset(
        name="bandung_dago_itb",
        description="Koridor Dago - Kampus ITB Bandung (~1.8 x 1.8 km)",
        west=107.6030,
        south=-6.9000,
        east=107.6200,
        north=-6.8830,
        utm_crs="EPSG:32748",
    ),
    "jakarta_monas": AOIPreset(
        name="jakarta_monas",
        description="Kawasan Monas & Thamrin, Jakarta Pusat (~2.0 x 2.0 km)",
        west=106.8180,
        south=-6.1850,
        east=106.8360,
        north=-6.1670,
        utm_crs="EPSG:32748",
    ),
}


def utm_epsg_from_lon_lat(lon: float, lat: float) -> str:
    """Compute the standard WGS84 UTM EPSG code from longitude and latitude."""
    zone = int((lon + 180.0) // 6.0) + 1
    zone = max(1, min(60, zone))
    prefix = "326" if lat >= 0 else "327"
    return f"EPSG:{prefix}{zone:02d}"


def shapely_to_ee_geometry(
    geom: BaseGeometry,
    source_crs: str = DEFAULT_IO_CRS,
    simplify_meters: float = 5.0,
) -> ee.Geometry:
    """Convert a Shapely geometry to a 2D ``ee.Geometry`` in WGS84.

    Strips Z coordinates (``force_2d``) since Earth Engine rejects 3D GeoJSON coordinates,
    and optionally simplifies high-vertex boundaries in the local UTM zone before
    projecting to ``EPSG:4326``.
    """
    geom_2d = force_2d(geom)
    series = gpd.GeoSeries([geom_2d], crs=source_crs)
    if simplify_meters > 0:
        wgs84_centroid = series.to_crs(DEFAULT_IO_CRS).iloc[0].centroid
        local_utm = utm_epsg_from_lon_lat(wgs84_centroid.x, wgs84_centroid.y)
        series_utm = series.to_crs(local_utm).simplify(
            tolerance=simplify_meters, preserve_topology=True
        )
        series_wgs84 = series_utm.to_crs(DEFAULT_IO_CRS)
    else:
        series_wgs84 = series.to_crs(DEFAULT_IO_CRS)
    geojson_dict = json.loads(json.dumps(mapping(series_wgs84.iloc[0])))
    return ee.Geometry(geojson_dict)


def build_aoi_geometry(
    preset: str | None = None,
    bbox: tuple[float, float, float, float] | list[float] | None = None,
    geojson_path: str | Path | None = None,
    vector_path: str | Path | None = None,
    feature_index: int | None = None,
) -> ee.Geometry:
    """Build an ``ee.Geometry`` from an AOI preset, bounding box, or vector file (.shp/.geojson).

    Args:
        preset: Key in ``AOI_PRESETS`` (e.g. ``'bandung_center'``).
        bbox: Bounding box ``[west, south, east, north]`` in WGS84.
        geojson_path: Alias for ``vector_path`` (kept for backwards compatibility).
        vector_path: Path to a local ``.shp``, ``.gpkg``, or ``.geojson`` file.
        feature_index: Optional row index to select a single feature from a multi-feature file.

    Returns:
        Earth Engine geometry representing the Area of Interest.
    """
    selected_path = vector_path if vector_path is not None else geojson_path
    if selected_path is not None:
        path = Path(selected_path)
        if not path.exists():
            raise FileNotFoundError(f"Vector AOI file not found: {path}")
        gdf = gpd.read_file(path)
        if gdf.empty:
            raise ValueError(f"Vector AOI file contains no geometries: {path}")
        source_crs = str(gdf.crs) if gdf.crs is not None else DEFAULT_IO_CRS
        if feature_index is not None:
            geom = gdf.geometry.iloc[feature_index]
        else:
            geom = gdf.geometry.union_all()
        return shapely_to_ee_geometry(geom, source_crs=source_crs)

    if bbox is not None:
        if len(bbox) != 4:
            raise ValueError("bbox must contain exactly 4 coordinates: [west, south, east, north]")
        west, south, east, north = (float(v) for v in bbox)
        if not (-180.0 <= west < east <= 180.0 and -90.0 <= south < north <= 90.0):
            raise ValueError(f"Invalid WGS84 bbox coordinates: {bbox}")
        return ee.Geometry.Rectangle([west, south, east, north])

    preset_name = preset or "bandung_center"
    if preset_name not in AOI_PRESETS:
        available = ", ".join(sorted(AOI_PRESETS))
        raise KeyError(f"Unknown AOI preset '{preset_name}'. Available presets: {available}")
    return AOI_PRESETS[preset_name].to_ee_geometry()


def classify_building_size_tier(area_m2: float) -> str:
    """Classify a building footprint area (m^2) into a standardized urban morphology tier.

    Thresholds mirror the server-side GEE classification in ``detector.py``:
    - ``small``: < 50 m^2 (kios, rumah sangat kecil, bangunan tambahan)
    - ``medium``: 50 to < 200 m^2 (rumah tinggal tapak umum)
    - ``large``: >= 200 m^2 (ruko besar, gedung komersial, fasilitas publik/industri)
    """
    if area_m2 < 0:
        raise ValueError(f"Building area cannot be negative: {area_m2}")
    if area_m2 < 50.0:
        return "small"
    if area_m2 < 200.0:
        return "medium"
    return "large"
