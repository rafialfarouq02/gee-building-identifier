"""Data acquisition helpers for Google Earth Engine building and satellite collections."""

from __future__ import annotations

import ee

from .config import (
    CLOUD_SCORE_PLUS,
    DYNAMIC_WORLD,
    ESA_WORLDCOVER,
    GHSL_BUILT_S,
    OPEN_BUILDINGS_TEMPORAL_V1,
    OPEN_BUILDINGS_V3,
    SENTINEL1_GRD,
    SENTINEL2_SR,
)


def load_open_buildings_v3(
    aoi: ee.Geometry,
    min_confidence: float = 0.70,
    min_area_m2: float = 10.0,
    max_area_m2: float | None = None,
) -> ee.FeatureCollection:
    """Load and filter Google Open Buildings V3 polygon footprints for an AOI.

    Args:
        aoi: Area of Interest geometry.
        min_confidence: Minimum detection confidence score (0.0 to 1.0).
        min_area_m2: Minimum polygon area in square meters to suppress tiny artifacts.
        max_area_m2: Optional maximum polygon area in square meters.

    Returns:
        Filtered ``ee.FeatureCollection`` of building polygons.
    """
    fc = (
        ee.FeatureCollection(OPEN_BUILDINGS_V3)
        .filterBounds(aoi)
        .filter(ee.Filter.gte("confidence", min_confidence))
        .filter(ee.Filter.gte("area_in_meters", min_area_m2))
    )
    if max_area_m2 is not None:
        fc = fc.filter(ee.Filter.lte("area_in_meters", max_area_m2))
    return fc


def load_open_buildings_temporal(aoi: ee.Geometry, year: int = 2023) -> ee.Image:
    """Load Google Open Buildings 2.5D Temporal V1 raster for a given year (2016-2023).

    Bands returned: ``building_presence``, ``building_height``, ``building_fractional_count``.
    """
    start_date = f"{year}-01-01"
    end_date = f"{year + 1}-01-01"
    collection = (
        ee.ImageCollection(OPEN_BUILDINGS_TEMPORAL_V1)
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
    )
    return (
        collection.select(["building_presence", "building_height", "building_fractional_count"])
        .mosaic()
        .clip(aoi)
    )


def load_sentinel2_composite(
    aoi: ee.Geometry,
    start_date: str = "2024-01-01",
    end_date: str = "2024-12-31",
    max_cloud_pct: float = 25.0,
    cs_threshold: float = 0.60,
) -> ee.Image:
    """Build a cloud-masked Sentinel-2 SR median composite using Cloud Score+.

    Reflectance optical bands (B2, B3, B4, B8, B11, B12) are scaled to [0, 1].
    """
    s2 = (
        ee.ImageCollection(SENTINEL2_SR)
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud_pct))
    )
    cs_plus = ee.ImageCollection(CLOUD_SCORE_PLUS)
    linked = s2.linkCollection(cs_plus, ["cs_cdf"])

    def _mask_and_scale(img: ee.Image) -> ee.Image:
        clear_mask = img.select("cs_cdf").gte(cs_threshold)
        optical = img.select(["B2", "B3", "B4", "B8", "B11", "B12"]).multiply(0.0001)
        return optical.updateMask(clear_mask).copyProperties(img, ["system:time_start"])

    return linked.map(_mask_and_scale).median().clip(aoi)


def load_sentinel1_composite(
    aoi: ee.Geometry,
    start_date: str = "2024-01-01",
    end_date: str = "2024-12-31",
) -> ee.Image:
    """Build a Sentinel-1 SAR IW GRD median composite (VV, VH backscatter in dB)."""
    s1 = (
        ee.ImageCollection(SENTINEL1_GRD)
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .select(["VV", "VH"])
    )
    return s1.median().clip(aoi)


def load_dynamic_world_built(
    aoi: ee.Geometry,
    start_date: str = "2024-01-01",
    end_date: str = "2024-12-31",
) -> ee.Image:
    """Compute median Dynamic World 'built' probability layer for an AOI."""
    dw = (
        ee.ImageCollection(DYNAMIC_WORLD)
        .filterBounds(aoi)
        .filterDate(start_date, end_date)
        .select("built")
    )
    return dw.median().rename("dw_built_prob").clip(aoi)


def load_ghsl_built(aoi: ee.Geometry, epoch: int = 2020) -> ee.Image:
    """Load JRC GHSL Built-Up Surface (m^2 per 10m cell) for a target epoch."""
    start_date = f"{epoch}-01-01"
    end_date = f"{epoch + 1}-01-01"
    ghsl = (
        ee.ImageCollection(GHSL_BUILT_S)
        .filterDate(start_date, end_date)
        .first()
    )
    return ee.Image(ghsl).clip(aoi)


def load_esa_worldcover_built(aoi: ee.Geometry) -> ee.Image:
    """Load binary built-up mask (Class 50 = Built-up) from ESA WorldCover 2021."""
    wc = ee.Image(ESA_WORLDCOVER).select("Map").clip(aoi)
    return wc.eq(50).rename("wc_built")
