"""Spectral indices for built-up area and building cover identification in Sentinel-2."""

from __future__ import annotations

import ee

SPECTRAL_FEATURE_BANDS: list[str] = [
    "B2",
    "B3",
    "B4",
    "B8",
    "B11",
    "B12",
    "NDVI",
    "MNDWI",
    "NDBI",
    "SAVI",
    "IBI",
    "BSI",
]


def add_building_indices(image: ee.Image) -> ee.Image:
    """Compute and append urban/building spectral indices to a scaled Sentinel-2 image.

    Expects bands ``B2`` (Blue), ``B3`` (Green), ``B4`` (Red), ``B8`` (NIR),
    ``B11`` (SWIR1), and ``B12`` (SWIR2) scaled to surface reflectance [0, 1].

    Appends:
    - ``NDVI``: Normalized Difference Vegetation Index
    - ``MNDWI``: Modified Normalized Difference Water Index
    - ``NDBI``: Normalized Difference Built-up Index
    - ``SAVI``: Soil-Adjusted Vegetation Index (L = 0.5)
    - ``IBI``: Index-based Built-up Index (Xu, 2008) reducing bare soil confusion
    - ``BSI``: Bare Soil Index
    """
    ndvi = image.normalizedDifference(["B8", "B4"]).rename("NDVI")
    mndwi = image.normalizedDifference(["B3", "B11"]).rename("MNDWI")
    ndbi = image.normalizedDifference(["B11", "B8"]).rename("NDBI")

    savi = image.expression(
        "((NIR - RED) / (NIR + RED + 0.5)) * 1.5",
        {"NIR": image.select("B8"), "RED": image.select("B4")},
    ).rename("SAVI")

    # IBI = (NDBI - (SAVI + MNDWI) / 2) / (NDBI + (SAVI + MNDWI) / 2)
    ibi = image.expression(
        "(NDBI - (SAVI + MNDWI) / 2.0) / (NDBI + (SAVI + MNDWI) / 2.0 + 1e-6)",
        {"NDBI": ndbi, "SAVI": savi, "MNDWI": mndwi},
    ).rename("IBI")

    bsi = image.expression(
        "((SWIR1 + RED) - (NIR + BLUE)) / ((SWIR1 + RED) + (NIR + BLUE) + 1e-6)",
        {
            "SWIR1": image.select("B11"),
            "RED": image.select("B4"),
            "NIR": image.select("B8"),
            "BLUE": image.select("B2"),
        },
    ).rename("BSI")

    return image.addBands([ndvi, mndwi, ndbi, savi, ibi, bsi])
