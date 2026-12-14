"""GEE Building Identifier: Python toolkit for building identification in Google Earth Engine."""

from .auth import check_credentials_file, init_earth_engine
from .bandung import fetch_bandung_gov_housing_stats, fetch_bandung_kecamatan_boundaries
from .config import (
    AOI_PRESETS,
    build_aoi_geometry,
    classify_building_size_tier,
    shapely_to_ee_geometry,
    utm_epsg_from_lon_lat,
)
from .detector import (
    evaluate_mask_against_open_buildings,
    identify_buildings_from_footprints,
    identify_buildings_sar_optical_consensus,
    identify_builtup_from_spectral,
    train_rf_building_classifier,
)
from .export import display_figure_inline, render_ee_vector_figure, save_figure
from .indices import SPECTRAL_FEATURE_BANDS, add_building_indices

__version__ = "0.1.0"

__all__ = [
    "AOI_PRESETS",
    "SPECTRAL_FEATURE_BANDS",
    "__version__",
    "add_building_indices",
    "build_aoi_geometry",
    "check_credentials_file",
    "classify_building_size_tier",
    "display_figure_inline",
    "evaluate_mask_against_open_buildings",
    "fetch_bandung_gov_housing_stats",
    "fetch_bandung_kecamatan_boundaries",
    "identify_buildings_from_footprints",
    "identify_buildings_sar_optical_consensus",
    "identify_builtup_from_spectral",
    "init_earth_engine",
    "render_ee_vector_figure",
    "save_figure",
    "shapely_to_ee_geometry",
    "train_rf_building_classifier",
    "utm_epsg_from_lon_lat",
]
