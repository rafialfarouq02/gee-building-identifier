"""Unit tests for config, auth, cloud Bandung fetchers, image export, CLI, and notebooks."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import matplotlib.pyplot as plt
import pytest
from shapely.geometry import Polygon
from typer.testing import CliRunner

from gee_building_identifier.auth import check_credentials_file, init_earth_engine
from gee_building_identifier.bandung import fetch_bandung_kecamatan_boundaries
from gee_building_identifier.cli import app
from gee_building_identifier.config import (
    AOI_PRESETS,
    build_aoi_geometry,
    classify_building_size_tier,
    shapely_to_ee_geometry,
    utm_epsg_from_lon_lat,
)
from gee_building_identifier.detector import _vectorize_binary_mask
from gee_building_identifier.export import save_figure
from gee_building_identifier.indices import SPECTRAL_FEATURE_BANDS, add_building_indices


def test_aoi_presets_valid_wgs84_bounds() -> None:
    """All predefined AOI presets must have valid WGS84 bounding boxes."""
    assert "bandung_center" in AOI_PRESETS
    for preset in AOI_PRESETS.values():
        assert -180.0 <= preset.west < preset.east <= 180.0
        assert -90.0 <= preset.south < preset.north <= 90.0
        lat, lon = preset.center
        assert preset.south < lat < preset.north
        assert preset.west < lon < preset.east


def test_classify_building_size_tier_boundaries() -> None:
    """Building morphology tiers follow <50 small, 50-200 medium, >=200 large."""
    assert classify_building_size_tier(0.0) == "small"
    assert classify_building_size_tier(49.9) == "small"
    assert classify_building_size_tier(50.0) == "medium"
    assert classify_building_size_tier(199.9) == "medium"
    assert classify_building_size_tier(200.0) == "large"
    assert classify_building_size_tier(500.0) == "large"
    with pytest.raises(ValueError):
        classify_building_size_tier(-1.0)


def test_build_aoi_geometry_rejects_invalid_inputs() -> None:
    """Invalid preset names, invalid bboxes, or missing vector files raise explicit errors."""
    with pytest.raises(KeyError):
        build_aoi_geometry(preset="nonexistent_city")

    with pytest.raises(ValueError):
        build_aoi_geometry(bbox=[107.62, -6.92, 107.60, -6.90])

    with pytest.raises(FileNotFoundError):
        build_aoi_geometry(vector_path="does_not_exist.shp")


def test_shapely_to_ee_geometry_with_mock() -> None:
    """shapely_to_ee_geometry projects/simplifies a polygon and constructs ee.Geometry."""
    poly = Polygon(
        [(107.60, -6.92), (107.62, -6.92), (107.62, -6.90), (107.60, -6.90), (107.60, -6.92)]
    )
    with patch("gee_building_identifier.config.ee.Geometry") as mock_geom:
        shapely_to_ee_geometry(poly, source_crs="EPSG:4326", simplify_meters=5.0)
        mock_geom.assert_called_once()
        geo_arg = mock_geom.call_args[0][0]
        assert geo_arg["type"] == "Polygon"


def test_check_credentials_file_and_init_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Auth helper detects missing credentials and returns actionable RuntimeError."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.delenv("EE_PROJECT_ID", raising=False)

    assert check_credentials_file() is False

    with (
        patch("gee_building_identifier.auth.load_dotenv"),
        patch("gee_building_identifier.auth.ee.Initialize", side_effect=Exception("auth failed")),
    ):
        with pytest.raises(RuntimeError) as exc_info:
            init_earth_engine(project_id=None)
        msg = str(exc_info.value)
        assert "earthengine authenticate" in msg
        assert "EE_PROJECT_ID" in msg


def test_spectral_feature_bands_and_add_building_indices_mocked() -> None:
    """add_building_indices appends all 6 derived indices cleanly."""
    expected_derived = {"NDVI", "MNDWI", "NDBI", "SAVI", "IBI", "BSI"}
    assert expected_derived.issubset(set(SPECTRAL_FEATURE_BANDS))

    mock_img = MagicMock()
    mock_band = MagicMock()
    mock_band.rename.return_value = mock_band
    mock_img.normalizedDifference.return_value = mock_band
    mock_img.expression.return_value = mock_band
    mock_img.select.return_value = mock_band
    mock_img.addBands.return_value = mock_img

    result = add_building_indices(mock_img)
    assert result is mock_img
    assert mock_img.normalizedDifference.call_count == 3
    assert mock_img.expression.call_count == 3
    mock_img.addBands.assert_called_once()


def test_vectorize_binary_mask_mocked() -> None:
    """_vectorize_binary_mask smooths, vectorizes, simplifies, and filters by min_area_m2."""
    mock_mask = MagicMock()
    mock_smoothed = MagicMock()
    mock_mask.focalMode.return_value.selfMask.return_value.toInt.return_value = mock_smoothed
    mock_fc = MagicMock()
    mock_smoothed.reduceToVectors.return_value = mock_fc
    mock_fc.map.return_value.filter.return_value = mock_fc

    with patch("gee_building_identifier.detector.ee.Filter.gte") as mock_gte:
        out = _vectorize_binary_mask(mock_mask, MagicMock(), method_name="spectral_ibi")
        assert out is mock_fc
        mock_mask.focalMode.assert_called_once()
        mock_smoothed.reduceToVectors.assert_called_once()
        mock_gte.assert_called_once_with("area_m2", 100.0)


def test_save_figure_formats_and_rejects_html(tmp_path: Path) -> None:
    """save_figure supports .jpg, .png, and .svg, and rejects .html."""
    for ext in (".jpg", ".png", ".svg"):
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        out = save_figure(fig, tmp_path / f"sample{ext}", dpi=72)
        assert out.exists() and out.stat().st_size > 0

    fig, _ = plt.subplots()
    with pytest.raises(ValueError):
        save_figure(fig, tmp_path / "invalid.html")
    plt.close(fig)


def test_fetch_bandung_kecamatan_boundaries_mocked() -> None:
    """Cloud WFS boundary fetcher dissolves polygons and computes EPSG:32748 areas."""
    geojson_bytes = json.dumps(
        {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"wadmkc": "Gedebage", "wadmkk": "Kota Bandung"},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [
                            [
                                [107.68, -6.96],
                                [107.72, -6.96],
                                [107.72, -6.93],
                                [107.68, -6.93],
                                [107.68, -6.96],
                            ]
                        ],
                    },
                },
                {
                    "type": "Feature",
                    "properties": {"wadmkc": "Cicendo", "wadmkk": "Kota Bandung"},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [
                            [
                                [107.58, -6.92],
                                [107.60, -6.92],
                                [107.60, -6.90],
                                [107.58, -6.90],
                                [107.58, -6.92],
                            ]
                        ],
                    },
                },
            ],
        }
    ).encode("utf-8")

    mock_resp = MagicMock()
    mock_resp.content = geojson_bytes
    with patch("gee_building_identifier.bandung.httpx.get", return_value=mock_resp):
        gdf = fetch_bandung_kecamatan_boundaries(top_n=1)
        assert len(gdf) == 1
        assert gdf.iloc[0]["wadmkc"] == "Gedebage"
        assert gdf.iloc[0]["area_km2"] > 0


def test_cli_help_and_presets() -> None:
    """CLI --help and presets commands run cleanly without live GEE calls."""
    runner = CliRunner()
    res_help = runner.invoke(app, ["--help"])
    assert res_help.exit_code == 0
    for cmd in ("footprints", "spectral", "classify", "consensus"):
        assert cmd in res_help.stdout

    res_presets = runner.invoke(app, ["presets"])
    assert res_presets.exit_code == 0
    assert "bandung_center" in res_presets.stdout
    assert "EPSG:32748" in res_presets.stdout


def test_utm_epsg_from_lon_lat_global() -> None:
    """Automatic UTM EPSG selection works across Indonesia and global hemispheres."""
    assert utm_epsg_from_lon_lat(107.61, -6.91) == "EPSG:32748"  # Bandung
    assert utm_epsg_from_lon_lat(112.74, -7.25) == "EPSG:32749"  # Surabaya
    assert utm_epsg_from_lon_lat(139.70, 35.68) == "EPSG:32654"  # Tokyo (North)
    assert utm_epsg_from_lon_lat(-0.12, 51.50) == "EPSG:32630"   # London (North)


def test_notebooks_are_valid_json_without_html_maps() -> None:
    """All three notebooks must be valid nbformat v4 JSON without .html/folium exports."""
    nb_dir = Path(__file__).resolve().parent.parent / "notebooks"
    for nb_name in (
        "01_gee_building_identification_quickstart.ipynb",
        "02_bandung_top3_kecamatan_vector_analysis.ipynb",
        "03_universal_custom_aoi_template.ipynb",
    ):
        nb_path = nb_dir / nb_name
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert data["nbformat"] == 4
        assert data["metadata"]["kernelspec"]["name"] == "gee-building-identifier"
        sources = "\n".join("".join(c.get("source", [])) for c in data["cells"]).lower()
        assert ".html" not in sources
        assert "folium" not in sources
        has_inline_jpeg = any(
            "image/jpeg" in out.get("data", {})
            for cell in data["cells"]
            for out in cell.get("outputs", [])
        )
        assert has_inline_jpeg
