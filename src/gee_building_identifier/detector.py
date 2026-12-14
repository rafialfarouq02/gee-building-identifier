"""Core building cover and footprint identification workflows in Google Earth Engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import ee

from .config import BANDUNG_UTM_CRS, ESA_WORLDCOVER
from .datasets import (
    load_dynamic_world_built,
    load_open_buildings_temporal,
    load_open_buildings_v3,
    load_sentinel1_composite,
    load_sentinel2_composite,
)
from .indices import SPECTRAL_FEATURE_BANDS, add_building_indices


@dataclass
class FootprintIdentificationResult:
    """Result container for Method 1 (Open Buildings V3 + 2.5D Temporal)."""

    footprints: ee.FeatureCollection
    height_image: ee.Image | None
    stats: dict[str, float | int | None]


@dataclass
class SpectralBuiltupResult:
    """Result container for Method 2 (Sentinel-2 Spectral Indices + Dynamic World)."""

    composite: ee.Image
    builtup_mask: ee.Image
    builtup_vectors: ee.FeatureCollection | None
    dynamic_world_built: ee.Image
    stats: dict[str, float | int]


@dataclass
class RandomForestBuildingResult:
    """Result container for Method 3 (Random Forest Building Cover Classification)."""

    classified_image: ee.Image
    rf_vectors: ee.FeatureCollection | None
    feature_image: ee.Image
    classifier: ee.Classifier
    validation_matrix: ee.ConfusionMatrix
    metrics: dict[str, Any]


@dataclass
class ConsensusBuildingResult:
    """Result container for Method 4 (Multi-Sensor SAR + Optical + Dynamic World Fusion)."""

    consensus_mask: ee.Image
    consensus_vectors: ee.FeatureCollection
    s1_composite: ee.Image
    dw_built: ee.Image
    stats: dict[str, float | int]


def _tag_building_size_tier(feature: ee.Feature) -> ee.Feature:
    """Attach server-side ``size_class`` property based on ``area_in_meters``."""
    area = ee.Number(feature.get("area_in_meters"))
    tier = ee.Algorithms.If(
        area.lt(50),
        "small",
        ee.Algorithms.If(area.lt(200), "medium", "large"),
    )
    return feature.set("size_class", tier)


def _vectorize_binary_mask(
    binary_mask: ee.Image,
    aoi: ee.Geometry,
    method_name: str,
    label_property: str = "building_class",
    crs: str = BANDUNG_UTM_CRS,
    scale: int = 10,
    min_area_m2: float = 100.0,
    simplify_error: float = 2.0,
) -> ee.FeatureCollection:
    """Smooth a binary GEE raster mask and vectorize it into clean building polygons."""
    smoothed = (
        binary_mask.focalMode(radius=1, kernelType="square", units="pixels")
        .selfMask()
        .toInt()
    )
    raw_vectors = smoothed.reduceToVectors(
        geometry=aoi,
        crs=crs,
        scale=scale,
        geometryType="polygon",
        eightConnected=True,
        labelProperty=label_property,
        maxPixels=1e9,
        bestEffort=True,
    )
    return raw_vectors.map(
        lambda f: f.simplify(maxError=simplify_error)
        .set("area_m2", f.geometry().area(1))
        .set("method", method_name)
    ).filter(ee.Filter.gte("area_m2", min_area_m2))


def identify_buildings_from_footprints(
    aoi: ee.Geometry,
    min_confidence: float = 0.70,
    min_area_m2: float = 10.0,
    enrich_height: bool = True,
    temporal_year: int = 2023,
    compute_stats: bool = True,
) -> FootprintIdentificationResult:
    """Method 1: Identify building footprints using Google Open Buildings V3 & 2.5D Temporal."""
    footprints = load_open_buildings_v3(
        aoi=aoi,
        min_confidence=min_confidence,
        min_area_m2=min_area_m2,
    ).map(_tag_building_size_tier)

    height_image: ee.Image | None = None
    if enrich_height:
        temporal_img = load_open_buildings_temporal(aoi=aoi, year=temporal_year)
        height_image = temporal_img.select("building_height").rename("mean_height_m")
        footprints = height_image.reduceRegions(
            collection=footprints,
            reducer=ee.Reducer.mean(),
            scale=4,
            tileScale=8,
        ).map(lambda f: f.set("mean_height_m", f.get("mean")))

    stats: dict[str, float | int | None] = {}
    if compute_stats:
        aoi_area_m2 = ee.Number(aoi.area(maxError=1))
        area_stats = footprints.aggregate_stats("area_in_meters")
        count = footprints.size()
        total_fp_area = ee.Number(area_stats.get("sum"))
        mean_fp_area = ee.Number(area_stats.get("mean"))
        coverage_pct = total_fp_area.divide(aoi_area_m2).multiply(100.0)

        payload: dict[str, Any] = {
            "building_count": count,
            "small_count": footprints.filter(ee.Filter.eq("size_class", "small")).size(),
            "medium_count": footprints.filter(ee.Filter.eq("size_class", "medium")).size(),
            "large_count": footprints.filter(ee.Filter.eq("size_class", "large")).size(),
            "total_footprint_area_m2": total_fp_area,
            "aoi_area_m2": aoi_area_m2,
            "building_coverage_ratio_pct": coverage_pct,
            "mean_area_m2": mean_fp_area,
        }
        if enrich_height:
            payload["mean_height_m"] = footprints.aggregate_mean("mean_height_m")

        evaluated = ee.Dictionary(payload).getInfo()
        stats = {
            "building_count": int(evaluated.get("building_count") or 0),
            "small_count": int(evaluated.get("small_count") or 0),
            "medium_count": int(evaluated.get("medium_count") or 0),
            "large_count": int(evaluated.get("large_count") or 0),
            "total_footprint_area_m2": round(
                float(evaluated.get("total_footprint_area_m2") or 0.0), 2
            ),
            "aoi_area_m2": round(float(evaluated.get("aoi_area_m2") or 0.0), 2),
            "building_coverage_ratio_pct": round(
                float(evaluated.get("building_coverage_ratio_pct") or 0.0), 2
            ),
            "mean_area_m2": round(float(evaluated.get("mean_area_m2") or 0.0), 2),
            "mean_height_m": (
                round(float(evaluated["mean_height_m"]), 2)
                if evaluated.get("mean_height_m") is not None
                else None
            ),
        }

    return FootprintIdentificationResult(
        footprints=footprints,
        height_image=height_image,
        stats=stats,
    )


def identify_builtup_from_spectral(
    aoi: ee.Geometry,
    start_date: str = "2024-01-01",
    end_date: str = "2024-12-31",
    ibi_threshold: float = 0.05,
    ndvi_max: float = 0.25,
    mndwi_max: float = 0.0,
    vectorize: bool = True,
    min_polygon_area_m2: float = 100.0,
    crs: str = BANDUNG_UTM_CRS,
    compute_stats: bool = True,
) -> SpectralBuiltupResult:
    """Method 2: Identify built-up building cover using Sentinel-2 spectral indices & vectorize."""
    s2_sr = load_sentinel2_composite(aoi=aoi, start_date=start_date, end_date=end_date)
    composite = add_building_indices(s2_sr)
    dw_built = load_dynamic_world_built(aoi=aoi, start_date=start_date, end_date=end_date)

    builtup_mask = (
        composite.select("IBI")
        .gt(ibi_threshold)
        .And(composite.select("NDVI").lt(ndvi_max))
        .And(composite.select("MNDWI").lt(mndwi_max))
        .selfMask()
        .rename("builtup_mask")
    )

    builtup_vectors: ee.FeatureCollection | None = None
    if vectorize:
        builtup_vectors = _vectorize_binary_mask(
            binary_mask=builtup_mask,
            aoi=aoi,
            method_name="spectral_ibi",
            label_property="builtup_class",
            crs=crs,
            scale=10,
            min_area_m2=min_polygon_area_m2,
        )

    stats: dict[str, float | int] = {}
    if compute_stats:
        pixel_area = ee.Image.pixelArea()
        built_area_img = builtup_mask.unmask(0).multiply(pixel_area).rename("built_m2")
        dw_area_img = dw_built.gte(0.5).multiply(pixel_area).rename("dw_built_m2")

        reduced = (
            built_area_img.addBands(dw_area_img)
            .reduceRegion(
                reducer=ee.Reducer.sum(),
                geometry=aoi,
                scale=10,
                maxPixels=1e9,
                tileScale=4,
            )
            .getInfo()
        )
        aoi_m2 = float(aoi.area(maxError=1).getInfo())
        built_m2 = float(reduced.get("built_m2") or 0.0)
        dw_m2 = float(reduced.get("dw_built_m2") or 0.0)
        stats = {
            "aoi_area_ha": round(aoi_m2 / 10_000.0, 2),
            "spectral_builtup_area_m2": round(built_m2, 2),
            "spectral_builtup_area_ha": round(built_m2 / 10_000.0, 2),
            "spectral_builtup_pct": round((built_m2 / aoi_m2) * 100.0, 2) if aoi_m2 else 0.0,
            "dynamic_world_built_ha": round(dw_m2 / 10_000.0, 2),
            "dynamic_world_built_pct": round((dw_m2 / aoi_m2) * 100.0, 2) if aoi_m2 else 0.0,
        }
        if builtup_vectors is not None:
            vec_info = ee.Dictionary(
                {
                    "vector_polygon_count": builtup_vectors.size(),
                    "vector_builtup_area_m2": builtup_vectors.aggregate_sum("area_m2"),
                }
            ).getInfo()
            vec_area_m2 = float(vec_info.get("vector_builtup_area_m2") or 0.0)
            stats["vector_polygon_count"] = int(vec_info.get("vector_polygon_count") or 0)
            stats["vector_builtup_area_m2"] = round(vec_area_m2, 2)
            stats["vector_builtup_pct"] = (
                round((vec_area_m2 / aoi_m2) * 100.0, 2) if aoi_m2 else 0.0
            )

    return SpectralBuiltupResult(
        composite=composite,
        builtup_mask=builtup_mask,
        builtup_vectors=builtup_vectors,
        dynamic_world_built=dw_built,
        stats=stats,
    )


def train_rf_building_classifier(
    aoi: ee.Geometry,
    start_date: str = "2024-01-01",
    end_date: str = "2024-12-31",
    num_samples: int = 1200,
    n_trees: int = 100,
    use_sentinel1: bool = False,
    seed: int = 42,
    vectorize: bool = True,
    min_polygon_area_m2: float = 100.0,
    crs: str = BANDUNG_UTM_CRS,
    compute_metrics: bool = True,
) -> RandomForestBuildingResult:
    """Method 3: Train a Random Forest classifier and vectorize predicted buildings."""
    s2_sr = load_sentinel2_composite(aoi=aoi, start_date=start_date, end_date=end_date)
    feature_image = add_building_indices(s2_sr).select(SPECTRAL_FEATURE_BANDS)

    if use_sentinel1:
        s1 = load_sentinel1_composite(aoi=aoi, start_date=start_date, end_date=end_date)
        feature_image = feature_image.addBands(s1)

    high_conf_buildings = load_open_buildings_v3(aoi=aoi, min_confidence=0.75, min_area_m2=15.0)
    building_raster = (
        ee.Image(0).byte().paint(high_conf_buildings, 1).clip(aoi).rename("building_label")
    )

    worldcover_non_built = ee.Image(ESA_WORLDCOVER).select("Map").clip(aoi).neq(50)
    valid_sample_mask = building_raster.eq(1).Or(building_raster.eq(0).And(worldcover_non_built))

    label_band = building_raster.updateMask(valid_sample_mask).rename("label")
    points_per_class = max(50, num_samples // 2)

    samples = (
        feature_image.addBands(label_band)
        .stratifiedSample(
            numPoints=points_per_class,
            classBand="label",
            region=aoi,
            scale=10,
            seed=seed,
            geometries=False,
        )
        .randomColumn("random", seed=seed)
    )

    train_fc = samples.filter(ee.Filter.lt("random", 0.7))
    test_fc = samples.filter(ee.Filter.gte("random", 0.7))

    band_names = feature_image.bandNames()
    classifier = ee.Classifier.smileRandomForest(numberOfTrees=n_trees, seed=seed).train(
        features=train_fc,
        classProperty="label",
        inputProperties=band_names,
    )

    classified_image = feature_image.classify(classifier).rename("building_cover_rf").clip(aoi)
    validated = test_fc.classify(classifier)
    validation_matrix = validated.errorMatrix("label", "classification")

    rf_vectors: ee.FeatureCollection | None = None
    if vectorize:
        rf_vectors = _vectorize_binary_mask(
            binary_mask=classified_image.eq(1),
            aoi=aoi,
            method_name="random_forest",
            label_property="rf_class",
            crs=crs,
            scale=10,
            min_area_m2=min_polygon_area_m2,
        )

    metrics: dict[str, Any] = {}
    if compute_metrics:
        pixel_area = ee.Image.pixelArea()
        rf_built_m2 = (
            classified_image.eq(1)
            .multiply(pixel_area)
            .reduceRegion(
                reducer=ee.Reducer.sum(),
                geometry=aoi,
                scale=10,
                maxPixels=1e9,
                tileScale=4,
            )
            .getInfo()
        )
        aoi_m2 = float(aoi.area(maxError=1).getInfo())
        built_m2 = float(rf_built_m2.get("building_cover_rf") or 0.0)

        payload: dict[str, Any] = {
            "overall_accuracy": validation_matrix.accuracy(),
            "kappa": validation_matrix.kappa(),
            "producers_accuracy": validation_matrix.producersAccuracy(),
            "consumers_accuracy": validation_matrix.consumersAccuracy(),
            "confusion_matrix": validation_matrix.array(),
            "train_count": train_fc.size(),
            "test_count": test_fc.size(),
        }
        if rf_vectors is not None:
            payload["vector_polygon_count"] = rf_vectors.size()
            payload["vector_builtup_area_m2"] = rf_vectors.aggregate_sum("area_m2")

        eval_dict = ee.Dictionary(payload).getInfo()

        metrics = {
            "overall_accuracy": round(float(eval_dict.get("overall_accuracy") or 0.0), 4),
            "kappa": round(float(eval_dict.get("kappa") or 0.0), 4),
            "producers_accuracy": eval_dict.get("producers_accuracy"),
            "consumers_accuracy": eval_dict.get("consumers_accuracy"),
            "confusion_matrix": eval_dict.get("confusion_matrix"),
            "train_count": int(eval_dict.get("train_count") or 0),
            "test_count": int(eval_dict.get("test_count") or 0),
            "rf_builtup_area_ha": round(built_m2 / 10_000.0, 2),
            "rf_builtup_pct": round((built_m2 / aoi_m2) * 100.0, 2) if aoi_m2 else 0.0,
        }
        if rf_vectors is not None:
            vec_area_m2 = float(eval_dict.get("vector_builtup_area_m2") or 0.0)
            metrics["vector_polygon_count"] = int(eval_dict.get("vector_polygon_count") or 0)
            metrics["vector_builtup_area_m2"] = round(vec_area_m2, 2)
            metrics["vector_builtup_pct"] = (
                round((vec_area_m2 / aoi_m2) * 100.0, 2) if aoi_m2 else 0.0
            )

    return RandomForestBuildingResult(
        classified_image=classified_image,
        rf_vectors=rf_vectors,
        feature_image=feature_image,
        classifier=classifier,
        validation_matrix=validation_matrix,
        metrics=metrics,
    )


def identify_buildings_sar_optical_consensus(
    aoi: ee.Geometry,
    start_date: str = "2024-01-01",
    end_date: str = "2024-12-31",
    vv_threshold: float = -6.0,
    ibi_threshold: float = 0.04,
    dw_threshold: float = 0.55,
    ndvi_max: float = 0.35,
    min_polygon_area_m2: float = 100.0,
    crs: str = BANDUNG_UTM_CRS,
    compute_stats: bool = True,
) -> ConsensusBuildingResult:
    """Method 4: Multi-sensor SAR + Optical + Dynamic World consensus building vectorization."""
    s1 = load_sentinel1_composite(aoi=aoi, start_date=start_date, end_date=end_date)
    s2_sr = load_sentinel2_composite(aoi=aoi, start_date=start_date, end_date=end_date)
    s2_indices = add_building_indices(s2_sr)
    dw_built = load_dynamic_world_built(aoi=aoi, start_date=start_date, end_date=end_date)

    # Gate SAR backscatter with NDVI < ndvi_max to prevent forested hillslope false positives
    sar_signal = s1.select("VV").gt(vv_threshold).And(s2_indices.select("NDVI").lt(ndvi_max))
    ibi_signal = s2_indices.select("IBI").gt(ibi_threshold)
    dw_signal = dw_built.gt(dw_threshold)

    consensus_mask = sar_signal.add(ibi_signal).add(dw_signal).gte(2).selfMask().rename("consensus")

    raw_vectors = _vectorize_binary_mask(
        binary_mask=consensus_mask,
        aoi=aoi,
        method_name="sar_optical_consensus",
        label_property="consensus_class",
        crs=crs,
        scale=10,
        min_area_m2=min_polygon_area_m2,
    )

    enriched_vectors = (
        s1.select("VV")
        .addBands(dw_built.rename("dw_prob"))
        .reduceRegions(
            collection=raw_vectors,
            reducer=ee.Reducer.mean(),
            scale=10,
            tileScale=4,
        )
        .map(
            lambda f: f.set(
                "structure_tier",
                ee.Algorithms.If(
                    ee.Number(f.get("VV")).gte(-6.0),
                    "dense_or_tall",
                    "low_or_moderate",
                ),
            )
        )
    )

    stats: dict[str, float | int] = {}
    if compute_stats:
        aoi_m2 = float(aoi.area(maxError=1).getInfo())
        dense_fc = enriched_vectors.filter(ee.Filter.eq("structure_tier", "dense_or_tall"))
        low_fc = enriched_vectors.filter(ee.Filter.eq("structure_tier", "low_or_moderate"))
        summary = ee.Dictionary(
            {
                "vector_polygon_count": enriched_vectors.size(),
                "dense_tall_count": dense_fc.size(),
                "low_moderate_count": low_fc.size(),
                "vector_builtup_area_m2": enriched_vectors.aggregate_sum("area_m2"),
                "mean_sar_vv_db": enriched_vectors.aggregate_mean("VV"),
            }
        ).getInfo()

        vec_area_m2 = float(summary.get("vector_builtup_area_m2") or 0.0)
        stats = {
            "vector_polygon_count": int(summary.get("vector_polygon_count") or 0),
            "dense_tall_count": int(summary.get("dense_tall_count") or 0),
            "low_moderate_count": int(summary.get("low_moderate_count") or 0),
            "vector_builtup_area_m2": round(vec_area_m2, 2),
            "vector_builtup_pct": round((vec_area_m2 / aoi_m2) * 100.0, 2) if aoi_m2 else 0.0,
            "mean_sar_vv_db": round(float(summary.get("mean_sar_vv_db") or 0.0), 2),
        }

    return ConsensusBuildingResult(
        consensus_mask=consensus_mask,
        consensus_vectors=enriched_vectors,
        s1_composite=s1,
        dw_built=dw_built,
        stats=stats,
    )


def evaluate_mask_against_open_buildings(
    aoi: ee.Geometry,
    predicted_mask: ee.Image,
    min_confidence: float = 0.70,
    scale: int = 10,
) -> dict[str, float]:
    """Compute exact pixel-level accuracy metrics against Google Open Buildings V3 at 10 m."""
    ref_buildings = load_open_buildings_v3(aoi=aoi, min_confidence=min_confidence, min_area_m2=10.0)
    ref_raster = ee.Image(0).byte().paint(ref_buildings, 1).clip(aoi).eq(1)
    pred = predicted_mask.unmask(0).eq(1).clip(aoi)

    tp_img = pred.And(ref_raster).rename("tp")
    fp_img = pred.And(ref_raster.Not()).rename("fp")
    fn_img = pred.Not().And(ref_raster).rename("fn")
    tn_img = pred.Not().And(ref_raster.Not()).rename("tn")

    counts = (
        ee.Image.cat([tp_img, fp_img, fn_img, tn_img])
        .reduceRegion(
            reducer=ee.Reducer.sum(),
            geometry=aoi,
            scale=scale,
            maxPixels=1e9,
            tileScale=4,
        )
        .getInfo()
    )

    tp = float(counts.get("tp") or 0.0)
    fp = float(counts.get("fp") or 0.0)
    fn = float(counts.get("fn") or 0.0)
    tn = float(counts.get("tn") or 0.0)
    total = tp + fp + fn + tn

    oa = (tp + tn) / total if total else 0.0
    pe = (
        ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (total * total)
        if total
        else 0.0
    )
    kappa = (oa - pe) / (1.0 - pe) if (1.0 - pe) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * precision * recall) / (precision + recall) if (precision + recall) else 0.0

    return {
        "overall_accuracy": round(oa, 4),
        "kappa": round(kappa, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "tp_pixels": int(tp),
        "fp_pixels": int(fp),
        "fn_pixels": int(fn),
        "tn_pixels": int(tn),
    }
