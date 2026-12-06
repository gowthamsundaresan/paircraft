"""Corrected-axis retrospective feature extraction for Oxford MagLOV2 ODMR spectra."""

from __future__ import annotations

import warnings
from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from math import isfinite, log, sqrt
from pathlib import Path
from statistics import median, stdev
from typing import Final, cast
from zipfile import ZipFile

import numpy as np
import scipy
from numpy.lib import format as npy_format
from numpy.typing import NDArray
from scipy.optimize import OptimizeWarning, curve_fit

from paircraft import __version__
from paircraft.design.maglov2_odmr_conformance import build_maglov2_odmr_axis_conformance
from paircraft.experiments import oxford_odmr as oxford_odmr_module
from paircraft.experiments.oxford_odmr import (
    PROVIDER_RECORD_SHA256,
    OxfordOdmrAcquisition,
    load_oxford_maglov2_odmr,
)
from paircraft.sweeps.storage import canonical_sha256, publish_canonical_json_once, read_regular

FloatArray = NDArray[np.float64]

_SCHEMA: Final = "paircraft-maglov2-odmr-retrospective-features-v1"
_METADATA_SHA256: Final = "a8f579e2335b3cb5400a326f657527082ad73cbc8d2e1f264c628ef1ceabe48e"
_PANEL_D_NOTEBOOK_SHA256: Final = "70b7ed442302a812c0c684f79d686a85d3a136e8f7d049cbd12272130c3029cf"
_PANEL_E_NOTEBOOK_SHA256: Final = "6ddf8d419d7f1ab730627f788e3040dd5e55c8b643ddc5ce40415eb61190fb6b"
_PANEL_D_CACHE_SHA256: Final = "6277a55c9d8f0d37f809426b0d09af0abb6b2e17c34dcf7407a031e1d7568edf"
_UTILS_SHA256: Final = "fa75c1d898276c7f9b5aa4f8b0d2481fbd8a489e56bfc81ab1fc85ac68957e2d"
_SOURCE: Final = "https://doi.org/10.25446/oxford.30344995.v3"
_CLAIM_BOUNDARY: Final = (
    "Outcome-exposed retrospective reprocessing of processed Oxford MagLOV2 ODMR spectra. "
    "Features are protocol-dependent diagnostics, not a calibrated Hamiltonian, intrinsic T2, "
    "biological uncertainty, sub-mT response, initial-spin-state measurement, prospective test, "
    "or oracle calibration datum."
)
_REFERENCE_SLOPE_HZ_PER_TESLA: Final = 28.0e9
_AUTHOR_CODE_B0_BAND_HALF_WIDTH_TESLA: Final = 0.00025
_FIT_MAX_EVALUATIONS: Final = 100_000


def run_maglov2_odmr_feature_audit(
    *,
    input_root: Path,
    provider_record_path: Path,
    metadata_path: Path,
    panel_d_notebook_path: Path,
    panel_e_notebook_path: Path,
    panel_d_cache_path: Path,
    output_root: Path,
) -> tuple[Path, dict[str, object]]:
    """Authenticate, reprocess, and publish the corrected retrospective ODMR features."""

    report = build_maglov2_odmr_feature_audit(
        input_root=input_root,
        provider_record_path=provider_record_path,
        metadata_path=metadata_path,
        panel_d_notebook_path=panel_d_notebook_path,
        panel_e_notebook_path=panel_e_notebook_path,
        panel_d_cache_path=panel_d_cache_path,
    )
    digest = cast(str, report["result_sha256"])
    destination = publish_canonical_json_once(
        output_root / f"maglov2-odmr-features-{digest}.json", report
    )
    return destination, report


def build_maglov2_odmr_feature_audit(
    *,
    input_root: Path,
    provider_record_path: Path,
    metadata_path: Path,
    panel_d_notebook_path: Path,
    panel_e_notebook_path: Path,
    panel_d_cache_path: Path,
) -> dict[str, object]:
    """Build the authenticated corrected-axis feature report."""

    source_hashes = _authenticate_supporting_sources(
        metadata_path,
        panel_d_notebook_path,
        panel_e_notebook_path,
        panel_d_cache_path,
        input_root / "59258276_utils.py",
    )
    source_hashes["provider_record"] = {
        "filename": provider_record_path.name,
        "sha256": PROVIDER_RECORD_SHA256,
    }
    axis_report = build_maglov2_odmr_axis_conformance(metadata_path, panel_e_notebook_path)
    acquisitions = load_oxford_maglov2_odmr(input_root, provider_record_path)
    panel_d = next(item for item in acquisitions if item.spec.panel == "figure_1d")
    panel_e = tuple(item for item in acquisitions if item.spec.panel == "figure_1e")

    frequency_hz = np.linspace(805.920e6, 405.920e6, 100, dtype=np.float64)
    corrected_frequency_hz = frequency_hz[5:-5]
    remapped_frequency_hz = np.linspace(805.920e6, 405.920e6, 90, dtype=np.float64)

    panel_d_result = _analyze_panel_d(panel_d, frequency_hz, panel_d_cache_path)
    panel_e_results = _analyze_panel_e(panel_e, corrected_frequency_hz, remapped_frequency_hz)
    analysis_contract = _analysis_contract()
    payload: dict[str, object] = {
        "schema_version": _SCHEMA,
        "claim_boundary": _CLAIM_BOUNDARY,
        "source": _SOURCE,
        "algorithm_identifier": "paircraft.design.maglov2_odmr_features",
        "algorithm_version": __version__,
        "implementation_identity": {
            "feature_module_sha256": _module_sha256(Path(__file__)),
            "ingestion_module_sha256": _module_sha256(Path(oxford_odmr_module.__file__)),
            "analysis_contract_sha256": canonical_sha256(analysis_contract),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
        },
        "source_artifacts": source_hashes,
        "acquisition_manifest": [_acquisition_identity(item) for item in acquisitions],
        "axis_conformance_result_sha256": axis_report["result_sha256"],
        "analysis_contract": analysis_contract,
        "source_count": {
            "figure_1d_selected_spectra": 1,
            "figure_1e_positions": 5,
            "figure_1e_technical_sweeps": 20,
            "biological_preparations": "unresolved",
        },
        "figure_1d": panel_d_result,
        "figure_1e": panel_e_results,
        "qbi_guidance": _qbi_guidance(),
        "forward_model_readiness": "still_refused",
        "plain_english_summary": _plain_english(panel_e_results),
    }
    payload["result_sha256"] = canonical_sha256(payload)
    return payload


def _acquisition_identity(acquisition: OxfordOdmrAcquisition) -> dict[str, object]:
    spec = acquisition.spec
    return {
        "panel": spec.panel,
        "position_millimetres": spec.position_millimetres,
        "technical_sweep_index": spec.technical_sweep_index,
        "figshare_file_id": spec.figshare_file_id,
        "provider_path": spec.provider_path,
        "local_filename": spec.local_filename,
        "trace_rows": spec.trace_rows,
        "sha256": spec.sha256,
        "metadata_b0_tesla": spec.metadata_b0_tesla,
        "notebook_b0_tesla": spec.notebook_b0_tesla,
        "processing_level": acquisition.processing_level,
        "independence_status": acquisition.independence_status,
    }


def _authenticate_supporting_sources(
    metadata_path: Path,
    panel_d_notebook_path: Path,
    panel_e_notebook_path: Path,
    panel_d_cache_path: Path,
    utils_path: Path,
) -> dict[str, object]:
    expected = (
        ("metadata", metadata_path, _METADATA_SHA256),
        ("figure_1d_notebook", panel_d_notebook_path, _PANEL_D_NOTEBOOK_SHA256),
        ("figure_1e_notebook", panel_e_notebook_path, _PANEL_E_NOTEBOOK_SHA256),
        ("figure_1d_detrending_cache", panel_d_cache_path, _PANEL_D_CACHE_SHA256),
        ("deposited_processing_operators", utils_path, _UTILS_SHA256),
    )
    records: dict[str, object] = {}
    for label, path, digest in expected:
        raw = read_regular(path, label)
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"{label} does not match its frozen Oxford v3 member")
        records[label] = {"filename": path.name, "sha256": digest}
    return records


def _module_sha256(path: Path) -> str:
    return sha256(read_regular(path, "Paircraft implementation module")).hexdigest()


def _analysis_contract() -> dict[str, object]:
    return {
        "outcome_access": "retrospective_outcome_exposed",
        "internal_units": {
            "frequency": "Hz",
            "magnetic_flux_density_scalar_control": "T",
            "frequency_field_slope": "Hz/T",
            "detrended_amplitude": "percentage_point",
        },
        "figure_1d_operator": (
            "detrend each deposited cell row with edge biexponential excluding indices 30:70, "
            "filter rows outside (-100,100) percentage points, then average eligible rows"
        ),
        "figure_1e_operator": (
            "equal-weight four cell-row means, trim acquisition axis and signal [5:-5], fit edge "
            "biexponential excluding indices 10:80, preserve percent residual, normalize only "
            "for line-shape fitting"
        ),
        "shape_models": ["lorentzian_fwhm_parameterized", "gaussian_fwhm_parameterized"],
        "fit_policy": {
            "maximum_evaluations": _FIT_MAX_EVALUATIONS,
            "centre": "strictly within retained acquisition axis",
            "fwhm": "greater than one acquisition bin and less than retained span",
            "boundary_parameters": "refuse",
            "nonfinite_or_zero_range": "refuse",
        },
        "reference_diagnostic": {
            "slope_hz_per_tesla": _REFERENCE_SLOPE_HZ_PER_TESLA,
            "author_code_b0_band_half_width_tesla": _AUTHOR_CODE_B0_BAND_HALF_WIDTH_TESLA,
            "frequency_band_half_width_hz": 7.0e6,
            "band_statistical_meaning": "not_reported",
            "status": "author_code_reference_band_not_calibrated_uncertainty",
        },
        "independence": {
            "cell_rows": "nested_descriptive_only",
            "four_sweeps": "technical_repeat_descriptive_only",
            "biological_preparations": "unresolved",
        },
    }


def _analyze_panel_d(
    acquisition: OxfordOdmrAcquisition, frequency_hz: FloatArray, cache_path: Path
) -> dict[str, object]:
    detrended_rows: list[FloatArray] = []
    for trace in acquisition.time_traces:
        residual = _percent_residual(trace, 30, 70)
        if residual is not None and bool(np.all((residual < 100.0) & (residual > -100.0))):
            detrended_rows.append(residual)
    if not detrended_rows:
        raise ValueError("Figure 1d detrending retained no processed cell rows")
    recomputed = np.asarray(detrended_rows, dtype=np.float64)
    cached = _load_panel_d_cache(cache_path)
    recomputed_mean = np.mean(recomputed, axis=0)
    cached_mean = np.mean(cached, axis=0)
    line_shape = _normalize_line_shape(recomputed_mean)
    fits = _fit_both(frequency_hz, line_shape)
    return {
        "estimand": "separate_single_selected_spectrum_diagnostic",
        "illumination_led_intensity_source_value": 0.05,
        "input_cell_rows": acquisition.spec.trace_rows,
        "recomputed_eligible_cell_rows": int(recomputed.shape[0]),
        "deposited_cache_rows": int(cached.shape[0]),
        "row_identity_status": "unavailable_after_deposited_filtering",
        "aggregate_cache_conformance": {
            "status": "failed_exact_reproduction_diagnostic_only",
            "rmse_percentage_point": _rmse(recomputed_mean, cached_mean),
            "maximum_absolute_error_percentage_point": float(
                np.max(np.abs(recomputed_mean - cached_mean))
            ),
        },
        "pre_normalization_peak_to_peak_percentage_point": float(np.ptp(recomputed_mean)),
        "pre_normalization_signed_peak_from_edge_median_percentage_point": (
            _signed_peak_from_edges(recomputed_mean)
        ),
        "fits": fits,
        "model_disagreement": _model_disagreement(fits),
        "cell_row_spread_status": "descriptive_within_one_selected_acquisition_only",
        "pooling_status": "forbidden_with_figure_1e_without_discrepancy_model",
    }


def _analyze_panel_e(
    acquisitions: tuple[OxfordOdmrAcquisition, ...],
    corrected_frequency_hz: FloatArray,
    remapped_frequency_hz: FloatArray,
) -> list[dict[str, object]]:
    grouped: dict[int, list[OxfordOdmrAcquisition]] = defaultdict(list)
    for acquisition in acquisitions:
        position = acquisition.spec.position_millimetres
        if position is None:
            raise ValueError("Figure 1e acquisition lacks its magnet position")
        grouped[position].append(acquisition)
    results: list[dict[str, object]] = []
    for position in sorted(grouped):
        sweeps = sorted(
            grouped[position], key=lambda item: cast(int, item.spec.technical_sweep_index)
        )
        if len(sweeps) != 4:
            raise ValueError("Figure 1e requires exactly four technical sweeps per position")
        means = np.asarray([np.mean(item.time_traces, axis=0) for item in sweeps])
        group_trace = np.mean(means, axis=0)[5:-5]
        residual = _percent_residual(group_trace, 10, 80)
        if residual is None:
            raise ValueError("Figure 1e group detrending failed")
        shape = _normalize_line_shape(residual)
        corrected_fits = _fit_both(corrected_frequency_hz, shape)
        remapped_fits = _fit_both(remapped_frequency_hz, shape)
        technical = [_analyze_panel_e_sweep(item, corrected_frequency_hz) for item in sweeps]
        notebook_b0 = sweeps[0].spec.notebook_b0_tesla
        if notebook_b0 is None:
            raise ValueError("Figure 1e notebook B0 scalar is missing")
        reference_hz = _REFERENCE_SLOPE_HZ_PER_TESLA * notebook_b0
        results.append(
            {
                "position_millimetres": position,
                "metadata_b0_tesla": sweeps[0].spec.metadata_b0_tesla,
                "notebook_measured_b0_tesla": notebook_b0,
                "b0_provenance_status": "conflicting_scalars_preserved_no_vector_or_covariance",
                "technical_sweep_count": 4,
                "cell_rows_by_sweep": [item.spec.trace_rows for item in sweeps],
                "pre_normalization_peak_to_peak_percentage_point": float(np.ptp(residual)),
                "pre_normalization_signed_peak_from_edge_median_percentage_point": (
                    _signed_peak_from_edges(residual)
                ),
                "corrected_axis_fits": corrected_fits,
                "corrected_axis_model_disagreement": _model_disagreement(corrected_fits),
                "remapped_axis_fits": remapped_fits,
                "axis_sensitivity": _axis_sensitivity(corrected_fits, remapped_fits),
                "technical_sweep_features": technical,
                "technical_repeat_summary": _technical_summary(technical),
                "reference_frequency_hz": reference_hz,
                "author_code_reference_band_half_width_hz": 7.0e6,
                "reference_residuals": _reference_residuals(corrected_fits, reference_hz),
            }
        )
    return results


def _analyze_panel_e_sweep(
    acquisition: OxfordOdmrAcquisition, corrected_frequency_hz: FloatArray
) -> dict[str, object]:
    trace = np.mean(acquisition.time_traces, axis=0)[5:-5]
    residual = _percent_residual(trace, 10, 80)
    if residual is None:
        return {
            "technical_sweep_index": acquisition.spec.technical_sweep_index,
            "status": "refused_baseline_fit",
            "fits": {},
        }
    return {
        "technical_sweep_index": acquisition.spec.technical_sweep_index,
        "status": "accepted_conditional_diagnostic",
        "pre_normalization_peak_to_peak_percentage_point": float(np.ptp(residual)),
        "pre_normalization_signed_peak_from_edge_median_percentage_point": (
            _signed_peak_from_edges(residual)
        ),
        "fits": _fit_both(corrected_frequency_hz, _normalize_line_shape(residual)),
    }


def _percent_residual(y: FloatArray, use_start: int, use_end: int) -> FloatArray | None:
    x = np.arange(y.size, dtype=np.float64)

    def biexponential(
        value: FloatArray, a: float, b: float, c: float, d: float, e: float
    ) -> FloatArray:
        return a * np.exp(-b * value) + c + d * np.exp(-e * value)

    selected = np.ones(y.size, dtype=np.bool_)
    selected[use_start:use_end] = False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", OptimizeWarning)
            parameters, _ = curve_fit(
                biexponential,
                x[selected],
                y[selected],
                p0=(float(y[0]), 0.1, float(y[0]), float(y[0]), 0.001),
                maxfev=_FIT_MAX_EVALUATIONS,
            )
    except (RuntimeError, ValueError, FloatingPointError, OptimizeWarning):
        return None
    baseline = np.asarray(biexponential(x, *parameters), dtype=np.float64)
    if not np.isfinite(baseline).all() or np.any(np.abs(baseline) < 1e-12):
        return None
    residual = 100.0 * (y / baseline - 1.0)
    return residual if np.isfinite(residual).all() else None


def _normalize_line_shape(residual: FloatArray) -> FloatArray:
    span = float(np.ptp(residual))
    if not isfinite(span) or span <= 0.0:
        raise ValueError("ODMR residual has no finite line-shape range")
    return np.asarray((residual - np.min(residual)) / span, dtype=np.float64)


def _fit_both(frequency_hz: FloatArray, line_shape: FloatArray) -> dict[str, object]:
    return {
        "lorentzian": fit_odmr_line_shape("lorentzian", frequency_hz, line_shape),
        "gaussian": fit_odmr_line_shape("gaussian", frequency_hz, line_shape),
    }


def _model_disagreement(fits: dict[str, object]) -> dict[str, object]:
    lorentzian = cast(dict[str, object], fits["lorentzian"])
    gaussian = cast(dict[str, object], fits["gaussian"])
    if (
        lorentzian.get("status") != "accepted_retrospective_feature"
        or gaussian.get("status") != "accepted_retrospective_feature"
    ):
        return {"status": "refused_missing_paired_fit"}
    lorentzian_width = cast(float, lorentzian["effective_fwhm_hz"])
    gaussian_width = cast(float, gaussian["effective_fwhm_hz"])
    return {
        "status": "accepted_conditional_diagnostic",
        "absolute_centre_difference_hz": abs(
            cast(float, lorentzian["centre_hz"]) - cast(float, gaussian["centre_hz"])
        ),
        "absolute_fwhm_difference_hz": abs(lorentzian_width - gaussian_width),
        "lorentzian_over_gaussian_fwhm_ratio": lorentzian_width / gaussian_width,
    }


def _signed_peak_from_edges(residual: FloatArray) -> float:
    edge_count = min(10, residual.size // 4)
    edge_median = float(median([*residual[:edge_count], *residual[-edge_count:]]))
    peak_index = int(np.argmax(np.abs(residual - edge_median)))
    return float(residual[peak_index] - edge_median)


def fit_odmr_line_shape(model: str, frequency_hz: FloatArray, y: FloatArray) -> dict[str, object]:
    """Fit one bounded normalized line shape and apply the frozen acceptance gates."""

    if model not in {"lorentzian", "gaussian"}:
        raise ValueError("ODMR line-shape model is unsupported")
    if frequency_hz.ndim != 1 or y.shape != frequency_hz.shape or frequency_hz.size < 4:
        raise ValueError("ODMR line-shape inputs must be aligned one-dimensional arrays")
    if not np.isfinite(frequency_hz).all() or not np.isfinite(y).all():
        raise ValueError("ODMR line-shape inputs must be finite")
    low = float(np.min(frequency_hz))
    high = float(np.max(frequency_hz))
    step = float(np.min(np.abs(np.diff(frequency_hz))))
    span = high - low

    def function(
        x: FloatArray, offset: float, amplitude: float, centre: float, fwhm: float
    ) -> FloatArray:
        scaled = (x - centre) / fwhm
        if model == "lorentzian":
            return offset + amplitude / (1.0 + 4.0 * np.square(scaled))
        return offset + amplitude * np.exp(-4.0 * log(2.0) * np.square(scaled))

    initial = (float(np.min(y)), float(np.ptp(y)), float(frequency_hz[np.argmax(y)]), span / 4.0)
    lower = (-1.0, 0.0, low, step)
    upper = (1.0, 2.0, high, span)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", OptimizeWarning)
            parameters, covariance = curve_fit(
                function,
                frequency_hz,
                y,
                p0=initial,
                bounds=(lower, upper),
                method="trf",
                x_scale=(1.0, 1.0, 1.0e8, 1.0e8),
                max_nfev=_FIT_MAX_EVALUATIONS,
            )
    except (RuntimeError, ValueError, FloatingPointError, OptimizeWarning) as error:
        return {"status": "refused_fit_failure", "reason": type(error).__name__}
    offset, amplitude, centre, fwhm = (float(value) for value in parameters)
    prediction = np.asarray(function(frequency_hz, *parameters), dtype=np.float64)
    margin = 1e-6
    boundary = any(
        abs(value - lo) <= margin * max(1.0, abs(lo), abs(hi))
        or abs(value - hi) <= margin * max(1.0, abs(lo), abs(hi))
        for value, lo, hi in zip(parameters, lower, upper, strict=True)
    )
    if (
        boundary
        or not np.isfinite(prediction).all()
        or not low < centre < high
        or not step < fwhm < span
    ):
        return {"status": "refused_fit_gate"}
    residual = y - prediction
    lower_residual = residual[frequency_hz < centre]
    upper_residual = residual[frequency_hz > centre]
    symmetry = (
        abs(float(np.mean(lower_residual)) - float(np.mean(upper_residual)))
        if lower_residual.size and upper_residual.size
        else float("nan")
    )
    covariance_diagonal = np.diag(covariance)
    covariance_parameters = (
        ("normalized_offset", "1^2"),
        ("normalized_amplitude", "1^2"),
        ("centre_hz", "Hz^2"),
        ("effective_fwhm_hz", "Hz^2"),
    )
    return {
        "status": "accepted_retrospective_feature",
        "centre_hz": centre,
        "effective_fwhm_hz": fwhm,
        "normalized_amplitude": amplitude,
        "normalized_offset": offset,
        "rmse_normalized": _rmse(y, prediction),
        "residual_half_mean_difference": symmetry,
        "fit_covariance_diagonal": [
            {"parameter": parameter, "squared_unit": unit, "value": float(value)}
            for (parameter, unit), value in zip(
                covariance_parameters, covariance_diagonal, strict=True
            )
        ],
        "covariance_status": (
            "conditional_optimizer_diagnostic_using_residual_scaled_covariance_and_"
            "independent_equal_weight_points_not_measurement_uncertainty"
        ),
    }


def _axis_sensitivity(
    corrected: dict[str, object], remapped: dict[str, object]
) -> dict[str, object]:
    result: dict[str, object] = {}
    for model in ("lorentzian", "gaussian"):
        left = cast(dict[str, object], corrected[model])
        right = cast(dict[str, object], remapped[model])
        if (
            left.get("status") != "accepted_retrospective_feature"
            or right.get("status") != "accepted_retrospective_feature"
        ):
            result[model] = {"status": "refused_missing_paired_fit"}
            continue
        result[model] = {
            "status": "accepted_axis_only_diagnostic",
            "centre_shift_hz": cast(float, right["centre_hz"]) - cast(float, left["centre_hz"]),
            "fwhm_ratio_remapped_over_corrected": cast(float, right["effective_fwhm_hz"])
            / cast(float, left["effective_fwhm_hz"]),
        }
    return result


def _technical_summary(rows: list[dict[str, object]]) -> dict[str, object]:
    output: dict[str, object] = {
        "status": "technical_repeat_descriptive_only",
        "independent_biological_replicates": "unresolved",
    }
    for model in ("lorentzian", "gaussian"):
        features: list[dict[str, object]] = []
        for row in rows:
            fits = row.get("fits")
            if isinstance(fits, dict) and isinstance(fits.get(model), dict):
                feature = cast(dict[str, object], fits[model])
                if feature.get("status") == "accepted_retrospective_feature":
                    features.append(feature)
        centres = [cast(float, item["centre_hz"]) for item in features]
        widths = [cast(float, item["effective_fwhm_hz"]) for item in features]
        output[model] = {
            "accepted_sweep_count": len(features),
            "centre_hz": _descriptive(centres),
            "effective_fwhm_hz": _descriptive(widths),
        }
    return output


def _descriptive(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    return {
        "median": median(values),
        "minimum": min(values),
        "maximum": max(values),
        "sample_standard_deviation": stdev(values) if len(values) > 1 else 0.0,
    }


def _reference_residuals(fits: dict[str, object], reference_hz: float) -> dict[str, object]:
    result: dict[str, object] = {}
    for model, raw in fits.items():
        feature = cast(dict[str, object], raw)
        if feature.get("status") == "accepted_retrospective_feature":
            result[model] = {
                "centre_minus_reference_hz": cast(float, feature["centre_hz"]) - reference_hz,
                "author_code_reference_band_half_width_hz": 7.0e6,
            }
        else:
            result[model] = {"status": "refused_missing_fit"}
    return result


def _load_panel_d_cache(path: Path) -> FloatArray:
    raw = read_regular(path, "Oxford Figure 1d detrending cache")
    if sha256(raw).hexdigest() != _PANEL_D_CACHE_SHA256:
        raise ValueError("Oxford Figure 1d cache does not match its frozen member")
    with ZipFile(BytesIO(raw)) as archive:
        if archive.namelist() != ["detrended.npy"]:
            raise ValueError("Oxford Figure 1d cache members are unexpected")
        info = archive.getinfo("detrended.npy")
        if info.file_size > 4 * 1024 * 1024:
            raise ValueError("Oxford Figure 1d cache exceeds its safety ceiling")
        with archive.open("detrended.npy") as member:
            version = npy_format.read_magic(member)
            if version != (1, 0):
                raise ValueError("Oxford Figure 1d cache uses an unsupported NPY version")
            shape, fortran, dtype = npy_format.read_array_header_1_0(member)
        if shape != (280, 100) or fortran or dtype != np.dtype("<f8") or dtype.hasobject:
            raise ValueError("Oxford Figure 1d cache header contradicts its numeric schema")
        with archive.open("detrended.npy") as member:
            values = np.asarray(npy_format.read_array(member, allow_pickle=False), dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Oxford Figure 1d cache contains non-finite values")
    return values


def _qbi_guidance() -> dict[str, object]:
    return {
        "public_data_value": (
            "Tests authenticated frequency-axis handling, nested technical-repeat analysis, and "
            "protocol-dependent resonance-feature extraction at roughly 19-24 mT."
        ),
        "cannot_resolve": [
            "sub-mT magnetic-field-effect response",
            "initial radical-pair spin state",
            "complete MagLOV2 forward-model readiness",
            "biological preparation variability",
        ],
        "request": [
            "per-acquisition frequency schedule and measured timestamps",
            "full measured B0 vector and covariance rather than scalar position annotations",
            "RF B1 or power at the sample plus power sweeps",
            "preparation, field-of-view, acquisition, and technical-repeat identifiers",
            "raw or losslessly processed spectra with row-to-ROI provenance",
            "detrending and fit definitions with covariance and rejected-row identities",
            "matched illumination, temperature, oxygen, medium, and construct batch",
        ],
        "sample_size_status": "not_recommended_without_independent_preparations_and_discrepancy",
    }


def _plain_english(rows: list[dict[str, object]]) -> str:
    accepted = sum(
        1
        for row in rows
        for raw in cast(dict[str, object], row["corrected_axis_fits"]).values()
        if cast(dict[str, object], raw).get("status") == "accepted_retrospective_feature"
    )
    return (
        f"Corrected-axis reprocessing produced {accepted} accepted group-level shape fits across "
        "five outcome-exposed 19-24 mT positions, while keeping cells and four sweeps nested and "
        "retaining the conflicting B0 annotations. These features test the analysis pipeline and "
        "sharpen the QBI ODMR metadata request; they do not calibrate the sub-mT MagLOV2 forward "
        "model, establish the birth spin state, or provide biological uncertainty."
    )


def _rmse(left: FloatArray, right: FloatArray) -> float:
    return float(sqrt(float(np.mean(np.square(left - right)))))
