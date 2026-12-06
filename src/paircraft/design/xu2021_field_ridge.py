"""Field-only Xu 2021 rate/optical-scale ridge audit."""

from __future__ import annotations

import json
from collections.abc import Callable
from math import sqrt
from pathlib import Path
from typing import Final, cast

import numpy as np
from numpy.typing import NDArray

from paircraft.experiments.published import PublishedObservable, PublishedSeries
from paircraft.spin.xu2021 import Xu2021Figure4Specification, solve_xu2021_reaction_yield
from paircraft.sweeps.storage import (
    canonical_sha256,
    publish_canonical_json_once,
    read_regular,
)

_SCHEMA: Final = "paircraft-xu2021-field-ridge-audit-v1"
_DIRECT_MODEL_ID: Final = "xu2021-integrated-forward-yield-direct-v1"
_SCALED_MODEL_ID: Final = "xu2021-integrated-forward-yield-scaled-v1"
_LOG_RATE_GRID: Final[tuple[float, float, float]] = (5.0, 7.0, 9.0)
_LOG_SCALE_DOMAIN: Final[tuple[float, float]] = (-2.0, 2.0)
_FINITE_DIFFERENCE_DECADES: Final = 0.02
_FIFTY_MICROTESLA: Final = 50e-6
_CLAIM_BOUNDARY: Final = (
    "Retrospective deterministic geometry audit of the processed ErCry4 WT pH 8 mean field "
    "curve. It assumes the Xu integrated forward yield maps either directly or through one fitted "
    "dimensionless amplitude to fractional 530-nm absorbance. It has no empirical likelihood, "
    "posterior, sample-size result, low-field calibration, or prospective predictive claim."
)

YieldEvaluator = Callable[[float, float, float], float]
FloatArray = NDArray[np.float64]


def _forward_yield(field_tesla: float, back: float, forward: float) -> float:
    return solve_xu2021_reaction_yield(field_tesla, back, forward).forward_yield


def _authenticate_conformance(path: Path) -> dict[str, object]:
    raw = read_regular(path, "Xu Figure 4 conformance report")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("Xu conformance report is not valid JSON") from error
    if not isinstance(value, dict):
        raise ValueError("Xu conformance report must contain one object")
    report = cast(dict[str, object], value)
    result_sha256 = report.get("result_sha256")
    payload = {key: item for key, item in report.items() if key != "result_sha256"}
    if not isinstance(result_sha256, str) or result_sha256 != canonical_sha256(payload):
        raise ValueError("Xu conformance report content identity is invalid")
    if path.name != f"xu2021-figure4-conformance-{result_sha256}.json":
        raise ValueError("Xu conformance report filename contradicts its content identity")
    if report.get("overall_conformance") is not True:
        raise ValueError("Xu field ridge audit requires passing Figure 4 conformance")
    specification = report.get("specification_sha256")
    if specification != Xu2021Figure4Specification().specification_sha256:
        raise ValueError("Xu conformance report uses a different solver specification")
    return report


def _validate_series(series: PublishedSeries) -> None:
    conditions = dict(series.conditions)
    if (
        series.observable is not PublishedObservable.FIELD_RESPONSE
        or series.system != "ErCry4"
        or series.construct != "WT"
        or conditions.get("pH") != "8"
        or series.signal_unit != "1"
        or series.x_values_si[0] != 0.0
        or series.signal_values[0] != 0.0
    ):
        raise ValueError("Xu field ridge audit requires the ErCry4 WT pH 8 Figure 2ab series")


def _profile_scale(model: FloatArray, observed: FloatArray) -> float:
    denominator = float(model @ model)
    if denominator == 0.0:
        return float(10.0 ** _LOG_SCALE_DOMAIN[0])
    unconstrained = float((model @ observed) / denominator)
    lower = float(10.0 ** _LOG_SCALE_DOMAIN[0])
    upper = float(10.0 ** _LOG_SCALE_DOMAIN[1])
    return min(max(unconstrained, lower), upper)


def run_xu2021_field_ridge_audit(
    series: PublishedSeries,
    conformance_path: Path,
    *,
    evaluator: YieldEvaluator = _forward_yield,
) -> dict[str, object]:
    """Audit local geometry and a predeclared coarse global rate/scale grid."""

    _validate_series(series)
    conformance = _authenticate_conformance(conformance_path)
    fields = np.asarray(series.x_values_si[1:], dtype=np.float64)
    observed = np.asarray(series.signal_values[1:], dtype=np.float64)
    cache: dict[tuple[float, float], tuple[FloatArray, float]] = {}

    def curve(log_forward: float, log_back: float) -> tuple[FloatArray, float]:
        key = (log_forward, log_back)
        if key not in cache:
            forward = 10.0**log_forward
            back = 10.0**log_back
            reference = evaluator(0.0, back, forward)
            if reference <= 0:
                raise ArithmeticError("Xu zero-field forward yield must be strictly positive")
            effects = np.asarray(
                [
                    (evaluator(float(field), back, forward) - reference) / reference
                    for field in fields
                ],
                dtype=np.float64,
            )
            low = (evaluator(_FIFTY_MICROTESLA, back, forward) - reference) / reference
            cache[key] = effects, low
        return cache[key]

    candidates: list[dict[str, object]] = []
    for log_forward in _LOG_RATE_GRID:
        for log_back in _LOG_RATE_GRID:
            model, low = curve(log_forward, log_back)
            scale = _profile_scale(model, observed)
            scaled_residual = scale * model - observed
            candidates.append(
                {
                    "log10_forward_rate_per_second": log_forward,
                    "log10_back_recombination_rate_per_second": log_back,
                    "profiled_dimensionless_optical_scale": scale,
                    "profiled_scale_on_domain_boundary": scale
                    in {10.0 ** _LOG_SCALE_DOMAIN[0], 10.0 ** _LOG_SCALE_DOMAIN[1]},
                    "direct_mapping_rms_residual": float(sqrt(np.mean((model - observed) ** 2))),
                    "scaled_mapping_rms_residual": float(sqrt(np.mean(scaled_residual**2))),
                    "scaled_50_microtesla_prediction": float(scale * low),
                }
            )
    best = min(candidates, key=lambda item: cast(float, item["scaled_mapping_rms_residual"]))
    best_forward = cast(float, best["log10_forward_rate_per_second"])
    best_back = cast(float, best["log10_back_recombination_rate_per_second"])
    best_scale = cast(float, best["profiled_dimensionless_optical_scale"])
    plus_forward, _ = curve(best_forward + _FINITE_DIFFERENCE_DECADES, best_back)
    minus_forward, _ = curve(best_forward - _FINITE_DIFFERENCE_DECADES, best_back)
    plus_back, _ = curve(best_forward, best_back + _FINITE_DIFFERENCE_DECADES)
    minus_back, _ = curve(best_forward, best_back - _FINITE_DIFFERENCE_DECADES)
    best_curve, _ = curve(best_forward, best_back)
    jacobian = np.column_stack(
        (
            best_scale * (plus_forward - minus_forward) / (2.0 * _FINITE_DIFFERENCE_DECADES),
            best_scale * (plus_back - minus_back) / (2.0 * _FINITE_DIFFERENCE_DECADES),
            np.log(10.0) * best_scale * best_curve,
        )
    )
    domain_sd = np.asarray((5.0 / sqrt(12.0), 5.0 / sqrt(12.0), 4.0 / sqrt(12.0)))
    standardized = jacobian * domain_sd
    _, singular_values, right_vectors = np.linalg.svd(standardized, full_matrices=False)
    numerical_threshold = float(
        singular_values[0] * max(standardized.shape) * np.finfo(np.float64).eps
    )
    numerical_rank = int(np.sum(singular_values > numerical_threshold))
    condition_number = (
        float(singular_values[0] / singular_values[-1])
        if singular_values[-1] > numerical_threshold
        else None
    )
    condition_text = "undefined" if condition_number is None else f"{condition_number:.0f}"
    payload: dict[str, object] = {
        "schema_version": _SCHEMA,
        "claim_boundary": _CLAIM_BOUNDARY,
        "source_series_id": series.series_id,
        "source_series_sha256": series.datum_sha256,
        "source_artifact_sha256": series.artifact.sha256,
        "supporting_artifact_sha256": [item.sha256 for item in series.supporting_artifacts],
        "source_rights_status": series.artifact.rights_status.value,
        "conformance_result_sha256": conformance["result_sha256"],
        "solver_specification_sha256": Xu2021Figure4Specification().specification_sha256,
        "model_hypotheses": {
            "direct": _DIRECT_MODEL_ID,
            "scaled": _SCALED_MODEL_ID,
            "scaled_mean": "A * [Phi_forward(B)-Phi_forward(0)] / Phi_forward(0)",
        },
        "rate_domain_log10_per_second": [4.0, 9.0],
        "optical_scale_domain_log10": list(_LOG_SCALE_DOMAIN),
        "coarse_rate_grid_log10_per_second": list(_LOG_RATE_GRID),
        "zero_field_likelihood_status": "excluded; contrast is zero by construction",
        "measured_nonzero_fields_tesla": fields.tolist(),
        "coarse_candidates": candidates,
        "best_coarse_candidate": best,
        "local_geometry_at_best_coarse_candidate": {
            "finite_difference_step_decades": _FINITE_DIFFERENCE_DECADES,
            "parameter_order": ["log10_kf", "log10_kr", "log10_optical_scale"],
            "standardization": "uniform computational-domain standard deviations",
            "singular_values": singular_values.tolist(),
            "right_singular_vectors": right_vectors.tolist(),
            "numerical_rank": numerical_rank,
            "condition_number": condition_number,
            "interpretation": (
                "Unweighted local geometry only; without an empirical covariance this is not a "
                "Fisher posterior or parameter-identifiability verdict."
            ),
        },
        "fifty_microtesla_diagnostic": {
            "extrapolation_only": True,
            "nearest_nonzero_measured_field_tesla": float(fields[0]),
            "field_gap_ratio": float(fields[0] / _FIFTY_MICROTESLA),
            "best_coarse_scaled_prediction": best["scaled_50_microtesla_prediction"],
            "claim": "model-hypothesis extrapolation; no low-field measurement calibration",
        },
        "verdict": (
            "geometry_audit_only_no_statistical_identifiability_claim"
            if numerical_rank == 3
            else "local_rank_deficient_under_declared_geometry"
        ),
        "plain_english_summary": (
            "The best predeclared coarse rate pair matches the eight processed nonzero-field "
            f"means to {100.0 * cast(float, best['scaled_mapping_rms_residual']):.2f} percentage "
            "points RMS after profiling one optical amplitude. The standardized local condition "
            f"number is {condition_text}; without deposited SEM or covariance this supports "
            "a strong rate/scale ridge warning, not a parameter fit. The 50 microtesla result is "
            "a model-hypothesis extrapolation across a 75-fold field gap."
        ),
        "next_requirement": (
            "Build and certify an interpolation surrogate, then sweep explicit independent, "
            "shared-reference, and acquisition-gain noise assumptions with global profiles and "
            "dispersed-truth recovery."
        ),
    }
    return {**payload, "result_sha256": canonical_sha256(payload)}


def publish_xu2021_field_ridge_audit(report: dict[str, object], output_root: Path) -> Path:
    """Publish one immutable content-addressed field-ridge audit."""

    payload = {key: value for key, value in report.items() if key != "result_sha256"}
    expected = canonical_sha256(payload)
    if report.get("result_sha256") != expected:
        raise ValueError("Xu field ridge audit result hash is invalid")
    destination = output_root / f"xu2021-field-ridge-{expected}.json"
    return publish_canonical_json_once(destination, report)
