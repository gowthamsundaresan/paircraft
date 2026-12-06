"""Deterministic synthetic recovery sweep for the bounded MagLOV2 readout layer."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from hashlib import sha256
from itertools import product
from math import sqrt
from pathlib import Path
from typing import Final, cast

import numpy as np
from numpy.typing import NDArray

from paircraft.design.maglov_readout import (
    SCHEDULE_CONSERVATION_TOLERANCE,
    SCHEDULE_MAXIMUM_SUBSTEP_SECONDS,
    Maglov2ReadoutDesignSpecification,
    ReadoutSegment,
    TimingRealization,
    YieldControlState,
    load_maglov2_readout_design_contract,
    proposed_state_segment,
    simulate_readout_schedule,
    validate_maglov2_readout_design_contract,
)
from paircraft.readout.model import FourStateModel, ground_state, ross_2026_reference_inputs
from paircraft.sweeps.storage import (
    canonical_json_bytes,
    canonical_sha256,
    load_canonical_json_bytes,
    publish_canonical_json_once,
    read_regular,
)

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
_SCHEMA: Final = "paircraft-maglov2-synthetic-readout-sweep-v1"
_Z90: Final = 1.6448536269514722
_CLAIM_BOUNDARY: Final = (
    "Synthetic recovery of effective readout amplitude and timing under fixed empirical or Ross "
    "photocycle families. This contains no MagLOV2 field-to-yield model, microscopic-yield "
    "identification, wet-lab sample-size guarantee, variant prediction, or tesla optimization."
)


def run_maglov2_readout_sweep(
    contract_path: Path,
    output_root: Path,
) -> tuple[Path, dict[str, object]]:
    """Reconstruct the fixed sweep and publish one content-addressed result."""

    contract = load_maglov2_readout_design_contract(contract_path)
    result = build_maglov2_readout_sweep(contract)
    destination = output_root / f"maglov2-readout-sweep-{result['result_sha256']}.json"
    expected = canonical_json_bytes(result)
    if destination.exists():
        if read_regular(destination, "MagLOV2 readout sweep") != expected:
            raise ValueError("existing MagLOV2 sweep contradicts its content-addressed name")
    else:
        publish_canonical_json_once(destination, result)
    return destination, result


def load_maglov2_readout_sweep(path: Path) -> dict[str, object]:
    """Load and fully reconstruct one deterministic MagLOV2 readout sweep."""

    result = load_canonical_json_bytes(
        read_regular(path, "MagLOV2 readout sweep"), label="MagLOV2 readout sweep"
    )
    result_sha = _as_str(result.get("result_sha256"))
    if path.name != f"maglov2-readout-sweep-{result_sha}.json":
        raise ValueError("MagLOV2 sweep filename contradicts its content identity")
    contract = result.get("contract")
    if not isinstance(contract, dict):
        raise ValueError("MagLOV2 sweep lacks its embedded contract")
    expected = build_maglov2_readout_sweep(cast(dict[str, object], contract))
    if result != expected:
        raise ValueError("MagLOV2 readout sweep is not reproducible")
    return result


def build_maglov2_readout_sweep(contract: dict[str, object]) -> dict[str, object]:
    """Build all fixed synthetic readout-family recovery rows."""

    validate_maglov2_readout_design_contract(contract)
    spec = Maglov2ReadoutDesignSpecification()
    excluded: list[dict[str, object]] = []
    rows: list[dict[str, object]] = []
    for dwell, frames in product(spec.state_dwells_seconds, spec.frames_per_state):
        if frames * spec.exposure_seconds > dwell:
            excluded.append(
                {
                    "state_dwell_seconds": dwell,
                    "frames_per_state": frames,
                    "reason": "camera_exposure_time_exceeds_state_dwell",
                }
            )
            continue
        for cycles, timing, illumination_factors in product(
            spec.cycles,
            spec.timing_realizations,
            spec.illumination_factor_sets,
        ):
            segments = _schedule(dwell, frames, cycles, timing, spec.exposure_seconds)
            for family in ("maglov2_empirical_single_tau_v1", "maglov2_four_state_effective_v1"):
                if family == "maglov2_empirical_single_tau_v1" and illumination_factors != (1.0,):
                    continue
                rate_center = (
                    spec.empirical_log10_tau_center
                    if family == "maglov2_empirical_single_tau_v1"
                    else spec.four_state_log10_recovery_center
                )
                factors = (
                    (1.0,) if family == "maglov2_empirical_single_tau_v1" else illumination_factors
                )
                templates, maximum_conservation_error = _template_grid(
                    family, segments, factors, rate_center, spec
                )
                for amplitude, noise, acquisitions in product(
                    spec.effective_amplitude_centers,
                    spec.noise_fractions,
                    spec.independent_acquisitions,
                ):
                    direct_options = (
                        (False, True) if family.endswith("four_state_effective_v1") else (False,)
                    )
                    for direct_constraint in direct_options:
                        rows.append(
                            _recover(
                                family,
                                amplitude,
                                rate_center,
                                dwell,
                                frames,
                                cycles,
                                timing,
                                factors,
                                noise,
                                acquisitions,
                                direct_constraint,
                                templates,
                                maximum_conservation_error,
                                spec,
                            )
                        )
    ross_snapshot = _ross_reference_snapshot()
    payload: dict[str, object] = {
        "schema_version": _SCHEMA,
        "claim_boundary": _CLAIM_BOUNDARY,
        "contract": contract,
        "contract_sha256": contract["result_sha256"],
        "specification": _specification_document(spec),
        "specification_sha256": spec.specification_sha256,
        "ross_reference_inputs": ross_snapshot,
        "ross_reference_inputs_sha256": canonical_sha256(ross_snapshot),
        "field_semantics": "nominal_off_on_control_only",
        "numerical_propagation": {
            "maximum_substep_seconds": SCHEDULE_MAXIMUM_SUBSTEP_SECONDS,
            "population_conservation_tolerance": SCHEDULE_CONSERVATION_TOLERANCE,
            "renormalization_policy": (
                "after each accepted substep, correct only the largest population by the "
                "observed conservation residual"
            ),
        },
        "tesla_optimization_status": "refused_missing_maglov2_field_to_yield_forward_map",
        "family_status": [
            {
                "family": "maglov2_readout_null_v1",
                "status": "exact_zero_response_comparator",
            },
            {
                "family": "maglov2_empirical_single_tau_v1",
                "status": "synthetic_effective_parameter_recovery",
            },
            {
                "family": "maglov2_four_state_effective_v1",
                "status": "synthetic_effective_parameter_recovery",
            },
            {
                "family": "maglov2_four_state_latent_yield_sensitivity_v1",
                "status": "refused_absolute_yields_nonidentifiable",
            },
        ],
        "excluded_design_cells": excluded,
        "design_rows": rows,
        "minimum_conditional_designs_with_known_timestamps": _minimum_designs(rows, spec),
        "timing_robust_minimum_status": "refused_missing_measured_timestamps",
        "plain_english_summary": (
            "These synthetic results estimate readout schedules for effective amplitude and "
            "kinetics only. They cannot recommend magnetic fields or identify microscopic yields."
        ),
    }
    return {**payload, "result_sha256": canonical_sha256(payload)}


def _schedule(
    dwell: float,
    frames: int,
    cycles: int,
    timing: TimingRealization,
    exposure: float,
) -> tuple[ReadoutSegment, ...]:
    segments: list[ReadoutSegment] = []
    for _ in range(cycles):
        for state in (YieldControlState.OFF, YieldControlState.ON):
            segments.append(
                proposed_state_segment(
                    state,
                    duration_seconds=dwell,
                    frames=frames,
                    exposure_seconds=exposure,
                    timing=timing,
                )
            )
    return tuple(segments)


def _template_grid(
    family: str,
    segments: tuple[ReadoutSegment, ...],
    illumination_factors: tuple[float, ...],
    center: float,
    spec: Maglov2ReadoutDesignSpecification,
) -> tuple[dict[float, FloatArray], float]:
    offsets = {
        0.0,
        -spec.rate_difference_step_decades,
        spec.rate_difference_step_decades,
        *spec.truth_rate_offsets_decades,
    }
    templates: dict[float, FloatArray] = {}
    maximum_error = 0.0
    for offset in sorted(offsets):
        template, error = _family_template(family, segments, illumination_factors, center + offset)
        templates[offset] = template
        maximum_error = max(maximum_error, error)
    return templates, maximum_error


def _family_template(
    family: str,
    segments: tuple[ReadoutSegment, ...],
    illumination_factors: tuple[float, ...],
    log10_rate: float,
) -> tuple[FloatArray, float]:
    if family == "maglov2_empirical_single_tau_v1":
        return _empirical_template(segments, 10.0**log10_rate), 0.0
    if family == "maglov2_four_state_effective_v1":
        results = tuple(
            _four_state_template_with_error(segments, 10.0**log10_rate, factor)
            for factor in illumination_factors
        )
        return np.concatenate(tuple(item[0] for item in results)), max(item[1] for item in results)
    raise ValueError("unsupported MagLOV2 readout family")


def _empirical_template(segments: tuple[ReadoutSegment, ...], tau: float) -> FloatArray:
    state = 0.0
    outputs: list[float] = []
    for segment in segments:
        target = 1.0 if segment.control_state is YieldControlState.ON else 0.0
        cursor = 0.0
        for exposure in segment.exposures:
            state = _scalar_advance(state, target, exposure.start_seconds - cursor, tau)
            duration = exposure.stop_seconds - exposure.start_seconds
            mean = target + (state - target) * tau * (-np.expm1(-duration / tau)) / duration
            outputs.append(float(mean))
            state = _scalar_advance(state, target, duration, tau)
            cursor = exposure.stop_seconds
        state = _scalar_advance(state, target, segment.duration_seconds - cursor, tau)
    return np.asarray(outputs, dtype=np.float64)


def _scalar_advance(state: float, target: float, duration: float, tau: float) -> float:
    return float(target + (state - target) * np.exp(-duration / tau))


def _four_state_template(
    segments: tuple[ReadoutSegment, ...], recovery_rate: float, illumination_factor: float
) -> FloatArray:
    return _four_state_template_with_error(segments, recovery_rate, illumination_factor)[0]


def _four_state_template_with_error(
    segments: tuple[ReadoutSegment, ...], recovery_rate: float, illumination_factor: float
) -> tuple[FloatArray, float]:
    reference = ross_2026_reference_inputs()
    excitation = replace(
        reference.rates.excitation,
        value_per_second=reference.rates.excitation.value_per_second * illumination_factor,
    )
    recovery = replace(reference.rates.recovery, value_per_second=recovery_rate)
    rates = replace(reference.rates, excitation=excitation, recovery=recovery)
    switched = simulate_readout_schedule(
        rates,
        reference.field_off_yield,
        reference.field_on_yield,
        segments,
        initial=ground_state(),
    )
    null = simulate_readout_schedule(
        rates,
        reference.field_off_yield,
        reference.field_off_yield,
        segments,
        initial=ground_state(),
    )
    off_steady = FourStateModel(rates, reference.field_off_yield).steady_state_emission_rate()
    on_steady = FourStateModel(rates, reference.field_on_yield).steady_state_emission_rate()
    asymptotic_contrast = (on_steady - off_steady) / off_steady
    if abs(asymptotic_contrast) < 1e-12:
        raise ArithmeticError("four-state effective template has a near-zero normalization")
    values = [
        (
            (actual.mean_emission_rate - counterfactual.mean_emission_rate)
            / counterfactual.mean_emission_rate
        )
        / asymptotic_contrast
        for actual, counterfactual in zip(switched.exposures, null.exposures, strict=True)
    ]
    return np.asarray(values, dtype=np.float64), max(
        switched.maximum_population_conservation_error,
        null.maximum_population_conservation_error,
    )


def _recover(
    family: str,
    amplitude: float,
    rate_center: float,
    dwell: float,
    frames: int,
    cycles: int,
    timing: TimingRealization,
    illumination_factors: tuple[float, ...],
    noise: float,
    acquisitions: int,
    direct_constraint: bool,
    templates: dict[float, FloatArray],
    maximum_population_conservation_error: float,
    spec: Maglov2ReadoutDesignSpecification,
) -> dict[str, object]:
    step = spec.rate_difference_step_decades
    center_template = templates[0.0]
    derivative = (templates[step] - templates[-step]) / (2.0 * step)
    center = amplitude * center_template
    jacobian = np.column_stack((center_template, amplitude * derivative))
    sigma = noise / sqrt(acquisitions)
    prior_precision = np.diag(1.0 / np.asarray(spec.prior_sd) ** 2)
    extra_precision = np.zeros((2, 2), dtype=np.float64)
    if direct_constraint:
        extra_precision[1, 1] = 1.0 / spec.direct_recovery_log10_sd**2
    posterior_covariance = np.linalg.inv(
        prior_precision + extra_precision + jacobian.T @ jacobian / sigma**2
    )
    posterior_sd = np.sqrt(np.diag(posterior_covariance))
    singular = np.linalg.svd(jacobian * np.asarray(spec.prior_sd), compute_uv=False)
    rank = int(np.sum(singular > singular[0] * spec.standardized_rank_cutoff))
    truth_results: list[dict[str, object]] = []
    all_rate_errors: list[FloatArray] = []
    posterior_rate_centers: list[float] = []
    maximum_local_error = 0.0
    for amplitude_offset, rate_offset in product(
        spec.truth_amplitude_offsets, spec.truth_rate_offsets_decades
    ):
        theta = np.asarray((amplitude_offset, rate_offset), dtype=np.float64)
        exact = (amplitude + amplitude_offset) * templates[rate_offset]
        local = center + jacobian @ theta
        maximum_local_error = max(maximum_local_error, float(np.max(np.abs(exact - local))))
        rng = np.random.default_rng(
            _seed(
                spec.random_seed,
                (
                    family,
                    amplitude,
                    dwell,
                    frames,
                    cycles,
                    timing.value,
                    illumination_factors,
                    noise,
                    acquisitions,
                    direct_constraint,
                    amplitude_offset,
                    rate_offset,
                ),
            )
        )
        observations = exact + rng.normal(0.0, sigma, (spec.monte_carlo_trials, len(exact)))
        rhs = ((observations - center) @ jacobian) / sigma**2
        if direct_constraint:
            measured = rate_offset + rng.normal(
                0.0, spec.direct_recovery_log10_sd, spec.monte_carlo_trials
            )
            rhs[:, 1] += measured / spec.direct_recovery_log10_sd**2
        means = rhs @ posterior_covariance.T
        errors = means - theta
        covered: BoolArray = np.abs(errors) <= _Z90 * posterior_sd
        coverage = np.mean(covered, axis=0)
        rate_errors = np.abs(errors[:, 1])
        all_rate_errors.append(rate_errors)
        posterior_rate_centers.extend((rate_center + means[:, 1]).tolist())
        truth_results.append(
            {
                "truth_offset": theta.tolist(),
                "parameter_90_coverage": coverage.tolist(),
                "median_absolute_rate_error_decades": float(np.median(rate_errors)),
                "coverage_calibrated": bool(
                    np.all(
                        (coverage >= spec.coverage_acceptance[0])
                        & (coverage <= spec.coverage_acceptance[1])
                    )
                ),
            }
        )
    ratios = posterior_sd / np.asarray(spec.prior_sd)
    local_certificate_passed = maximum_local_error <= spec.local_absolute_error_limit
    calibrated = all(item["coverage_calibrated"] is True for item in truth_results)
    rate_error = float(np.median(np.concatenate(all_rate_errors)))
    recovered = (
        rank == 2
        and local_certificate_passed
        and calibrated
        and bool(np.all(ratios <= spec.identifiability_sd_ratio))
        and rate_error <= spec.median_rate_error_limit_decades
    )
    return {
        "family": family,
        "amplitude_center": amplitude,
        "rate_parameter": "log10_tau_seconds"
        if "empirical" in family
        else "log10_k_rec_per_second",
        "rate_center": rate_center,
        "state_dwell_seconds": dwell,
        "frames_per_state": frames,
        "cycles": cycles,
        "camera_exposures_per_acquisition": frames * 2 * cycles,
        "independent_acquisitions_per_illumination_condition": acquisitions,
        "illumination_condition_count": len(illumination_factors),
        "total_acquisition_series": acquisitions * len(illumination_factors),
        "total_camera_exposures": (frames * 2 * cycles * acquisitions * len(illumination_factors)),
        "timing_realization": timing.value,
        "illumination_factors": list(illumination_factors),
        "illumination_information_status": (
            "not_applicable_empirical_family" if "empirical" in family else "modelled"
        ),
        "noise_fraction_of_off_signal": noise,
        "direct_recovery_constraint": direct_constraint,
        "posterior_sd": posterior_sd.tolist(),
        "posterior_to_prior_sd_ratio": ratios.tolist(),
        "standardized_jacobian_rank": rank,
        "maximum_local_absolute_error": maximum_local_error,
        "maximum_population_conservation_error": maximum_population_conservation_error,
        "local_certificate_passed": local_certificate_passed,
        "truth_corner_results": truth_results,
        "median_absolute_rate_error_decades": rate_error,
        "mean_posterior_rate_per_second": float(10.0 ** np.mean(posterior_rate_centers)),
        "effective_parameters_recovered": recovered,
        "timing_robustness_status": "refused_missing_measured_timestamps",
        "synthetic_conditional_lower_bound": True,
    }


def _minimum_designs(
    rows: list[dict[str, object]], spec: Maglov2ReadoutDesignSpecification
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    keys = sorted(
        {
            (
                _as_str(row["family"]),
                _as_float(row["amplitude_center"]),
                _as_float(row["noise_fraction_of_off_signal"]),
                bool(row["direct_recovery_constraint"]),
                _as_str(row["timing_realization"]),
            )
            for row in rows
        }
    )
    for family, amplitude, noise, direct, timing in keys:
        candidates = [
            row
            for row in rows
            if row["family"] == family
            and row["amplitude_center"] == amplitude
            and row["noise_fraction_of_off_signal"] == noise
            and row["direct_recovery_constraint"] is direct
            and row["timing_realization"] == timing
            and row["effective_parameters_recovered"] is True
        ]
        best = min(
            candidates,
            key=lambda item: (
                _as_int(item["total_acquisition_series"]),
                _as_int(item["total_camera_exposures"]),
                _as_float(item["state_dwell_seconds"]),
            ),
            default=None,
        )
        output.append(
            {
                "family": family,
                "amplitude_center": amplitude,
                "noise_fraction": noise,
                "direct_recovery_constraint": direct,
                "timing_realization": timing,
                "status": "success" if best is not None else "never_succeeds",
                "minimum": best,
                "independent_acquisitions_are_per_illumination_condition": True,
                "coverage_policy": list(spec.coverage_acceptance),
            }
        )
    return output


def _seed(root: int, key: object) -> int:
    digest = sha256(canonical_json_bytes({"root": root, "key": key})).digest()
    return int.from_bytes(digest[:8], "big")


def _ross_reference_snapshot() -> dict[str, object]:
    value = json.loads(canonical_json_bytes(asdict(ross_2026_reference_inputs())))
    if not isinstance(value, dict):
        raise AssertionError("Ross reference inputs must serialize to an object")
    return cast(dict[str, object], value)


def _specification_document(spec: Maglov2ReadoutDesignSpecification) -> dict[str, object]:
    value = json.loads(canonical_json_bytes(asdict(spec)))
    if not isinstance(value, dict):
        raise AssertionError("MagLOV2 specification must serialize to an object")
    return cast(dict[str, object], value)


def _as_float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("expected one numeric JSON value")
    return float(value)


def _as_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError("expected one integer JSON value")
    return value


def _as_str(value: object) -> str:
    if not isinstance(value, str):
        raise ValueError("expected one string JSON value")
    return value
