"""MagLOV2 readout-only schedule simulation and synthetic-design contract.

This module deliberately has no magnetic-field-strength input.  It studies how an
externally imposed OFF/ON yield hypothesis becomes exposure-integrated fluorescence;
it does not supply the missing MagLOV2 field-to-yield model.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from functools import lru_cache
from math import isfinite, log
from pathlib import Path
from typing import Final, cast

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import expm

from paircraft.readout.model import FourStateModel, FourStateRates, PopulationState, SingletYield
from paircraft.sweeps.storage import canonical_sha256, publish_canonical_json_once, read_regular

_SCHEMA: Final = "paircraft-maglov2-synthetic-readout-design-v1"
_CLAIM_BOUNDARY: Final = (
    "Synthetic readout-only design for MagLOV2 under separately declared imposed-yield "
    "hypotheses. It can compare cadence, replication, illumination, background, and effective "
    "kinetic constraints. It contains no MagLOV2 field-to-yield model, calibrated magnetic "
    "field, microscopic-yield measurement, wet-lab sample-size guarantee, or variant prediction."
)

FloatArray = NDArray[np.float64]
SCHEDULE_CONSERVATION_TOLERANCE: Final = 5e-7
SCHEDULE_MAXIMUM_SUBSTEP_SECONDS: Final = 1.0


class YieldControlState(StrEnum):
    """An imposed readout control state, not a measured magnetic field."""

    OFF = "off"
    ON = "on"


class TimingRealization(StrEnum):
    """Alternative timing assumptions retained because measured timestamps are absent."""

    UNIFORM = "uniform_over_state"
    GAP_AFTER = "contiguous_exposures_then_gap"
    GAP_BEFORE = "gap_then_contiguous_exposures"


@dataclass(frozen=True, slots=True)
class ExposureWindow:
    """One half-open exposure window relative to its schedule segment."""

    start_seconds: float
    stop_seconds: float

    def __post_init__(self) -> None:
        if (
            not isfinite(self.start_seconds)
            or not isfinite(self.stop_seconds)
            or self.start_seconds < 0.0
            or self.stop_seconds <= self.start_seconds
        ):
            raise ValueError("exposure bounds must be finite, nonnegative, and ordered")


@dataclass(frozen=True, slots=True)
class ReadoutSegment:
    """One constant imposed-yield segment with explicit exposure windows."""

    control_state: YieldControlState
    duration_seconds: float
    exposures: tuple[ExposureWindow, ...]

    def __post_init__(self) -> None:
        if not isfinite(self.duration_seconds) or self.duration_seconds <= 0.0:
            raise ValueError("segment duration must be finite and positive")
        if not self.exposures:
            raise ValueError("a readout segment requires at least one exposure")
        previous_stop = 0.0
        for exposure in self.exposures:
            if exposure.start_seconds < previous_stop - 1e-12:
                raise ValueError("exposures must be ordered and nonoverlapping")
            if exposure.stop_seconds > self.duration_seconds + 1e-12:
                raise ValueError("an exposure cannot extend beyond its segment")
            previous_stop = exposure.stop_seconds


@dataclass(frozen=True, slots=True)
class IntegratedExposure:
    """Exposure-integrated fluorescence with the terminal absolute time."""

    control_state: YieldControlState
    start_seconds: float
    stop_seconds: float
    integrated_emission: float
    mean_emission_rate: float


@dataclass(frozen=True, slots=True)
class ReadoutScheduleResult:
    """State-continuous result for one proposed schedule."""

    exposures: tuple[IntegratedExposure, ...]
    final_state: PopulationState
    total_duration_seconds: float
    maximum_population_conservation_error: float


@dataclass(frozen=True, slots=True)
class Maglov2ReadoutDesignSpecification:
    """Predeclared, assumption-only design grid for the MagLOV2 readout layer."""

    noise_fractions: tuple[float, ...] = (0.001, 0.005, 0.01, 0.02, 0.05)
    state_dwells_seconds: tuple[float, ...] = (3.0, 10.0, 30.0, 100.0)
    frames_per_state: tuple[int, ...] = (15, 45)
    cycles: tuple[int, ...] = (3, 10)
    independent_acquisitions: tuple[int, ...] = (1, 3, 5)
    illumination_condition_counts: tuple[int, ...] = (1, 3)
    timing_realizations: tuple[TimingRealization, ...] = tuple(TimingRealization)
    exposure_seconds: float = 0.2
    illumination_factor_sets: tuple[tuple[float, ...], ...] = ((1.0,), (0.5, 1.0, 2.0))
    effective_amplitude_centers: tuple[float, ...] = (-0.05, 0.05)
    empirical_log10_tau_center: float = 1.0
    four_state_log10_recovery_center: float = -2.0
    truth_amplitude_offsets: tuple[float, ...] = (-0.01, 0.01)
    truth_rate_offsets_decades: tuple[float, ...] = (-0.25, 0.25)
    rate_difference_step_decades: float = 0.01
    prior_sd: tuple[float, float] = (0.05, 1.0 / 3.0)
    monte_carlo_trials: int = 200
    random_seed: int = 20261118
    interval_probability: float = 0.90
    coverage_acceptance: tuple[float, float] = (0.80, 0.98)
    median_rate_error_limit_decades: float = 0.5
    standardized_rank_cutoff: float = 1e-6
    local_absolute_error_limit: float = 0.005
    identifiability_sd_ratio: float = 0.5
    direct_recovery_relative_sd: float = 0.10
    direct_recovery_log10_sd: float = 0.1 / log(10.0)
    primary_system: str = "MagLOV2"
    schema_version: str = _SCHEMA
    claim_boundary: str = _CLAIM_BOUNDARY

    def __post_init__(self) -> None:
        if self.primary_system != "MagLOV2":
            raise ValueError("the primary system for this contract is MagLOV2")
        if self.timing_realizations != tuple(TimingRealization):
            raise ValueError("all registered timing realizations are required")
        if any(not isfinite(value) or value <= 0.0 for value in self.noise_fractions):
            raise ValueError("noise assumptions must be finite and positive")
        if any(value <= 0 for value in (*self.frames_per_state, *self.cycles)):
            raise ValueError("frame and cycle counts must be positive")
        if any(value <= 0 for value in self.independent_acquisitions):
            raise ValueError("independent acquisition counts must be positive")
        if self.exposure_seconds != 0.2:
            raise ValueError("the synthetic readout exposure duration is fixed at 0.2 seconds")
        if self.illumination_factor_sets != ((1.0,), (0.5, 1.0, 2.0)):
            raise ValueError("the illumination-factor sets are fixed")
        if self.effective_amplitude_centers != (-0.05, 0.05):
            raise ValueError("both effective-response signs must remain separate")
        if self.truth_amplitude_offsets != (-0.01, 0.01) or self.truth_rate_offsets_decades != (
            -0.25,
            0.25,
        ):
            raise ValueError("the synthetic truth corners are fixed")
        positive = (
            self.rate_difference_step_decades,
            *self.prior_sd,
            self.median_rate_error_limit_decades,
            self.standardized_rank_cutoff,
            self.local_absolute_error_limit,
            self.identifiability_sd_ratio,
            self.direct_recovery_relative_sd,
            self.direct_recovery_log10_sd,
        )
        if any(not isfinite(value) or value <= 0.0 for value in positive):
            raise ValueError("numerical design assumptions must be finite and positive")
        if self.identifiability_sd_ratio >= 1.0:
            raise ValueError("identifiability requires posterior contraction below the prior")
        if self.monte_carlo_trials < 100 or self.random_seed < 0:
            raise ValueError("the synthetic recovery requires at least 100 seeded trials")
        if self.interval_probability != 0.90 or self.coverage_acceptance != (0.80, 0.98):
            raise ValueError("the interval and coverage acceptance policy is fixed")
        if abs(self.direct_recovery_log10_sd - 0.1 / log(10.0)) > 1e-15:
            raise ValueError("the direct recovery constraint must retain its log10 conversion")
        if self.schema_version != _SCHEMA or self.claim_boundary != _CLAIM_BOUNDARY:
            raise ValueError("MagLOV2 design identity and claim boundary are fixed")

    @property
    def specification_sha256(self) -> str:
        """Return the canonical identity of the complete assumption grid."""

        payload = asdict(self)
        payload["timing_realizations"] = [item.value for item in self.timing_realizations]
        return canonical_sha256(payload)


def proposed_state_segment(
    state: YieldControlState,
    *,
    duration_seconds: float,
    frames: int,
    exposure_seconds: float,
    timing: TimingRealization,
) -> ReadoutSegment:
    """Build one proposed segment without attaching measured-field provenance."""

    if frames <= 0 or not isfinite(exposure_seconds) or exposure_seconds <= 0.0:
        raise ValueError("frames and exposure duration must be positive")
    acquired = frames * exposure_seconds
    if acquired > duration_seconds:
        raise ValueError("exposures do not fit inside the proposed state duration")
    if timing is TimingRealization.UNIFORM:
        spacing = duration_seconds / frames
        if exposure_seconds > spacing:
            raise ValueError("uniform exposure duration exceeds frame spacing")
        starts = tuple(index * spacing for index in range(frames))
    elif timing is TimingRealization.GAP_AFTER:
        starts = tuple(index * exposure_seconds for index in range(frames))
    else:
        gap = duration_seconds - acquired
        starts = tuple(gap + index * exposure_seconds for index in range(frames))
    return ReadoutSegment(
        state,
        duration_seconds,
        tuple(
            ExposureWindow(start, min(start + exposure_seconds, duration_seconds))
            for start in starts
        ),
    )


def simulate_readout_schedule(
    rates: FourStateRates,
    off_yield: SingletYield,
    on_yield: SingletYield,
    segments: tuple[ReadoutSegment, ...],
    *,
    initial: PopulationState,
) -> ReadoutScheduleResult:
    """Propagate a switching schedule and exactly integrate every exposure.

    A 5x5 augmented matrix carries the four populations and cumulative fluorescence.
    Populations remain continuous at OFF/ON switches; only the imposed generator changes.
    """

    if not segments:
        raise ValueError("a readout schedule requires at least one segment")
    state = np.asarray(initial.as_tuple(), dtype=np.float64)
    total = initial.total
    absolute_start = 0.0
    outputs: list[IntegratedExposure] = []
    maximum_conservation_error = 0.0
    for segment in segments:
        imposed_yield = off_yield if segment.control_state is YieldControlState.OFF else on_yield
        model = FourStateModel(rates, imposed_yield)
        augmented = np.zeros((5, 5), dtype=np.float64)
        augmented[:4, :4] = model.transition_matrix()
        augmented[4, 1] = rates.fluorescence.value_per_second
        cursor = 0.0
        cumulative = 0.0
        for exposure in segment.exposures:
            if exposure.start_seconds > cursor:
                state, increment, error = _advance(
                    augmented, state, exposure.start_seconds - cursor, total
                )
                maximum_conservation_error = max(maximum_conservation_error, error)
                cumulative += increment
            before = cumulative
            state, increment, error = _advance(
                augmented, state, exposure.stop_seconds - exposure.start_seconds, total
            )
            maximum_conservation_error = max(maximum_conservation_error, error)
            cumulative += increment
            integrated = cumulative - before
            outputs.append(
                IntegratedExposure(
                    segment.control_state,
                    absolute_start + exposure.start_seconds,
                    absolute_start + exposure.stop_seconds,
                    integrated,
                    integrated / (exposure.stop_seconds - exposure.start_seconds),
                )
            )
            cursor = exposure.stop_seconds
        if cursor < segment.duration_seconds:
            state, _, error = _advance(augmented, state, segment.duration_seconds - cursor, total)
            maximum_conservation_error = max(maximum_conservation_error, error)
        absolute_start += segment.duration_seconds
    final = _population(state, total)
    return ReadoutScheduleResult(tuple(outputs), final, absolute_start, maximum_conservation_error)


def maglov2_readout_design_contract() -> dict[str, object]:
    """Return the executable claim and model-family boundary for the design study."""

    spec = Maglov2ReadoutDesignSpecification()
    payload: dict[str, object] = {
        "schema_version": spec.schema_version,
        "claim_boundary": spec.claim_boundary,
        "specification_sha256": spec.specification_sha256,
        "primary_system": "MagLOV2",
        "secondary_system_policy": (
            "MagLOV and other variants remain separate future comparison or prospective-holdout "
            "candidates; they are not pooled as MagLOV2 calibration data."
        ),
        "field_semantics": "nominal_off_on_control_only",
        "tesla_optimization_status": "refused_missing_maglov2_field_to_yield_forward_map",
        "candidate_families": [
            "maglov2_readout_null_v1",
            "maglov2_empirical_single_tau_v1",
            "maglov2_four_state_effective_v1",
            "maglov2_four_state_latent_yield_sensitivity_v1",
        ],
        "timing_realizations": [item.value for item in spec.timing_realizations],
        "design_grid": {
            "noise_fractions_of_off_signal": list(spec.noise_fractions),
            "state_dwells_seconds": list(spec.state_dwells_seconds),
            "frames_per_state": list(spec.frames_per_state),
            "cycles": list(spec.cycles),
            "independent_acquisitions": list(spec.independent_acquisitions),
            "illumination_condition_counts": list(spec.illumination_condition_counts),
            "illumination_factor_sets": [list(item) for item in spec.illumination_factor_sets],
            "exposure_seconds": spec.exposure_seconds,
        },
        "numerical_assumptions": {
            "effective_amplitude_centers": list(spec.effective_amplitude_centers),
            "empirical_log10_tau_center": spec.empirical_log10_tau_center,
            "four_state_log10_recovery_center": spec.four_state_log10_recovery_center,
            "truth_amplitude_offsets": list(spec.truth_amplitude_offsets),
            "truth_rate_offsets_decades": list(spec.truth_rate_offsets_decades),
            "rate_difference_step_decades": spec.rate_difference_step_decades,
            "prior_sd": list(spec.prior_sd),
            "monte_carlo_trials": spec.monte_carlo_trials,
            "random_seed": spec.random_seed,
            "interval_probability": spec.interval_probability,
            "coverage_acceptance": list(spec.coverage_acceptance),
            "median_rate_error_limit_decades": spec.median_rate_error_limit_decades,
            "standardized_rank_cutoff": spec.standardized_rank_cutoff,
            "local_absolute_error_limit": spec.local_absolute_error_limit,
            "identifiability_sd_ratio": spec.identifiability_sd_ratio,
            "direct_recovery_relative_sd": spec.direct_recovery_relative_sd,
            "direct_recovery_log10_sd": spec.direct_recovery_log10_sd,
        },
        "required_separations": {
            "independent_acquisitions_are_not": ["frames", "cycles", "cells", "ROI rows"],
            "latent_yield_is_not": "measured microscopic spin yield",
            "coil_current_is_not": "calibrated magnetic flux density B",
        },
        "synthetic_observation_assumptions": {
            "noise": (
                "independent homoscedastic Gaussian noise on normalized frame contrast, "
                "with no shared-reference or background covariance"
            ),
            "independence": (
                "frames, per-condition acquisitions, and illumination-condition series are "
                "independent only inside this optimistic synthetic study"
            ),
            "illumination": (
                "the four-state effective amplitude is shared across illumination conditions"
            ),
            "initial_state": (
                "each illumination-condition acquisition series starts from ground state"
            ),
            "timing": (
                "each row is conditional on one assumed timing realization; missing measured "
                "timestamps prevent a timing-robust recommendation"
            ),
        },
        "qbi_unlocks": [
            "measured exposure and switch timestamps",
            "independent preparation and acquisition identifiers",
            "multiple calibrated illumination levels",
            "dark and background observations",
            "independent recovery or photocycle measurement under matched conditions",
            "calibrated magnetic flux-density vectors including OFF residual field",
            "multiple field strengths under the same readout conditions",
        ],
    }
    payload["result_sha256"] = canonical_sha256(payload)
    return payload


def publish_maglov2_readout_design_contract(contract: dict[str, object], output_root: Path) -> Path:
    """Publish one immutable MagLOV2 readout-design contract."""

    result_sha256 = _authenticate_contract(contract)
    destination = output_root / f"maglov2-readout-design-{result_sha256}.json"
    return publish_canonical_json_once(destination, contract)


def load_maglov2_readout_design_contract(path: Path) -> dict[str, object]:
    """Load and authenticate one MagLOV2 readout-design contract."""

    raw = read_regular(path, "MagLOV2 readout design contract")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("MagLOV2 readout design contract is not valid JSON") from error
    if not isinstance(value, dict):
        raise ValueError("MagLOV2 readout design contract must contain one object")
    contract = cast(dict[str, object], value)
    result_sha256 = _authenticate_contract(contract)
    if path.name != f"maglov2-readout-design-{result_sha256}.json":
        raise ValueError("MagLOV2 readout design filename contradicts its content identity")
    return contract


def validate_maglov2_readout_design_contract(contract: dict[str, object]) -> str:
    """Authenticate content against the canonical fixed readout contract."""

    result_sha256 = contract.get("result_sha256")
    payload = {key: value for key, value in contract.items() if key != "result_sha256"}
    if not isinstance(result_sha256, str) or result_sha256 != canonical_sha256(payload):
        raise ValueError("MagLOV2 readout design content identity is invalid")
    if contract != maglov2_readout_design_contract():
        raise ValueError("MagLOV2 readout design contradicts the canonical scientific contract")
    return result_sha256


_authenticate_contract = validate_maglov2_readout_design_contract


def _advance(
    matrix: FloatArray, state: FloatArray, duration: float, total: float
) -> tuple[FloatArray, float, float]:
    augmented_state = np.concatenate((state, np.asarray((0.0,), dtype=np.float64)))
    remaining = duration
    maximum_error = 0.0
    while remaining > 1e-15:
        step = min(remaining, SCHEDULE_MAXIMUM_SUBSTEP_SECONDS)
        augmented_state = (
            _propagator(matrix.tobytes(), matrix.shape, step, id(expm)) @ augmented_state
        )
        populations = augmented_state[:4]
        conservation_error = abs(total - float(np.sum(populations)))
        maximum_error = max(maximum_error, conservation_error)
        if conservation_error > SCHEDULE_CONSERVATION_TOLERANCE:
            raise ArithmeticError("readout propagation failed population conservation")
        populations[int(np.argmax(populations))] += total - float(np.sum(populations))
        augmented_state[:4] = populations
        remaining -= step
    return augmented_state[:4], float(augmented_state[4]), maximum_error


@lru_cache(maxsize=4096)
def _propagator(
    matrix_bytes: bytes,
    shape: tuple[int, int],
    duration: float,
    expm_identity: int,
) -> FloatArray:
    del expm_identity
    matrix = np.frombuffer(matrix_bytes, dtype=np.float64).reshape(shape)
    return cast(FloatArray, expm(matrix * duration))


def _population(values: FloatArray, total: float) -> PopulationState:
    if values.shape != (4,) or not np.all(np.isfinite(values)):
        raise ArithmeticError("readout propagation produced an invalid population vector")
    cleaned = np.where(np.abs(values) < 1e-13, 0.0, values)
    if np.any(cleaned < -1e-10):
        raise ArithmeticError("readout propagation produced a negative population")
    cleaned = np.maximum(cleaned, 0.0)
    normalization_error = total - float(np.sum(cleaned))
    if abs(normalization_error) > 1e-7:
        raise ArithmeticError("readout propagation failed population conservation")
    cleaned[int(np.argmax(cleaned))] += normalization_error
    return PopulationState(
        float(cleaned[0]),
        float(cleaned[1]),
        float(cleaned[2]),
        float(cleaned[3]),
        total,
    )
