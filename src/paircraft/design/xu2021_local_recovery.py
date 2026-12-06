"""Certified local-linear synthetic recovery for the Xu 2021 Cry4 model."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from typing import Final, cast

import numpy as np
from numpy.typing import NDArray

from paircraft.spin.xu2021 import Xu2021Figure4Specification
from paircraft.sweeps.storage import canonical_sha256, publish_canonical_json_once, read_regular

FloatArray = NDArray[np.float64]
YieldEvaluator = Callable[[float, float, float], float]

_SCHEMA: Final = "paircraft-xu2021-local-recovery-v1"
_RIDGE_SCHEMA: Final = "paircraft-xu2021-field-ridge-audit-v1"
_RIDGE_MODEL: Final = "xu2021-integrated-forward-yield-scaled-v1"
_SOLVER_MODEL_VERSION: Final = "paircraft-xu2021-three-nitrogen-v1"
_CLAIM_BOUNDARY: Final = (
    "Synthetic local-linear Gaussian recovery conditional on the Xu three-nitrogen Cry4 "
    "mechanism, contract-supplied baseline hypotheses, and an unvalidated yield-to-absorbance "
    "scale. The embedded ridge snapshot is self-consistent but its source-curve calculation is "
    "not independently replay-authenticated here. Exact nonlinear solves generate truths and "
    "certify a bounded local approximation. This is not experimental calibration, global "
    "identifiability, wet-lab sample-size advice, mutation prediction, or validation of "
    "sub-Earth-field response. Xu Figure 2d is excluded."
)
NARROW_SCHEMA: Final = "paircraft-xu2021-narrow-local-recovery-specification-v1"
NARROW_CLAIM_BOUNDARY: Final = (
    "Adaptive post-selection synthetic local recovery around one contract-supplied Cry4 baseline. "
    "The baseline and narrowed region were selected after the broad study refused; every "
    "non-center truth and certificate point in this 0.02-decade follow-up was absent from the "
    "broad exact grid. This is an exact-grid conditional lower-bound study, not continuous-domain "
    "proof, experimental calibration, wet-lab sample-size advice, variant prediction, or an "
    "authenticated experimental fit."
)


@dataclass(frozen=True, slots=True)
class XuLocalRecoverySpecification:
    """Frozen computational and assumed-measurement design."""

    candidate_fields_tesla: tuple[float, ...] = (
        10e-6,
        20e-6,
        30e-6,
        50e-6,
        75e-6,
        100e-6,
        125e-6,
        150e-6,
        175e-6,
    )
    withheld_field_tesla: float = 200e-6
    rate_trust_radius_decades: float = 0.05
    rate_difference_step_decades: float = 0.01
    scale_offset_trust_radius: float = 0.5
    local_error_limit: float = 5e-6
    noise_fractions: tuple[float, ...] = (0.0001, 0.0005, 0.001, 0.005, 0.01)
    replicates_per_field: tuple[int, ...] = (1, 3, 5, 10, 20)
    field_counts_including_zero: tuple[int, ...] = (3, 6, 10)
    scale_constraint_sd: tuple[float, ...] = (0.01, 0.05, 0.10)
    direct_log10_kf_constraint_sd: tuple[float, ...] = (0.005, 0.01, 0.025, 0.05)
    prior_sd: tuple[float, float, float] = (0.05 / 3.0, 0.05 / 3.0, 0.5 / 3.0)
    truth_rate_offsets_decades: tuple[float, ...] = (-0.025, 0.025)
    truth_scale_offsets: tuple[float, ...] = (-0.25, 0.0, 0.25)
    interval_probability: float = 0.95
    coverage_acceptance: tuple[float, float] = (0.90, 0.99)
    identifiability_sd_ratio: float = 0.5
    minimum_local_validity_fraction: float = 0.95
    production_solver_relative_tolerance: float = 1e-8
    tight_solver_relative_tolerance: float = 1e-10
    numerical_response_stability_limit: float = 5e-7
    random_seed: int = 20261118
    monte_carlo_trials: int = 512
    schema_version: str = _SCHEMA
    claim_boundary: str = _CLAIM_BOUNDARY

    def __post_init__(self) -> None:
        fields = self.candidate_fields_tesla
        if fields != tuple(sorted(set(fields))) or any(
            not isfinite(value) or value <= 0.0 for value in fields
        ):
            raise ValueError("candidate fields must be unique, increasing, and positive")
        if not isfinite(self.withheld_field_tesla) or self.withheld_field_tesla <= fields[-1]:
            raise ValueError("the withheld field must lie above every design field")
        if self.field_counts_including_zero != (3, 6, 10):
            raise ValueError("the local study requires the declared 3/6/10 field grid")
        if max(self.field_counts_including_zero) != len(fields) + 1:
            raise ValueError("the largest field design must use every candidate plus zero")
        positive = (
            self.rate_trust_radius_decades,
            self.rate_difference_step_decades,
            self.scale_offset_trust_radius,
            self.local_error_limit,
        )
        if any(not isfinite(value) or value <= 0.0 for value in positive):
            raise ValueError("trust regions, steps, and error limits must be positive")
        if self.rate_difference_step_decades >= self.rate_trust_radius_decades:
            raise ValueError("the finite-difference step must lie inside the trust region")
        if self.monte_carlo_trials < 100 or self.random_seed < 0:
            raise ValueError("the recovery design requires at least 100 seeded trials")
        for values, label in (
            (self.noise_fractions, "noise fractions"),
            (self.scale_constraint_sd, "scale constraint SDs"),
            (self.direct_log10_kf_constraint_sd, "rate constraint SDs"),
        ):
            if values != tuple(sorted(set(values))) or any(
                not isfinite(value) or value <= 0.0 for value in values
            ):
                raise ValueError(f"{label} must be unique, increasing, finite, and positive")
        if self.replicates_per_field != tuple(sorted(set(self.replicates_per_field))) or any(
            value <= 0 for value in self.replicates_per_field
        ):
            raise ValueError("replicate assumptions must be unique, increasing, and positive")
        if len(self.prior_sd) != 3 or any(
            not isfinite(value) or value <= 0.0 for value in self.prior_sd
        ):
            raise ValueError("the three prior standard deviations must be finite and positive")
        if (
            len(self.truth_rate_offsets_decades) != 2
            or self.truth_rate_offsets_decades[0] != -self.truth_rate_offsets_decades[1]
            or self.truth_rate_offsets_decades[1] <= 0.0
            or self.truth_rate_offsets_decades[1] >= self.rate_trust_radius_decades
            or self.truth_scale_offsets != (-0.25, 0.0, 0.25)
        ):
            raise ValueError("truth offsets must be symmetric, internal, and retain the scale grid")
        probabilities = (
            self.interval_probability,
            *self.coverage_acceptance,
            self.identifiability_sd_ratio,
            self.minimum_local_validity_fraction,
        )
        if any(not isfinite(value) or not 0.0 < value < 1.0 for value in probabilities):
            raise ValueError("probability and ratio thresholds must lie strictly inside (0, 1)")
        if self.coverage_acceptance[0] >= self.coverage_acceptance[1]:
            raise ValueError("coverage acceptance bounds must be ordered")
        if not (
            0.0
            < self.tight_solver_relative_tolerance
            < self.production_solver_relative_tolerance
            < 1.0
        ):
            raise ValueError("solver tolerances must be positive and strictly ordered")
        if (
            not isfinite(self.numerical_response_stability_limit)
            or self.numerical_response_stability_limit <= 0.0
        ):
            raise ValueError("numerical stability limit must be finite and positive")
        identities = {
            (_SCHEMA, _CLAIM_BOUNDARY),
            (NARROW_SCHEMA, NARROW_CLAIM_BOUNDARY),
        }
        if (self.schema_version, self.claim_boundary) not in identities:
            raise ValueError("Cry4 local recovery identity and claim boundary are fixed")

    @property
    def specification_sha256(self) -> str:
        """Return a canonical identity for every declared assumption."""

        return canonical_sha256(asdict(self))


@dataclass(frozen=True, slots=True)
class XuLocalBaseline:
    """One public-curve-selected center of a local computational study."""

    log10_kf_per_second: float
    log10_kr_per_second: float
    optical_scale: float
    processed_curve_rms: float

    def __post_init__(self) -> None:
        values = (
            self.log10_kf_per_second,
            self.log10_kr_per_second,
            self.optical_scale,
            self.processed_curve_rms,
        )
        if any(not isfinite(value) for value in values):
            raise ValueError("baseline values must be finite")
        if self.optical_scale <= 0.0 or self.processed_curve_rms < 0.0:
            raise ValueError("baseline scale must be positive and RMS nonnegative")


@dataclass(frozen=True, slots=True)
class XuLocalLinearModel:
    """Exact center response and local derivatives in fixed parameter order."""

    baseline: XuLocalBaseline
    fields_tesla: tuple[float, ...]
    center_response: tuple[float, ...]
    jacobian: tuple[tuple[float, float, float], ...]
    specification_sha256: str
    solver_specification_sha256: str
    solver_model_version: str
    evaluator_model_identity: str
    evaluator_callable_identity: str

    def __post_init__(self) -> None:
        size = len(self.fields_tesla)
        if size == 0 or self.fields_tesla != tuple(sorted(set(self.fields_tesla))):
            raise ValueError("local model fields must be unique and increasing")
        if len(self.center_response) != size or len(self.jacobian) != size:
            raise ValueError("local model response and Jacobian must match the field grid")
        if any(len(row) != 3 for row in self.jacobian):
            raise ValueError("local model Jacobian must have three columns")
        numeric = (
            *self.fields_tesla,
            *self.center_response,
            *(value for row in self.jacobian for value in row),
        )
        if any(not isfinite(value) for value in numeric):
            raise ValueError("local model arrays must be finite")
        identities = (
            self.specification_sha256,
            self.solver_specification_sha256,
            self.solver_model_version,
            self.evaluator_model_identity,
            self.evaluator_callable_identity,
        )
        if any(not value for value in identities):
            raise ValueError("local model must bind its specification and evaluator identity")


def load_xu_field_ridge(path: Path) -> dict[str, object]:
    """Load and authenticate one content-addressed Xu field-ridge report."""

    raw = read_regular(path, "Xu field ridge audit")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("Xu field ridge audit is not valid JSON") from error
    if not isinstance(value, dict):
        raise ValueError("Xu field ridge audit must contain one object")
    report = cast(dict[str, object], value)
    result_sha256 = report.get("result_sha256")
    payload = {key: item for key, item in report.items() if key != "result_sha256"}
    if not isinstance(result_sha256, str) or result_sha256 != canonical_sha256(payload):
        raise ValueError("Xu field ridge audit content identity is invalid")
    if path.name != f"xu2021-field-ridge-{result_sha256}.json":
        raise ValueError("Xu field ridge audit filename contradicts its content identity")
    _validate_ridge_scientific_identity(report)
    return report


def _validate_ridge_scientific_identity(report: dict[str, object]) -> None:
    hypotheses = report.get("model_hypotheses")
    required_text = (
        "source_series_sha256",
        "source_artifact_sha256",
        "conformance_result_sha256",
        "solver_specification_sha256",
    )
    ridge_hash = report.get("result_sha256")
    ridge_payload = {key: value for key, value in report.items() if key != "result_sha256"}
    if not isinstance(ridge_hash, str) or ridge_hash != canonical_sha256(ridge_payload):
        raise ValueError("Xu field ridge audit scientific identity is not authenticated")
    if report.get("schema_version") != _RIDGE_SCHEMA:
        raise ValueError("Xu field ridge audit uses an unsupported schema")
    if report.get("source_series_id") != "xu2021-fig2ab-de":
        raise ValueError("Xu field ridge audit uses an unsupported experimental series")
    if (
        report.get("solver_specification_sha256")
        != Xu2021Figure4Specification().specification_sha256
    ):
        raise ValueError("Xu field ridge audit uses an unsupported solver specification")
    if any(not isinstance(report.get(key), str) or not report[key] for key in required_text):
        raise ValueError("Xu field ridge audit lacks required scientific provenance")
    if not isinstance(hypotheses, dict) or hypotheses.get("scaled") != _RIDGE_MODEL:
        raise ValueError("Xu field ridge audit uses an unsupported observation hypothesis")


def select_local_baselines(
    report: dict[str, object], *, count: int = 3
) -> tuple[XuLocalBaseline, ...]:
    """Select the best non-boundary coarse hypotheses deterministically."""

    candidates = report.get("coarse_candidates")
    if not isinstance(candidates, list):
        raise ValueError("field-ridge report lacks coarse candidates")
    eligible: list[XuLocalBaseline] = []
    for raw in candidates:
        if not isinstance(raw, dict) or raw.get("profiled_scale_on_domain_boundary") is not False:
            continue
        try:
            eligible.append(
                XuLocalBaseline(
                    float(raw["log10_forward_rate_per_second"]),
                    float(raw["log10_back_recombination_rate_per_second"]),
                    float(raw["profiled_dimensionless_optical_scale"]),
                    float(raw["scaled_mapping_rms_residual"]),
                )
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("field-ridge candidate is malformed") from error
    eligible.sort(
        key=lambda item: (
            item.processed_curve_rms,
            item.log10_kf_per_second,
            item.log10_kr_per_second,
        )
    )
    if count <= 0 or len(eligible) < count:
        raise ValueError("field-ridge report lacks enough non-boundary baselines")
    return tuple(eligible[:count])


def xu_local_recovery_contract(
    ridge_report: dict[str, object],
) -> dict[str, object]:
    """Return the frozen Cry4 local-study contract before expensive exact solves."""

    spec = XuLocalRecoverySpecification()
    _validate_ridge_scientific_identity(ridge_report)
    baselines = select_local_baselines(ridge_report)
    payload: dict[str, object] = {
        "schema_version": spec.schema_version,
        "claim_boundary": spec.claim_boundary,
        "specification_sha256": spec.specification_sha256,
        "ridge_snapshot": ridge_report,
        "ridge_lineage": {
            "ridge_result_sha256": ridge_report["result_sha256"],
            "source_series_id": ridge_report["source_series_id"],
            "source_series_sha256": ridge_report["source_series_sha256"],
            "source_artifact_sha256": ridge_report["source_artifact_sha256"],
            "supporting_artifact_sha256": ridge_report["supporting_artifact_sha256"],
            "conformance_result_sha256": ridge_report["conformance_result_sha256"],
            "solver_specification_sha256": ridge_report["solver_specification_sha256"],
            "model_hypotheses": ridge_report["model_hypotheses"],
        },
        "system": "ErCry4 WT pH 8",
        "model_family_id": "xu2021-three-nitrogen-local-linear-v1",
        "observation_hypothesis": "A * [Phi_forward(B)-Phi_forward(0)] / Phi_forward(0)",
        "transient_observable_status": "excluded_incompatible_observation_operator",
        "candidate_fields_tesla": list(spec.candidate_fields_tesla),
        "withheld_field_tesla": spec.withheld_field_tesla,
        "local_error_limit": spec.local_error_limit,
        "baseline_centers": [asdict(item) for item in baselines],
        "baseline_provenance_status": (
            "contract_supplied_hypotheses_from_self_consistent_unreplayed_ridge_snapshot"
        ),
        "observation_scenarios": [
            "field_free_scale",
            "field_constrained_scale",
            "field_plus_direct_kf",
        ],
        "direct_rate_constraint": {
            "parameter": "spin-independent forward/product-formation rate k_f",
            "unit": "log10(s^-1)",
            "status": "hypothetical independent measurement",
        },
        "execution_status": "pending_exact_local_certificate",
    }
    payload["result_sha256"] = canonical_sha256(payload)
    return payload


def publish_xu_local_recovery_contract(contract: dict[str, object], output_root: Path) -> Path:
    """Publish one immutable Cry4 local-recovery contract."""

    result_sha256 = _authenticate_local_contract(contract)
    destination = output_root / f"xu2021-local-recovery-contract-{result_sha256}.json"
    return publish_canonical_json_once(destination, contract)


def load_xu_local_recovery_contract(path: Path) -> dict[str, object]:
    """Load and authenticate one Cry4 local-recovery contract."""

    raw = read_regular(path, "Xu local recovery contract")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("Xu local recovery contract is not valid JSON") from error
    if not isinstance(value, dict):
        raise ValueError("Xu local recovery contract must contain one object")
    contract = cast(dict[str, object], value)
    result_sha256 = _authenticate_local_contract(contract)
    if path.name != f"xu2021-local-recovery-contract-{result_sha256}.json":
        raise ValueError("Xu local recovery contract filename contradicts its content identity")
    return contract


def validate_xu_local_recovery_contract(contract: dict[str, object]) -> str:
    """Authenticate content and the complete fixed scientific contract."""

    result_sha256 = contract.get("result_sha256")
    payload = {key: value for key, value in contract.items() if key != "result_sha256"}
    if not isinstance(result_sha256, str) or result_sha256 != canonical_sha256(payload):
        raise ValueError("Xu local recovery contract content identity is invalid")
    default_spec = XuLocalRecoverySpecification()
    expected = {
        "schema_version": _SCHEMA,
        "claim_boundary": _CLAIM_BOUNDARY,
        "specification_sha256": default_spec.specification_sha256,
        "system": "ErCry4 WT pH 8",
        "model_family_id": "xu2021-three-nitrogen-local-linear-v1",
        "transient_observable_status": "excluded_incompatible_observation_operator",
        "execution_status": "pending_exact_local_certificate",
        "baseline_provenance_status": (
            "contract_supplied_hypotheses_from_self_consistent_unreplayed_ridge_snapshot"
        ),
    }
    if any(contract.get(key) != value for key, value in expected.items()):
        raise ValueError(
            "Xu local recovery contract contradicts the fixed scientific specification"
        )
    snapshot = contract.get("ridge_snapshot")
    if not isinstance(snapshot, dict):
        raise ValueError("Xu local recovery contract lacks its authenticated ridge snapshot")
    snapshot_typed = cast(dict[str, object], snapshot)
    _validate_ridge_scientific_identity(snapshot_typed)
    if contract != xu_local_recovery_contract(snapshot_typed):
        raise ValueError("Xu local recovery contract is not reproducible from its ridge snapshot")
    return result_sha256


_authenticate_local_contract = validate_xu_local_recovery_contract


def build_local_linear_model(
    baseline: XuLocalBaseline,
    evaluator: YieldEvaluator,
    *,
    evaluator_model_identity: str,
    specification: XuLocalRecoverySpecification | None = None,
) -> XuLocalLinearModel:
    """Build exact central-difference sensitivities around one local baseline."""

    if not evaluator_model_identity:
        raise ValueError("evaluator model identity must be explicit")
    spec = specification or XuLocalRecoverySpecification()
    fields = (*spec.candidate_fields_tesla, spec.withheld_field_tesla)
    step = spec.rate_difference_step_decades
    center = _response_curve(baseline, fields, evaluator, 0.0, 0.0, 0.0)
    plus_kf = _response_curve(baseline, fields, evaluator, step, 0.0, 0.0)
    minus_kf = _response_curve(baseline, fields, evaluator, -step, 0.0, 0.0)
    plus_kr = _response_curve(baseline, fields, evaluator, 0.0, step, 0.0)
    minus_kr = _response_curve(baseline, fields, evaluator, 0.0, -step, 0.0)
    jacobian = np.column_stack(
        (
            (plus_kf - minus_kf) / (2.0 * step),
            (plus_kr - minus_kr) / (2.0 * step),
            center,
        )
    )
    return XuLocalLinearModel(
        baseline,
        fields,
        tuple(float(value) for value in center),
        tuple((float(row[0]), float(row[1]), float(row[2])) for row in jacobian),
        spec.specification_sha256,
        Xu2021Figure4Specification().specification_sha256,
        _SOLVER_MODEL_VERSION,
        evaluator_model_identity,
        _evaluator_callable_identity(evaluator),
    )


def certify_local_linear_model(
    model: XuLocalLinearModel,
    evaluator: YieldEvaluator,
    *,
    evaluator_model_identity: str,
    specification: XuLocalRecoverySpecification | None = None,
) -> dict[str, object]:
    """Compare the local model with disjoint exact trust-region perturbations."""

    spec = specification or XuLocalRecoverySpecification()
    expected_fields = (*spec.candidate_fields_tesla, spec.withheld_field_tesla)
    if (
        model.specification_sha256 != spec.specification_sha256
        or model.fields_tesla != expected_fields
    ):
        raise ValueError("local model does not match the supplied specification")
    if (
        model.solver_specification_sha256 != Xu2021Figure4Specification().specification_sha256
        or model.solver_model_version != _SOLVER_MODEL_VERSION
        or model.evaluator_model_identity != evaluator_model_identity
        or model.evaluator_callable_identity != _evaluator_callable_identity(evaluator)
    ):
        raise ValueError("certificate evaluator does not match the local-model evaluator")
    radius = spec.rate_trust_radius_decades
    rate_offsets = (
        (-radius, -radius),
        (-radius, 0.0),
        (-radius, radius),
        (0.0, -radius),
        (0.0, radius),
        (radius, -radius),
        (radius, 0.0),
        (radius, radius),
    )
    center = np.asarray(model.center_response, dtype=np.float64)
    jacobian = np.asarray(model.jacobian, dtype=np.float64)
    worst = 0.0
    worst_case: dict[str, float] | None = None
    for delta_kf, delta_kr in rate_offsets:
        for scale_offset in (-spec.scale_offset_trust_radius, 0.0, spec.scale_offset_trust_radius):
            exact = _response_curve(
                model.baseline,
                model.fields_tesla,
                evaluator,
                delta_kf,
                delta_kr,
                scale_offset,
            )
            theta = np.asarray((delta_kf, delta_kr, scale_offset), dtype=np.float64)
            local = center + jacobian @ theta
            error = float(np.max(np.abs(exact - local)))
            if error > worst:
                worst = error
                worst_case = {
                    "delta_log10_kf": delta_kf,
                    "delta_log10_kr": delta_kr,
                    "relative_scale_offset": scale_offset,
                }
    passed = worst <= spec.local_error_limit
    return {
        "status": "passed" if passed else "refused_local_linearization_error",
        "passed": passed,
        "maximum_absolute_response_error": worst,
        "error_limit": spec.local_error_limit,
        "worst_case": worst_case,
        "certificate_points_are_disjoint_from_finite_difference_points": (
            spec.rate_trust_radius_decades != spec.rate_difference_step_decades
        ),
    }


def shared_reference_contrast_covariance(
    noise_fraction: float,
    replicates: int,
    contrasts: tuple[float, ...],
) -> FloatArray:
    """Return first-order contrast covariance with one shared zero-field mean."""

    if not isfinite(noise_fraction) or noise_fraction <= 0.0 or replicates <= 0:
        raise ValueError("noise and replicate assumptions must be positive")
    values = np.asarray(contrasts, dtype=np.float64)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise ValueError("contrasts must be one finite vector")
    shared = np.outer(1.0 + values, 1.0 + values)
    return noise_fraction**2 * (np.eye(len(values)) + shared) / replicates


def local_gaussian_posterior(
    jacobian: FloatArray,
    covariance: FloatArray,
    prior_sd: tuple[float, float, float],
    *,
    scale_constraint_sd: float | None = None,
    direct_log10_kf_constraint_sd: float | None = None,
) -> FloatArray:
    """Return posterior covariance for one local observation scenario."""

    design = np.asarray(jacobian, dtype=np.float64)
    observed_covariance = np.asarray(covariance, dtype=np.float64)
    if design.ndim != 2 or design.shape[1] != 3:
        raise ValueError("the local design must have three parameter columns")
    if observed_covariance.shape != (design.shape[0], design.shape[0]):
        raise ValueError("observation covariance shape contradicts the design")
    if (
        not np.all(np.isfinite(observed_covariance))
        or not np.allclose(observed_covariance, observed_covariance.T, rtol=0.0, atol=1e-14)
        or np.any(np.linalg.eigvalsh(observed_covariance) <= 0.0)
    ):
        raise ValueError("observation covariance must be finite, symmetric, and positive definite")
    prior = np.asarray(prior_sd, dtype=np.float64)
    if np.any(~np.isfinite(prior)) or np.any(prior <= 0.0):
        raise ValueError("prior standard deviations must be positive")
    precision = np.diag(1.0 / prior**2) + design.T @ np.linalg.solve(observed_covariance, design)
    if scale_constraint_sd is not None:
        _add_constraint(precision, 2, scale_constraint_sd)
    if direct_log10_kf_constraint_sd is not None:
        _add_constraint(precision, 0, direct_log10_kf_constraint_sd)
    return np.linalg.inv(precision)


def _add_constraint(precision: FloatArray, index: int, standard_deviation: float) -> None:
    if not isfinite(standard_deviation) or standard_deviation <= 0.0:
        raise ValueError("independent constraint standard deviation must be positive")
    precision[index, index] += 1.0 / standard_deviation**2


def _evaluator_callable_identity(evaluator: YieldEvaluator) -> str:
    return f"{evaluator.__module__}:{evaluator.__qualname__}"


def _response_curve(
    baseline: XuLocalBaseline,
    fields: tuple[float, ...],
    evaluator: YieldEvaluator,
    delta_log10_kf: float,
    delta_log10_kr: float,
    scale_offset: float,
) -> FloatArray:
    kf = 10.0 ** (baseline.log10_kf_per_second + delta_log10_kf)
    kr = 10.0 ** (baseline.log10_kr_per_second + delta_log10_kr)
    scale = baseline.optical_scale * (1.0 + scale_offset)
    if scale <= 0.0:
        raise ValueError("local optical scale must remain positive")
    reference = evaluator(0.0, kr, kf)
    if not isfinite(reference) or reference <= 0.0:
        raise ArithmeticError("zero-field forward yield must be finite and positive")
    return np.asarray(
        [scale * (evaluator(field, kr, kf) - reference) / reference for field in fields],
        dtype=np.float64,
    )
