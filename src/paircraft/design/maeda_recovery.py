"""Synthetic Bayesian recovery study derived from the Maeda OAT bundle.

The study is deliberately local and optimistic.  It linearizes normalized magnetic
response around each published Maeda point estimate, assumes the reduced model is
correct, and assumes all measured synthetic variants share one parameter-offset
vector.  It therefore estimates a lower bound on measurement counts, not a wet-lab
sample-size recommendation.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Final, cast

import numpy as np
import numpy.typing as npt

from paircraft.spin.maeda_sensitivity import SensitivityDimension
from paircraft.sweeps.maeda_sensitivity import (
    default_maeda_local_sensitivity,
    materialize_maeda_local_sensitivity,
)
from paircraft.sweeps.maeda_sensitivity_qa import (
    MaedaSensitivityQaReport,
    build_maeda_sensitivity_qa_report,
    maeda_sensitivity_qa_json,
)
from paircraft.sweeps.storage import (
    canonical_json_bytes,
    canonical_sha256,
    publish_canonical_json_once,
    read_regular,
)

FloatArray = npt.NDArray[np.float64]

_SCHEMA: Final = "paircraft-maeda-synthetic-recovery-study-v1"
_METHOD: Final = "local-linear-gaussian-posterior-with-shared-parameter-variants"
_CLAIM_BOUNDARY: Final = (
    "Entirely synthetic local design study conditional on the Maeda reduced model, its "
    "piecewise-linear OAT response approximation, Gaussian noise, and exact parameter sharing "
    "across exchangeable variants being correct. Counts are optimistic lower bounds, not QBI "
    "noise estimates, wet-lab requirements, mutation predictions, experimental calibration, or "
    "evidence that the reduced model is adequate. Real data add model discrepancy, batch effects, "
    "variant-specific parameters, field uncertainty, and non-Gaussian measurement error."
)
_FIELDS_TESLA: Final = (0.0, 10e-6, 20e-6, 50e-6, 100e-6, 200e-6)
_WITHHELD_FIELD_TESLA: Final = 200e-6
_Z_95: Final = 1.959963984540054


def _finite_probability(value: float, label: str) -> None:
    if not isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError(f"{label} must lie strictly between zero and one")


@dataclass(frozen=True, slots=True)
class MaedaRecoverySpecification:
    """Predeclared assumptions and grid for one synthetic recovery study."""

    sensitivity_energy_cutoff: float = 0.95
    noise_fractions: tuple[float, ...] = (0.0001, 0.0005, 0.001, 0.005, 0.01)
    field_counts: tuple[int, ...] = (3, 6, 10)
    replicates_per_field: tuple[int, ...] = (1, 3, 5, 10, 20)
    measured_variant_counts: tuple[int, ...] = (1, 3, 5)
    prior_log_parameter_sd: float = 0.025
    true_log_parameter_magnitude: float = 0.02
    identifiability_sd_ratio: float = 0.5
    minimum_coverage: float = 0.90
    maximum_coverage: float = 0.99
    monte_carlo_trials: int = 512
    random_seed: int = 20261118
    candidate_field_step_tesla: float = 10e-6
    method: str = _METHOD
    schema_version: str = _SCHEMA
    claim_boundary: str = _CLAIM_BOUNDARY

    def __post_init__(self) -> None:
        _finite_probability(self.sensitivity_energy_cutoff, "sensitivity energy cutoff")
        _finite_probability(self.identifiability_sd_ratio, "identifiability SD ratio")
        _finite_probability(self.minimum_coverage, "minimum coverage")
        _finite_probability(self.maximum_coverage, "maximum coverage")
        if self.minimum_coverage >= self.maximum_coverage:
            raise ValueError("coverage bounds must be ordered")
        if self.noise_fractions != tuple(sorted(set(self.noise_fractions))) or any(
            not isfinite(value) or value <= 0.0 for value in self.noise_fractions
        ):
            raise ValueError("noise fractions must be unique, increasing, and positive")
        if self.field_counts != (3, 6, 10):
            raise ValueError("recovery study requires the declared 3/6/10 field grid")
        if self.replicates_per_field != (1, 3, 5, 10, 20):
            raise ValueError("recovery study requires the declared replicate grid")
        if self.measured_variant_counts != (1, 3, 5):
            raise ValueError("recovery study requires the declared variant grid")
        if (
            not isfinite(self.prior_log_parameter_sd)
            or self.prior_log_parameter_sd <= 0.0
            or not 0.0 < self.true_log_parameter_magnitude <= 0.05
        ):
            raise ValueError("local prior and truth scale must be positive and bounded")
        if self.monte_carlo_trials < 100 or self.random_seed < 0:
            raise ValueError("recovery study requires at least 100 seeded trials")
        if self.candidate_field_step_tesla != 10e-6:
            raise ValueError("recovery study requires the declared 10 microtesla candidate grid")
        if (
            self.method != _METHOD
            or self.schema_version != _SCHEMA
            or self.claim_boundary != _CLAIM_BOUNDARY
        ):
            raise ValueError("recovery study identity and claim boundary are fixed")

    @property
    def specification_sha256(self) -> str:
        """Return the canonical identity of every study assumption."""

        return canonical_sha256(asdict(self))


@dataclass(frozen=True, slots=True)
class LocalResponseProfile:
    """Authenticated local response curves for one Maeda parent system."""

    parent_system: str
    fields_tesla: tuple[float, ...]
    baseline_response: tuple[float, ...]
    family_ids: tuple[str, ...]
    family_dimensions: tuple[str, ...]
    family_directions: tuple[str, ...]
    family_responses: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        if not self.parent_system or self.fields_tesla != _FIELDS_TESLA:
            raise ValueError("local profile requires one named parent on the exact source grid")
        count = len(self.family_ids)
        if (
            count != 17
            or len(self.family_dimensions) != count
            or len(self.family_directions) != count
            or len(self.family_responses) != count
            or self.family_ids.count("baseline") != 1
        ):
            raise ValueError("local profile requires baseline plus sixteen OAT families")
        if len(self.baseline_response) != len(self.fields_tesla) or any(
            len(curve) != len(self.fields_tesla) for curve in self.family_responses
        ):
            raise ValueError("every local profile curve must cover the exact source grid")
        if any(not isfinite(value) for curve in self.family_responses for value in curve):
            raise ValueError("local profile responses must be finite")


def _profiles(report: MaedaSensitivityQaReport) -> tuple[LocalResponseProfile, ...]:
    profiles: list[LocalResponseProfile] = []
    for parent in sorted({row.parent_system for row in report.rows}):
        rows = tuple(row for row in report.rows if row.parent_system == parent)
        family_ids = tuple(dict.fromkeys(row.family_id for row in rows))
        curves: list[tuple[float, ...]] = []
        dimensions: list[str] = []
        directions: list[str] = []
        for family_id in family_ids:
            family = tuple(row for row in rows if row.family_id == family_id)
            by_field = {row.field_tesla: row for row in family}
            if set(by_field) != set(_FIELDS_TESLA):
                raise ValueError("authenticated QA lacks an exact sensitivity family curve")
            curves.append(
                tuple(by_field[field].within_family_zero_relative_effect for field in _FIELDS_TESLA)
            )
            dimensions.append(family[0].dimension)
            directions.append(family[0].direction)
        baseline_index = family_ids.index("baseline")
        profiles.append(
            LocalResponseProfile(
                parent_system=parent,
                fields_tesla=_FIELDS_TESLA,
                baseline_response=curves[baseline_index],
                family_ids=family_ids,
                family_dimensions=tuple(dimensions),
                family_directions=tuple(directions),
                family_responses=tuple(curves),
            )
        )
    if len(profiles) != 2:
        raise ValueError("recovery study requires both authenticated Maeda parent systems")
    return tuple(profiles)


def load_authenticated_recovery_profiles(
    bundle_path: Path,
    qa_path: Path,
) -> tuple[tuple[LocalResponseProfile, ...], dict[str, str]]:
    """Authenticate the source bundle and require the supplied QA to match it exactly."""

    plan = materialize_maeda_local_sensitivity(default_maeda_local_sensitivity())
    report = build_maeda_sensitivity_qa_report(bundle_path, expected_plan=plan)
    expected_qa = maeda_sensitivity_qa_json(report)
    supplied_qa = read_regular(qa_path, "Maeda sensitivity QA")
    if supplied_qa != expected_qa:
        raise ValueError("supplied sensitivity QA does not match authenticated bundle replay")
    return _profiles(report), {
        "plan_sha256": plan.plan_sha256,
        "bundle_sha256": report.bundle_sha256,
        "qa_report_sha256": report.report_sha256,
        "qa_file_sha256": sha256(supplied_qa).hexdigest(),
    }


def _family_ranking(profile: LocalResponseProfile) -> list[dict[str, object]]:
    baseline = np.asarray(profile.baseline_response, dtype=np.float64)
    ranking: list[dict[str, object]] = []
    for family_id, dimension, direction, curve in zip(
        profile.family_ids,
        profile.family_dimensions,
        profile.family_directions,
        profile.family_responses,
        strict=True,
    ):
        delta = np.asarray(curve, dtype=np.float64) - baseline
        ranking.append(
            {
                "family_id": family_id,
                "dimension": dimension,
                "direction": direction,
                "rms_normalized_response_change": float(np.sqrt(np.mean(delta**2))),
            }
        )
    return sorted(
        ranking,
        key=lambda row: (
            -cast(float, row["rms_normalized_response_change"]),
            cast(str, row["family_id"]),
        ),
    )


def _jacobian(profile: LocalResponseProfile) -> tuple[tuple[str, ...], FloatArray]:
    dimensions = tuple(item.value for item in SensitivityDimension)
    curves = {
        family_id: np.asarray(curve, dtype=np.float64)
        for family_id, curve in zip(profile.family_ids, profile.family_responses, strict=True)
    }
    columns: list[FloatArray] = []
    for dimension in dimensions:
        lower = curves[f"{dimension}:lower-exp-minus-0.05"]
        higher = curves[f"{dimension}:higher-exp-plus-0.05"]
        columns.append((higher - lower) / 0.1)
    return dimensions, np.column_stack(columns)


def _dimension_ranking(
    profile: LocalResponseProfile,
    cutoff: float,
) -> tuple[list[dict[str, object]], tuple[int, ...], FloatArray]:
    dimensions, jacobian = _jacobian(profile)
    scores = np.sqrt(np.mean(jacobian**2, axis=0))
    order = tuple(
        sorted(range(len(dimensions)), key=lambda index: (-scores[index], dimensions[index]))
    )
    total = float(np.sum(scores**2))
    cumulative = 0.0
    selected: list[int] = []
    rows: list[dict[str, object]] = []
    for rank, index in enumerate(order, start=1):
        fraction = 0.0 if total == 0.0 else float(scores[index] ** 2 / total)
        cumulative += fraction
        if not selected or sum(float(scores[item] ** 2 / total) for item in selected) < cutoff:
            selected.append(index)
        rows.append(
            {
                "rank": rank,
                "dimension": dimensions[index],
                "rms_log_sensitivity": float(scores[index]),
                "squared_sensitivity_fraction": fraction,
                "cumulative_squared_sensitivity_fraction": cumulative,
            }
        )
    # The crossing member belongs to the retained set.
    while sum(float(scores[index] ** 2 / total) for index in selected) < cutoff:
        selected.append(order[len(selected)])
    return rows, tuple(selected), jacobian[:, selected]


def _interpolate(source: FloatArray, fields: FloatArray) -> FloatArray:
    source_fields = np.asarray(_FIELDS_TESLA, dtype=np.float64)
    if source.ndim == 1:
        return np.interp(fields, source_fields, source).astype(np.float64)
    return np.column_stack(
        [np.interp(fields, source_fields, source[:, index]) for index in range(source.shape[1])]
    ).astype(np.float64)


def _contrast_covariance(noise: float, replicates: int, count: int) -> FloatArray:
    # Each field contrast has its own field-mean noise and shares the zero-field mean.
    scale = noise**2 / replicates
    return scale * (np.eye(count, dtype=np.float64) + np.ones((count, count), dtype=np.float64))


def _choose_fields(jacobian: FloatArray, field_count: int, prior_sd: float) -> tuple[float, ...]:
    candidates = np.arange(10e-6, _WITHHELD_FIELD_TESLA, 10e-6, dtype=np.float64)
    candidate_jacobian = _interpolate(jacobian, candidates)
    selected: list[int] = []
    prior_precision = np.eye(jacobian.shape[1], dtype=np.float64) / prior_sd**2
    for _ in range(field_count - 1):
        best_index = -1
        best_score = -np.inf
        for index in range(len(candidates)):
            if index in selected:
                continue
            proposal = [*selected, index]
            x = candidate_jacobian[proposal]
            covariance = _contrast_covariance(0.001, 1, len(proposal))
            precision = prior_precision + x.T @ np.linalg.solve(covariance, x)
            sign, score = np.linalg.slogdet(precision)
            if sign > 0.0 and (score > best_score or (score == best_score and index < best_index)):
                best_index = index
                best_score = float(score)
        if best_index < 0:
            raise ValueError("field design could not select a positive-definite proposal")
        selected.append(best_index)
    return (0.0, *(float(candidates[index]) for index in sorted(selected)))


def _design_seed(specification: MaedaRecoverySpecification, payload: object) -> int:
    digest = sha256(
        canonical_json_bytes({"root_seed": specification.random_seed, "design": payload})
    ).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def _coverage_ok(value: float, specification: MaedaRecoverySpecification) -> bool:
    return specification.minimum_coverage <= value <= specification.maximum_coverage


def _run_design(
    profile: LocalResponseProfile,
    selected_names: tuple[str, ...],
    selected_jacobian: FloatArray,
    fields: tuple[float, ...],
    noise: float,
    replicates: int,
    variants: int,
    specification: MaedaRecoverySpecification,
) -> dict[str, object]:
    nonzero_fields = np.asarray(fields[1:], dtype=np.float64)
    source_baseline = np.asarray(profile.baseline_response, dtype=np.float64)
    baseline = _interpolate(source_baseline, nonzero_fields)
    x = _interpolate(selected_jacobian, nonzero_fields)
    covariance = _contrast_covariance(noise, replicates, len(nonzero_fields))
    inverse_covariance_x = np.linalg.solve(covariance, x)
    prior_precision = np.eye(len(selected_names), dtype=np.float64) / (
        specification.prior_log_parameter_sd**2
    )
    posterior_covariance = np.linalg.inv(prior_precision + variants * x.T @ inverse_covariance_x)
    posterior_sd = np.sqrt(np.diag(posterior_covariance))
    true_theta = np.asarray(
        [
            specification.true_log_parameter_magnitude * (-1.0 if index % 2 else 1.0)
            for index in range(len(selected_names))
        ],
        dtype=np.float64,
    )
    truth = baseline + x @ true_theta
    seed_payload = {
        "parent": profile.parent_system,
        "fields": fields,
        "noise": noise,
        "replicates": replicates,
        "variants": variants,
    }
    rng = np.random.default_rng(_design_seed(specification, seed_payload))
    mean_noise = rng.multivariate_normal(
        np.zeros(len(nonzero_fields), dtype=np.float64),
        covariance / variants,
        size=specification.monte_carlo_trials,
    )
    observed_means = truth + mean_noise
    residuals = observed_means - baseline
    posterior_means = (posterior_covariance @ (variants * inverse_covariance_x.T @ residuals.T)).T
    parameter_lower = posterior_means - _Z_95 * posterior_sd
    parameter_upper = posterior_means + _Z_95 * posterior_sd
    parameter_coverage = np.mean(
        (parameter_lower <= true_theta) & (true_theta <= parameter_upper), axis=0
    )
    parameter_rmse = np.sqrt(np.mean((posterior_means - true_theta) ** 2, axis=0))

    evaluation_fields = np.asarray(_FIELDS_TESLA[1:], dtype=np.float64)
    evaluation_baseline = np.asarray(profile.baseline_response[1:], dtype=np.float64)
    evaluation_x = selected_jacobian[1:]
    evaluation_truth = evaluation_baseline + evaluation_x @ true_theta
    evaluation_predictions = evaluation_baseline + posterior_means @ evaluation_x.T
    evaluation_sd = np.sqrt(
        np.einsum("ij,jk,ik->i", evaluation_x, posterior_covariance, evaluation_x)
    )
    evaluation_errors = evaluation_predictions - evaluation_truth
    evaluation_coverage = np.mean(
        np.abs(evaluation_errors) <= _Z_95 * evaluation_sd,
        axis=0,
    )
    withheld_index = len(evaluation_fields) - 1
    withheld_rmse = float(np.sqrt(np.mean(evaluation_errors[:, withheld_index] ** 2)))
    heldout_variant_rmse = float(np.sqrt(np.mean(evaluation_errors**2)))
    withheld_coverage = float(evaluation_coverage[withheld_index])
    heldout_variant_coverage = float(np.mean(evaluation_coverage))

    parameters: list[dict[str, object]] = []
    all_identifiable = True
    all_recovered = True
    for index, name in enumerate(selected_names):
        sd_ratio = float(posterior_sd[index] / specification.prior_log_parameter_sd)
        identifiable = sd_ratio <= specification.identifiability_sd_ratio
        coverage = float(parameter_coverage[index])
        recovered = _coverage_ok(coverage, specification)
        all_identifiable = all_identifiable and identifiable
        all_recovered = all_recovered and recovered
        parameters.append(
            {
                "dimension": name,
                "true_log_offset": float(true_theta[index]),
                "posterior_sd": float(posterior_sd[index]),
                "posterior_95_width": float(2.0 * _Z_95 * posterior_sd[index]),
                "posterior_to_prior_sd_ratio": sd_ratio,
                "identifiable": identifiable,
                "recovery_rmse": float(parameter_rmse[index]),
                "empirical_95_coverage": coverage,
                "coverage_calibrated": recovered,
            }
        )
    stable_fit = variants == 1 and all_identifiable and all_recovered
    calibrated_prediction = (
        _coverage_ok(withheld_coverage, specification)
        and _coverage_ok(heldout_variant_coverage, specification)
        and withheld_rmse <= noise
        and heldout_variant_rmse <= noise
    )
    return {
        "noise_fraction_of_zero_field_signal": noise,
        "field_count_including_zero_control": len(fields),
        "fields_tesla": list(fields),
        "replicates_per_field": replicates,
        "measured_variant_count": variants,
        "total_measurement_count": len(fields) * replicates * variants,
        "parameters": parameters,
        "all_sensitive_parameters_identifiable": all_identifiable,
        "all_parameter_intervals_calibrated": all_recovered,
        "stable_fit_of_one_variant": stable_fit,
        "withheld_200_microtesla": {
            "response_rmse": withheld_rmse,
            "empirical_95_coverage": withheld_coverage,
            "posterior_95_width": float(2.0 * _Z_95 * evaluation_sd[withheld_index]),
        },
        "withheld_exchangeable_variant": {
            "evaluation_fields_tesla": list(_FIELDS_TESLA[1:]),
            "response_rmse": heldout_variant_rmse,
            "mean_empirical_95_coverage": heldout_variant_coverage,
            "maximum_posterior_95_width": float(2.0 * _Z_95 * np.max(evaluation_sd)),
            "assumption": "Unmeasured variant shares the fitted log-parameter offsets exactly.",
        },
        "calibrated_withheld_variant_prediction": calibrated_prediction,
    }


def _smallest(
    designs: list[dict[str, object]],
    noise: float,
    success_key: str,
) -> dict[str, object] | None:
    candidates = [
        design
        for design in designs
        if design["noise_fraction_of_zero_field_signal"] == noise and design[success_key] is True
    ]
    if not candidates:
        return None
    winner = min(
        candidates,
        key=lambda item: (
            cast(int, item["total_measurement_count"]),
            cast(int, item["measured_variant_count"]),
            cast(int, item["field_count_including_zero_control"]),
            cast(int, item["replicates_per_field"]),
        ),
    )
    return {
        key: winner[key]
        for key in (
            "total_measurement_count",
            "field_count_including_zero_control",
            "replicates_per_field",
            "measured_variant_count",
            "fields_tesla",
        )
    }


def _plain_summary(parent_tables: list[dict[str, object]]) -> str:
    clauses: list[str] = []
    for table in parent_tables:
        parent = cast(str, table["parent_system"])
        rows = cast(list[dict[str, object]], table["rows"])
        counts: list[str] = []
        for row in rows:
            percent = 100.0 * cast(float, row["noise_fraction_of_zero_field_signal"])
            design = row["smallest_withheld_variant_prediction"]
            count = (
                "not achieved"
                if design is None
                else str(cast(dict[str, object], design)["total_measurement_count"])
            )
            counts.append(f"{percent:g}% noise -> {count}")
        clauses.append(f"Synthetic {parent} shared-parameter prediction: {', '.join(counts)}.")
    return (
        " ".join(clauses)
        + " No swept one-variant design stably identified every retained physical parameter. "
        "These are optimistic lower bounds, not QBI noise estimates."
    )


def run_maeda_recovery_study(
    bundle_path: Path,
    qa_path: Path,
    specification: MaedaRecoverySpecification | None = None,
) -> dict[str, object]:
    """Run the complete deterministic-grid, seeded synthetic recovery study."""

    spec = specification or MaedaRecoverySpecification()
    profiles, sources = load_authenticated_recovery_profiles(bundle_path, qa_path)
    parent_results: list[dict[str, object]] = []
    summary_tables: list[dict[str, object]] = []
    for profile in profiles:
        dimension_ranking, selected_indices, selected_jacobian = _dimension_ranking(
            profile, spec.sensitivity_energy_cutoff
        )
        dimensions, _ = _jacobian(profile)
        selected_names = tuple(dimensions[index] for index in selected_indices)
        selected_fraction = cast(
            float,
            dimension_ranking[len(selected_names) - 1]["cumulative_squared_sensitivity_fraction"],
        )
        field_designs = {
            count: _choose_fields(selected_jacobian, count, spec.prior_log_parameter_sd)
            for count in spec.field_counts
        }
        designs = [
            _run_design(
                profile,
                selected_names,
                selected_jacobian,
                field_designs[field_count],
                noise,
                replicates,
                variants,
                spec,
            )
            for noise in spec.noise_fractions
            for field_count in spec.field_counts
            for replicates in spec.replicates_per_field
            for variants in spec.measured_variant_counts
        ]
        table_rows = [
            {
                "noise_fraction_of_zero_field_signal": noise,
                "smallest_stable_fit_one_variant": _smallest(
                    designs, noise, "stable_fit_of_one_variant"
                ),
                "smallest_withheld_variant_prediction": _smallest(
                    designs, noise, "calibrated_withheld_variant_prediction"
                ),
            }
            for noise in spec.noise_fractions
        ]
        summary_tables.append({"parent_system": profile.parent_system, "rows": table_rows})
        parent_results.append(
            {
                "parent_system": profile.parent_system,
                "family_ranking": _family_ranking(profile),
                "dimension_ranking": dimension_ranking,
                "selection_cutoff": spec.sensitivity_energy_cutoff,
                "selected_dimension_count": len(selected_names),
                "selected_dimensions": list(selected_names),
                "selected_cumulative_squared_sensitivity_fraction": selected_fraction,
                "field_designs": {str(key): list(value) for key, value in field_designs.items()},
                "design_results": designs,
                "minimum_measurement_table": table_rows,
            }
        )
    payload: dict[str, object] = {
        "schema_version": _SCHEMA,
        "claim_boundary": _CLAIM_BOUNDARY,
        "specification": asdict(spec),
        "specification_sha256": spec.specification_sha256,
        "sources": sources,
        "decision_rules": {
            "response": (
                "Normalized magnetic response (yield(B)-yield(0))/yield(0); the zero-field "
                "control is counted as a field measurement."
            ),
            "family_rank": (
                "RMS difference from the parent baseline response across the exact six source "
                "fields; baseline therefore ranks with zero effect."
            ),
            "dimension_rank": (
                "RMS centered finite-difference derivative with respect to a log-parameter "
                "offset; retain the smallest ranked prefix exceeding the declared cumulative "
                "squared-sensitivity cutoff."
            ),
            "interpolation": (
                "Piecewise-linear interpolation of authenticated OAT responses; no interpolated "
                "point is treated as new simulator evidence."
            ),
            "noise": (
                "Independent Gaussian raw-measurement noise at the swept fraction of the "
                "zero-field signal. Contrasts share the same zero-field mean, so their "
                "covariance includes the common reference noise."
            ),
            "posterior": (
                "Analytic linear-Gaussian posterior for shared log-parameter offsets with the "
                "declared zero-mean independent Gaussian prior."
            ),
            "identifiable": (
                "A parameter's posterior standard deviation is no more than the declared ratio "
                "of its prior standard deviation; all retained parameters must pass for a stable "
                "fit."
            ),
            "stable_fit_one_variant": (
                "Exactly one measured variant, every retained parameter identifiable, and every "
                "fixed-truth empirical 95% interval coverage within the declared bounds."
            ),
            "calibrated_withheld_variant_prediction": (
                "Both withheld-200-microtesla and mean held-out-variant 95% coverages lie within "
                "the declared bounds, and both response RMSE values are no larger than the "
                "assumed per-measurement noise fraction."
            ),
            "variant_transfer": (
                "The unmeasured synthetic variant shares the fitted parameter offsets exactly; "
                "this does not test mutation-to-parameter prediction."
            ),
        },
        "parent_results": parent_results,
        "minimum_measurement_tables": summary_tables,
        "plain_english_summary": _plain_summary(summary_tables),
    }
    result_sha256 = canonical_sha256(payload)
    return {**payload, "result_sha256": result_sha256}


def publish_maeda_recovery_study(
    study: dict[str, object],
    output_root: Path,
) -> Path:
    """Publish one immutable content-addressed synthetic-study JSON document."""

    result_sha256 = study.get("result_sha256")
    if not isinstance(result_sha256, str) or result_sha256 != canonical_sha256(
        {key: value for key, value in study.items() if key != "result_sha256"}
    ):
        raise ValueError("recovery study result hash is invalid")
    destination = output_root / f"maeda-recovery-{result_sha256}.json"
    return publish_canonical_json_once(destination, study)


def recovery_study_json(study: dict[str, object]) -> bytes:
    """Serialize a completed study after checking its content identity."""

    result_sha256 = study.get("result_sha256")
    payload = {key: value for key, value in study.items() if key != "result_sha256"}
    if not isinstance(result_sha256, str) or canonical_sha256(payload) != result_sha256:
        raise ValueError("recovery study result hash is invalid")
    return canonical_json_bytes(study)


def load_recovery_study(path: Path) -> dict[str, object]:
    """Load and authenticate one generated recovery-study document."""

    raw = read_regular(path, "Maeda recovery study")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("Maeda recovery study is not valid JSON") from error
    if not isinstance(value, dict):
        raise ValueError("Maeda recovery study must contain one object")
    study = cast(dict[str, object], value)
    recovery_study_json(study)
    if path.name != f"maeda-recovery-{study['result_sha256']}.json":
        raise ValueError("Maeda recovery filename contradicts its content identity")
    return study
