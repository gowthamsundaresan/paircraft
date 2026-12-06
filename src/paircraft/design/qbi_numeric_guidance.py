"""Result-backed, cross-system numeric guidance for a QBI discovery call."""

from __future__ import annotations

from pathlib import Path
from typing import Final, cast

from paircraft.design.maglov_readout_sweep import load_maglov2_readout_sweep
from paircraft.design.xu2021_local_recovery_runner import load_xu2021_local_recovery_result
from paircraft.design.xu2021_narrow_recovery import load_narrow_recovery_result
from paircraft.sweeps.storage import (
    canonical_sha256,
    load_canonical_json_bytes,
    publish_canonical_json_once,
    read_regular,
)

_SCHEMA: Final = "paircraft-qbi-numeric-guidance-v2"
_CLAIM_BOUNDARY: Final = (
    "Federated synthetic guidance from a post-selected Cry4 exact-grid study and a MagLOV2 "
    "readout-only schedule study. The observables, units, counts, model families, timing "
    "interpretations, and uncertainty assumptions remain separate. This is not prospective "
    "evidence, experimental calibration, a universal noise threshold, a pooled sample-size "
    "estimate, a partnership claim, or a MagLOV2 magnetic-field prediction."
)
_ACCEPTED_MAGLOV2_RESULT_SHA: Final = (
    "e477904b48cfe0b7876f28ea4ede5c9fc29c3febfdc18e88a8d6cec354a1f6b0"
)


def publish_qbi_numeric_guidance_from_paths(
    broad_cry4_result_path: Path,
    broad_cry4_bundle_path: Path,
    cry4_result_path: Path,
    cry4_bundle_path: Path,
    maglov2_result_path: Path,
    output_root: Path,
) -> tuple[Path, dict[str, object]]:
    """Strictly authenticate both lanes and publish their bounded numeric guidance."""

    guidance = _build_guidance(
        load_xu2021_local_recovery_result(broad_cry4_result_path, broad_cry4_bundle_path),
        load_narrow_recovery_result(cry4_result_path, cry4_bundle_path),
        load_maglov2_readout_sweep(maglov2_result_path),
    )
    result_sha = cast(str, guidance["result_sha256"])
    path = publish_canonical_json_once(
        output_root / f"qbi-numeric-guidance-{result_sha}.json", guidance
    )
    return path, guidance


def load_qbi_numeric_guidance(
    path: Path,
    *,
    broad_cry4_result_path: Path,
    broad_cry4_bundle_path: Path,
    cry4_result_path: Path,
    cry4_bundle_path: Path,
    maglov2_result_path: Path,
) -> dict[str, object]:
    """Authenticate guidance by reconstructing it from both strict source loaders."""

    guidance = load_canonical_json_bytes(
        read_regular(path, "QBI numeric guidance"), label="QBI numeric guidance"
    )
    result_sha = guidance.get("result_sha256")
    if not isinstance(result_sha, str):
        raise ValueError("QBI numeric guidance lacks its content identity")
    if path.name != f"qbi-numeric-guidance-{result_sha}.json":
        raise ValueError("QBI numeric guidance filename contradicts its content identity")
    expected = _build_guidance(
        load_xu2021_local_recovery_result(broad_cry4_result_path, broad_cry4_bundle_path),
        load_narrow_recovery_result(cry4_result_path, cry4_bundle_path),
        load_maglov2_readout_sweep(maglov2_result_path),
    )
    if guidance != expected:
        raise ValueError("QBI numeric guidance is not reproducible from its strict source results")
    return guidance


def _build_guidance(
    broad_cry4: dict[str, object], cry4: dict[str, object], maglov2: dict[str, object]
) -> dict[str, object]:
    cry4_contract = _as_object(cry4.get("contract"), "Cry4 result contract")
    adaptive = _as_object(cry4.get("adaptive_selection_context"), "Cry4 adaptive selection context")
    _require_linked_sources(broad_cry4, cry4, maglov2, adaptive)
    payload: dict[str, object] = {
        "schema_version": _SCHEMA,
        "claim_boundary": _CLAIM_BOUNDARY,
        "input_result_identities": {
            "cry4": {
                "result_sha256": cry4["result_sha256"],
                "exact_bundle_sha256": cry4["exact_bundle_sha256"],
                "contract_sha256": cry4["contract_sha256"],
                "specification_sha256": cry4["specification_sha256"],
                "parent_broad_result_sha256": adaptive["parent_result_sha256"],
                "parent_broad_bundle_sha256": adaptive["parent_exact_bundle_sha256"],
                "parent_broad_contract_sha256": adaptive["parent_contract_sha256"],
                "solver_specification_sha256": cry4["solver_specification_sha256"],
            },
            "maglov2": {
                "result_sha256": maglov2["result_sha256"],
                "contract_sha256": maglov2["contract_sha256"],
                "specification_sha256": maglov2["specification_sha256"],
                "ross_reference_inputs_sha256": maglov2["ross_reference_inputs_sha256"],
            },
        },
        "lane_status": {
            "cry4": {
                "study_design_status": cry4["study_design_status"],
                "baseline_provenance_status": cry4["baseline_provenance_status"],
                "selection_evidence_status": adaptive["selection_evidence_status"],
                "selection_evidence_authentication": adaptive["selection_evidence_authentication"],
                "broad_baseline_outcomes": _broad_baseline_outcomes(broad_cry4),
                "variant_prediction": cry4["withheld_variant_prediction"],
            },
            "maglov2": {
                "timing_robust_minimum_status": maglov2["timing_robust_minimum_status"],
                "tesla_optimization_status": maglov2["tesla_optimization_status"],
                "family_status": maglov2["family_status"],
            },
        },
        "model_observable_tables": {
            "cry4": _cry4_table(cry4, cry4_contract),
            "maglov2": _maglov2_table(maglov2),
        },
        "robust_core_ask": _robust_core_ask(),
        "model_specific_addons": _model_specific_addons(),
        "cross_model_exclusions": _cross_model_exclusions(),
        "discovery_call_summary": _discovery_call_summary(),
    }
    return {**payload, "result_sha256": canonical_sha256(payload)}


def _require_linked_sources(
    broad_cry4: dict[str, object],
    cry4: dict[str, object],
    maglov2: dict[str, object],
    adaptive: dict[str, object],
) -> None:
    if (
        broad_cry4.get("result_sha256") != adaptive.get("parent_result_sha256")
        or broad_cry4.get("exact_bundle_sha256") != adaptive.get("parent_exact_bundle_sha256")
        or broad_cry4.get("contract_sha256") != adaptive.get("parent_contract_sha256")
    ):
        raise ValueError("adaptive Cry4 result is not linked to the supplied broad parent")
    if maglov2.get("result_sha256") != _ACCEPTED_MAGLOV2_RESULT_SHA:
        raise ValueError("MagLOV2 result is not the frozen accepted sweep")
    if cry4.get("study_design_status") != (
        "adaptive_post_selection_follow_up_with_untouched_noncenter_grid"
    ):
        raise ValueError("Cry4 result lacks the frozen adaptive study status")


def _broad_baseline_outcomes(broad_cry4: dict[str, object]) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    for raw in _as_array(broad_cry4.get("baseline_results"), "broad Cry4 baseline results"):
        baseline = _as_object(raw, "broad Cry4 baseline result")
        output.append(
            _select(baseline, ("baseline_index", "status", "certificate", "numerical_stability"))
        )
    return output


def _cry4_table(result: dict[str, object], contract: dict[str, object]) -> dict[str, object]:
    baselines = _as_array(result.get("baseline_results"), "Cry4 baseline results")
    if len(baselines) != 1:
        raise ValueError("adaptive Cry4 result must contain exactly one baseline")
    baseline = _as_object(baselines[0], "Cry4 baseline result")
    status = baseline.get("status")
    minima: list[dict[str, object]] = []
    if status == "conditional_synthetic_results_available":
        for raw in _as_array(baseline.get("minimum_by_scenario_and_noise"), "Cry4 minimum rows"):
            row = _as_object(raw, "Cry4 minimum row")
            minimum = row.get("minimum")
            entry: dict[str, object] = {
                "scenario": row["scenario"],
                "noise_fraction_of_zero_field_signal": row["noise_fraction"],
                "status": row["status"],
                "source_minimum_sha256": canonical_sha256(row),
                "minimum": None,
            }
            if minimum is not None:
                typed = _as_object(minimum, "Cry4 selected design row")
                entry["minimum"] = _select(
                    typed,
                    (
                        "proposed_ideal_flux_density_B_tesla",
                        "field_count_including_zero",
                        "replicates_per_field",
                        "total_raw_measurements",
                        "posterior_sd",
                        "posterior_to_prior_sd_ratio",
                        "parameter_recovery_rmse",
                        "parameter_95_coverage",
                        "parameter_identifiable",
                        "parameter_intervals_calibrated",
                        "stable_parameter_fit",
                        "minimum_truth_corner_local_validity_fraction",
                        "withheld_200_microtesla",
                        "synthetic_conditional_lower_bound",
                    ),
                )
                entry["source_design_row_sha256"] = canonical_sha256(typed)
            minima.append(entry)
    elif status != "refused":
        raise ValueError("adaptive Cry4 result has an unsupported baseline status")
    specification = _as_object(result.get("specification"), "Cry4 recovery specification")
    return {
        "system_id": "ErCry4-WT-pH8",
        "observation_layer": "processed fractional 530-nm absorbance",
        "observable_unit": "1",
        "design_control": "proposed ideal magnetic flux density B",
        "design_control_unit": "T",
        "contract_baseline_position": 0,
        "source_broad_baseline_index": _as_array(
            contract.get("source_baseline_indices"), "Cry4 source baseline indices"
        )[0],
        "status": status,
        "certificate": baseline["certificate"],
        "numerical_stability": baseline["numerical_stability"],
        "parameter_order": result["parameter_order"],
        "selection_criteria": _select(
            specification,
            (
                "interval_probability",
                "coverage_acceptance",
                "identifiability_sd_ratio",
                "minimum_local_validity_fraction",
                "local_error_limit",
            ),
        ),
        "scenario_constraint_semantics": {
            "field_free_scale": "no direct optical-scale or k_f constraint",
            "field_constrained_scale_sd": {
                "parameter": "relative_optical_scale_offset",
                "unit": "1",
                "allowed_standard_deviations": specification["scale_constraint_sd"],
            },
            "field_plus_direct_kf_sd": {
                "parameter": "delta_log10_kf",
                "unit": "log10(s^-1)",
                "allowed_standard_deviations": specification["direct_log10_kf_constraint_sd"],
            },
        },
        "minimum_by_scenario_and_noise": minima,
        "count_semantics": "fields x independent replicates for one synthetic local system",
        "refusal_policy": (
            "A refused certificate yields no numeric measurement count or recommendation."
        ),
    }


def _maglov2_table(result: dict[str, object]) -> dict[str, object]:
    minima: list[dict[str, object]] = []
    for raw in _as_array(
        result.get("minimum_conditional_designs_with_known_timestamps"),
        "MagLOV2 conditional minima",
    ):
        row = _as_object(raw, "MagLOV2 conditional minimum")
        entry: dict[str, object] = {
            **_select(
                row,
                (
                    "family",
                    "amplitude_center",
                    "direct_recovery_constraint",
                    "timing_realization",
                    "status",
                ),
            ),
            "noise_fraction_of_off_signal": row["noise_fraction"],
            "coverage_policy": row["coverage_policy"],
            "source_minimum_sha256": canonical_sha256(row),
            "minimum": None,
        }
        minimum = row.get("minimum")
        if minimum is not None:
            typed = _as_object(minimum, "MagLOV2 selected design row")
            entry["minimum"] = _select(
                typed,
                (
                    "state_dwell_seconds",
                    "frames_per_state",
                    "cycles",
                    "illumination_factors",
                    "illumination_information_status",
                    "illumination_condition_count",
                    "independent_acquisitions_per_illumination_condition",
                    "total_acquisition_series",
                    "camera_exposures_per_acquisition",
                    "total_camera_exposures",
                    "posterior_sd",
                    "posterior_to_prior_sd_ratio",
                    "rate_parameter",
                    "rate_center",
                    "median_absolute_rate_error_decades",
                    "maximum_local_absolute_error",
                    "maximum_population_conservation_error",
                    "standardized_jacobian_rank",
                    "local_certificate_passed",
                    "effective_parameters_recovered",
                    "timing_robustness_status",
                    "synthetic_conditional_lower_bound",
                ),
            )
            entry["source_design_row_sha256"] = canonical_sha256(typed)
        minima.append(entry)
    if len(minima) != 90:
        raise ValueError("MagLOV2 result must retain all 90 conditional design cells")
    contract = _as_object(result.get("contract"), "MagLOV2 result contract")
    specification = _as_object(result.get("specification"), "MagLOV2 sweep specification")
    return {
        "system_id": "MagLOV2",
        "observation_layer": "normalized exposure-integrated fluorescence contrast",
        "observable_unit": "1",
        "exposure_seconds": specification["exposure_seconds"],
        "parameter_schema_by_family": {
            "maglov2_empirical_single_tau_v1": [
                {"name": "effective_amplitude_offset", "unit": "1"},
                {"name": "log10_tau_seconds_offset", "unit": "decades"},
            ],
            "maglov2_four_state_effective_v1": [
                {"name": "effective_amplitude_offset", "unit": "1"},
                {"name": "log10_k_rec_per_second_offset", "unit": "decades"},
            ],
        },
        "selection_criteria": _select(
            specification,
            (
                "interval_probability",
                "coverage_acceptance",
                "identifiability_sd_ratio",
                "local_absolute_error_limit",
                "median_rate_error_limit_decades",
                "standardized_rank_cutoff",
                "direct_recovery_log10_sd",
                "direct_recovery_relative_sd",
            ),
        ),
        "minimum_conditional_designs_with_known_timestamps": minima,
        "count_semantics": {
            "independent_acquisitions_per_illumination_condition": (
                "assumed independent acquisition series per illumination condition in this "
                "synthetic model; biological/preparation independence is not established"
            ),
            "illumination_condition_count": "distinct imposed illumination settings",
            "total_acquisition_series": "product of acquisitions and illumination conditions",
            "total_camera_exposures": "frames only; not independent experiments",
        },
        "field_semantics": result["field_semantics"],
        "synthetic_observation_assumptions": contract["synthetic_observation_assumptions"],
        "timing_robust_minimum_status": result["timing_robust_minimum_status"],
        "tesla_optimization_status": result["tesla_optimization_status"],
    }


def _select(source: dict[str, object], keys: tuple[str, ...]) -> dict[str, object]:
    missing = [key for key in keys if key not in source]
    if missing:
        raise ValueError(f"source row lacks required fields: {', '.join(missing)}")
    return {key: source[key] for key in keys}


def _as_object(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return cast(dict[str, object], value)


def _as_array(value: object, label: str) -> list[object]:
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    return cast(list[object], value)


def _robust_core_ask() -> list[str]:
    return [
        "exact construct and sequence identity",
        "independent preparation, acquisition, and ROI identifiers",
        "calibrated field vector/readback including OFF residual field",
        "acquired frame timestamps, exposure windows, and switch triggers",
        "wavelength, irradiance, temperature, oxygen, medium, and temporal mode",
        "raw or minimally processed observations with the full independence hierarchy",
        "dark/background and matched no-response controls",
        "repeated same-construct acquisitions across independent preparations",
    ]


def _model_specific_addons() -> dict[str, list[str]]:
    return {
        "Cry4": [
            "measure an independent effective spin-independent forward rate k_f",
            "treat this adaptive local result as hypothesis generation, not prospective evidence",
        ],
        "MagLOV2": [
            "measure exact OFF/ON and exposure timing rather than choosing a timing interpretation",
            "measure several illumination levels and recovery kinetics",
            "measure calibrated B-dependent yield or fluorescence to build the missing forward map",
        ],
    }


def _cross_model_exclusions() -> list[str]:
    return [
        "no pooled Cry4 absorbance and MagLOV2 fluorescence count or noise threshold",
        "no treatment of adaptive Cry4 selection as prospective evidence",
        "no treatment of the Cry4 baseline as an authenticated experimental fit",
        "no comparison or ranking across MagLOV2 model families or timing interpretations",
        "no conversion of per-timing MagLOV2 minima into timing-robust advice",
        "no counting camera frames, cells, or ROI rows as independent experiments",
        "no MagLOV2 tesla optimization without a construct-specific field-to-yield forward map",
    ]


def _discovery_call_summary() -> str:
    return (
        "Paircraft can bring two bounded synthetic design studies to QBI. The adaptive Cry4 study "
        "asks whether a narrowly local reduced spin model can identify effective rates at declared "
        "noise levels; a failed exact certificate produces no numeric ask. The MagLOV2 study asks "
        "how timestamped OFF/ON fluorescence, illumination, and independent acquisitions constrain "
        "readout kinetics, but it cannot choose magnetic field strengths. The discovery call "
        "should therefore establish QBI's actual noise floor, independence hierarchy, timing, "
        "field calibration, and which microscopic or effective parameters can be measured directly."
    )
