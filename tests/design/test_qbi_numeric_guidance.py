"""Tests for strict result-backed QBI numeric guidance."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest

import paircraft.design.qbi_numeric_guidance as guidance
from paircraft.sweeps.storage import canonical_json_bytes, canonical_sha256


def _cry4(*, passed: bool = True) -> dict[str, object]:
    minimum: dict[str, object] = {
        "proposed_ideal_flux_density_B_tesla": [0.0, 5e-5, 1e-4],
        "field_count_including_zero": 3,
        "replicates_per_field": 5,
        "total_raw_measurements": 15,
        "posterior_sd": [0.001, 0.002, 0.03],
        "posterior_to_prior_sd_ratio": [0.15, 0.3, 0.2],
        "parameter_recovery_rmse": [0.0005, 0.001, 0.01],
        "parameter_95_coverage": [0.95, 0.94, 0.96],
        "parameter_identifiable": True,
        "parameter_intervals_calibrated": True,
        "stable_parameter_fit": True,
        "minimum_truth_corner_local_validity_fraction": 0.97,
        "withheld_200_microtesla": {
            "response_rmse": 0.0001,
            "latent_mean_95_coverage": 0.95,
            "prediction_calibrated": True,
        },
        "synthetic_conditional_lower_bound": True,
    }
    baseline: dict[str, object] = {
        "baseline_index": 2,
        "certificate": {"passed": passed},
        "numerical_stability": {"passed": True},
        "status": "conditional_synthetic_results_available" if passed else "refused",
        "design_rows": [],
    }
    if passed:
        baseline["minimum_by_scenario_and_noise"] = [
            {
                "scenario": "field_free_scale",
                "noise_fraction": 0.001,
                "status": "success",
                "minimum": minimum,
            }
        ]
    return {
        "result_sha256": "1" * 64,
        "exact_bundle_sha256": "2" * 64,
        "contract_sha256": "3" * 64,
        "specification_sha256": "4" * 64,
        "solver_specification_sha256": "b" * 64,
        "contract": {"source_baseline_indices": [2]},
        "specification": {
            "interval_probability": 0.95,
            "coverage_acceptance": [0.9, 0.99],
            "identifiability_sd_ratio": 0.5,
            "minimum_local_validity_fraction": 0.95,
            "local_error_limit": 5e-6,
            "scale_constraint_sd": [0.01, 0.05, 0.1],
            "direct_log10_kf_constraint_sd": [0.005, 0.01, 0.025, 0.05],
        },
        "parameter_order": [
            {"name": "delta_log10_kf", "unit": "log10(s^-1)"},
            {"name": "delta_log10_kr", "unit": "log10(s^-1)"},
            {"name": "relative_optical_scale_offset", "unit": "1"},
        ],
        "study_design_status": "adaptive_post_selection_follow_up_with_untouched_noncenter_grid",
        "baseline_provenance_status": "contract_supplied_hypothesis",
        "adaptive_selection_context": {
            "parent_result_sha256": "5" * 64,
            "parent_exact_bundle_sha256": "6" * 64,
            "parent_contract_sha256": "c" * 64,
            "selection_evidence_status": "post_hoc_exploratory_read",
            "selection_evidence_authentication": "contextual_not_independently_replayed",
        },
        "withheld_variant_prediction": {"status": "refused_missing_variant_forward_map"},
        "baseline_results": [baseline],
    }


def _broad_cry4() -> dict[str, object]:
    return {
        "result_sha256": "5" * 64,
        "exact_bundle_sha256": "6" * 64,
        "contract_sha256": "c" * 64,
        "baseline_results": [
            {
                "baseline_index": index,
                "status": "refused",
                "certificate": {"passed": False},
                "numerical_stability": {"passed": True},
            }
            for index in range(3)
        ],
    }


def _maglov2() -> dict[str, object]:
    minima: list[dict[str, object]] = []
    for index in range(90):
        minimum: dict[str, object] | None = None
        status = "never_succeeds"
        if index == 1:
            status = "success"
            minimum = {
                "state_dwell_seconds": 10.0,
                "frames_per_state": 45,
                "cycles": 3,
                "illumination_factors": [0.5, 1.0],
                "illumination_information_status": "multi_level_shared_amplitude",
                "illumination_condition_count": 2,
                "independent_acquisitions_per_illumination_condition": 3,
                "total_acquisition_series": 6,
                "camera_exposures_per_acquisition": 270,
                "total_camera_exposures": 1620,
                "posterior_sd": [0.01, 0.02],
                "posterior_to_prior_sd_ratio": [0.1, 0.2],
                "rate_parameter": "log10_k_rec_per_second",
                "rate_center": 0.0,
                "median_absolute_rate_error_decades": 0.03,
                "maximum_local_absolute_error": 0.001,
                "maximum_population_conservation_error": 1e-12,
                "standardized_jacobian_rank": 2,
                "local_certificate_passed": True,
                "effective_parameters_recovered": True,
                "timing_robustness_status": "refused_missing_measured_timestamps",
                "synthetic_conditional_lower_bound": True,
            }
        minima.append(
            {
                "family": "maglov2_four_state_effective_v1",
                "amplitude_center": -0.05,
                "noise_fraction": 0.001 + index * 1e-6,
                "direct_recovery_constraint": False,
                "timing_realization": "uniform_over_state",
                "status": status,
                "coverage_policy": [0.8, 0.98],
                "minimum": minimum,
            }
        )
    return {
        "result_sha256": "e477904b48cfe0b7876f28ea4ede5c9fc29c3febfdc18e88a8d6cec354a1f6b0",
        "contract_sha256": "8" * 64,
        "specification_sha256": "9" * 64,
        "ross_reference_inputs_sha256": "a" * 64,
        "contract": {"synthetic_observation_assumptions": ["Gaussian camera noise"]},
        "specification": {
            "exposure_seconds": 0.2,
            "interval_probability": 0.9,
            "coverage_acceptance": [0.8, 0.98],
            "identifiability_sd_ratio": 0.5,
            "local_absolute_error_limit": 0.005,
            "median_rate_error_limit_decades": 0.1,
            "standardized_rank_cutoff": 1e-8,
            "direct_recovery_log10_sd": 0.05,
            "direct_recovery_relative_sd": 0.1,
        },
        "family_status": [
            {
                "family": "maglov2_four_state_latent_yield_sensitivity_v1",
                "status": "refused_absolute_yields_nonidentifiable",
            }
        ],
        "minimum_conditional_designs_with_known_timestamps": minima,
        "field_semantics": "imposed OFF/ON yield only; no tesla-valued forward map",
        "timing_robust_minimum_status": "refused_missing_measured_timestamps",
        "tesla_optimization_status": "refused_missing_maglov2_field_to_yield_forward_map",
    }


def test_guidance_preserves_lane_boundaries_counts_and_refusals() -> None:
    document = guidance._build_guidance(_broad_cry4(), _cry4(), _maglov2())
    tables = cast(dict[str, dict[str, object]], document["model_observable_tables"])
    cry4 = tables["cry4"]
    maglov2 = tables["maglov2"]
    cry4_minimum = cast(list[dict[str, object]], cry4["minimum_by_scenario_and_noise"])[0]
    maglov_minima = cast(
        list[dict[str, object]], maglov2["minimum_conditional_designs_with_known_timestamps"]
    )

    assert cry4["source_broad_baseline_index"] == 2
    assert cast(dict[str, object], cry4_minimum["minimum"])["total_raw_measurements"] == 15
    assert len(maglov_minima) == 90
    selected = cast(dict[str, object], maglov_minima[1]["minimum"])
    assert selected["total_acquisition_series"] == 6
    assert selected["total_camera_exposures"] == 1620
    assert selected["illumination_factors"] == [0.5, 1.0]
    assert selected["rate_parameter"] == "log10_k_rec_per_second"
    assert maglov2["exposure_seconds"] == 0.2
    assert (
        "biological/preparation independence is not established"
        in cast(dict[str, str], maglov2["count_semantics"])[
            "independent_acquisitions_per_illumination_condition"
        ]
    )
    assert document["lane_status"] != {"timing_robust_minimum_status": "success"}


def test_refused_cry4_certificate_emits_no_numeric_count() -> None:
    document = guidance._build_guidance(_broad_cry4(), _cry4(passed=False), _maglov2())
    tables = cast(dict[str, dict[str, object]], document["model_observable_tables"])

    assert tables["cry4"]["status"] == "refused"
    assert tables["cry4"]["minimum_by_scenario_and_noise"] == []


def test_guidance_rejects_unfrozen_or_unlinked_sources() -> None:
    maglov2 = _maglov2()
    maglov2["result_sha256"] = "f" * 64
    with pytest.raises(ValueError, match="frozen accepted sweep"):
        guidance._build_guidance(_broad_cry4(), _cry4(), maglov2)

    broad = _broad_cry4()
    broad["result_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="not linked"):
        guidance._build_guidance(broad, _cry4(), _maglov2())


def test_publication_and_loading_require_strict_source_loaders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cry4 = _cry4()
    broad = _broad_cry4()
    maglov2 = _maglov2()
    monkeypatch.setattr(guidance, "load_xu2021_local_recovery_result", lambda *_: broad)
    monkeypatch.setattr(guidance, "load_narrow_recovery_result", lambda *_: cry4)
    monkeypatch.setattr(guidance, "load_maglov2_readout_sweep", lambda *_: maglov2)
    source = tmp_path / "source.json"
    bundle = tmp_path / "bundle.json"

    path, document = guidance.publish_qbi_numeric_guidance_from_paths(
        source, bundle, source, bundle, source, tmp_path
    )

    assert (
        guidance.load_qbi_numeric_guidance(
            path,
            broad_cry4_result_path=source,
            broad_cry4_bundle_path=bundle,
            cry4_result_path=source,
            cry4_bundle_path=bundle,
            maglov2_result_path=source,
        )
        == document
    )

    mutated = deepcopy(document)
    mutated["discovery_call_summary"] = "Overclaim."
    payload = {key: value for key, value in mutated.items() if key != "result_sha256"}
    mutated["result_sha256"] = canonical_sha256(payload)
    mutation_path = tmp_path / f"qbi-numeric-guidance-{mutated['result_sha256']}.json"
    mutation_path.write_bytes(canonical_json_bytes(mutated))
    with pytest.raises(ValueError, match="not reproducible"):
        guidance.load_qbi_numeric_guidance(
            mutation_path,
            broad_cry4_result_path=source,
            broad_cry4_bundle_path=bundle,
            cry4_result_path=source,
            cry4_bundle_path=bundle,
            maglov2_result_path=source,
        )


def test_strict_loader_failure_blocks_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*_: object) -> dict[str, object]:
        raise ValueError("source replay failed")

    monkeypatch.setattr(guidance, "load_xu2021_local_recovery_result", lambda *_: _broad_cry4())
    monkeypatch.setattr(guidance, "load_narrow_recovery_result", fail)

    with pytest.raises(ValueError, match="source replay failed"):
        guidance.publish_qbi_numeric_guidance_from_paths(
            tmp_path / "broad-result.json",
            tmp_path / "broad-bundle.json",
            tmp_path / "result.json",
            tmp_path / "bundle.json",
            tmp_path / "maglov.json",
            tmp_path,
        )
    assert not list(tmp_path.glob("qbi-numeric-guidance-*.json"))


def test_guidance_schema_helpers_fail_closed_on_malformed_sources() -> None:
    cry4 = _cry4()
    cry4["baseline_results"] = []
    with pytest.raises(ValueError, match="exactly one baseline"):
        guidance._build_guidance(_broad_cry4(), cry4, _maglov2())

    cry4 = _cry4()
    baseline = cast(list[dict[str, object]], cry4["baseline_results"])[0]
    baseline["status"] = "unknown"
    with pytest.raises(ValueError, match="unsupported baseline status"):
        guidance._build_guidance(_broad_cry4(), cry4, _maglov2())

    maglov2 = _maglov2()
    cast(list[object], maglov2["minimum_conditional_designs_with_known_timestamps"]).pop()
    with pytest.raises(ValueError, match="all 90"):
        guidance._build_guidance(_broad_cry4(), _cry4(), maglov2)

    with pytest.raises(ValueError, match="lacks required fields"):
        guidance._select({}, ("missing",))
    with pytest.raises(ValueError, match="must be an object"):
        guidance._as_object([], "value")
    with pytest.raises(ValueError, match="must be an array"):
        guidance._as_array({}, "value")


def test_guidance_loader_rejects_missing_or_filename_mismatched_identity(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    missing.write_bytes(canonical_json_bytes({"schema_version": "invalid"}))
    with pytest.raises(ValueError, match="lacks its content identity"):
        guidance.load_qbi_numeric_guidance(
            missing,
            broad_cry4_result_path=missing,
            broad_cry4_bundle_path=missing,
            cry4_result_path=missing,
            cry4_bundle_path=missing,
            maglov2_result_path=missing,
        )

    mismatch = tmp_path / "wrong-name.json"
    mismatch.write_bytes(canonical_json_bytes({"result_sha256": "a" * 64}))
    with pytest.raises(ValueError, match="filename contradicts"):
        guidance.load_qbi_numeric_guidance(
            mismatch,
            broad_cry4_result_path=mismatch,
            broad_cry4_bundle_path=mismatch,
            cry4_result_path=mismatch,
            cry4_bundle_path=mismatch,
            maglov2_result_path=mismatch,
        )
