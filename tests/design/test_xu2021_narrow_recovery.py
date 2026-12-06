"""Tests for the adaptive untouched-grid Cry4 recovery follow-up."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest

import paircraft.design.xu2021_local_recovery_runner as runner
from paircraft.design.xu2021_local_recovery import XuLocalRecoverySpecification
from paircraft.design.xu2021_narrow_recovery import (
    build_narrow_recovery_contract,
    load_narrow_recovery_contract,
    load_narrow_recovery_result,
    narrow_recovery_specification,
    publish_narrow_recovery_contract,
    run_narrow_recovery,
    validate_narrow_recovery_contract,
)
from paircraft.sweeps.storage import canonical_json_bytes, canonical_sha256


def _parent() -> tuple[dict[str, object], dict[str, object]]:
    baseline = {
        "log10_kf_per_second": 9.0,
        "log10_kr_per_second": 9.0,
        "optical_scale": 33.7834615356412,
        "processed_curve_rms": 0.010221655746427099,
    }
    result: dict[str, object] = {
        "result_sha256": "05c8cb2b3508285ddec8b4fe27581c2497841608b16535e6986bc4184cf84436",
        "exact_bundle_sha256": ("591e56cf51415e9b70041b0b591cff7ae867b294f814da3bcf3161d687e9553f"),
        "contract_sha256": ("2c4766a03726c6253b21071956b50b685adc1fc12eb384a4cf1f7cbe5c0a07f9"),
        "baseline_results": [
            {"baseline_index": 0},
            {"baseline_index": 1},
            {"baseline_index": 2, "baseline": baseline, "status": "refused"},
        ],
    }
    broad_contract: dict[str, object] = {
        "result_sha256": "2c4766a03726c6253b21071956b50b685adc1fc12eb384a4cf1f7cbe5c0a07f9",
        "baseline_centers": [baseline],
        "source_baseline_indices": [2],
    }
    bundle: dict[str, object] = {
        "result_sha256": "591e56cf51415e9b70041b0b591cff7ae867b294f814da3bcf3161d687e9553f",
        "jobs": list(runner._jobs(broad_contract, XuLocalRecoverySpecification())),
    }
    return result, bundle


def _contract() -> dict[str, object]:
    return build_narrow_recovery_contract(*_parent())


def _fake_record(job: dict[str, object]) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_version": "paircraft-xu2021-local-exact-job-v1",
        "job_sha256": canonical_sha256(job),
        "job": job,
        "result": {"deterministic_test_value": canonical_sha256(job)},
    }
    return {**payload, "record_sha256": canonical_sha256(payload)}


def _fake_result(
    contract: dict[str, object],
    specification: XuLocalRecoverySpecification,
    jobs: tuple[dict[str, object], ...],
    records: dict[str, dict[str, object]],
    bundle_sha: str,
    *,
    schema_version: str,
    claim_boundary: str,
    plain_english_summary: str,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_version": schema_version,
        "claim_boundary": claim_boundary,
        "plain_english_summary": plain_english_summary,
        "contract": contract,
        "specification_sha256": specification.specification_sha256,
        "job_count": len(jobs),
        "record_count": len(records),
        "exact_bundle_sha256": bundle_sha,
    }
    return {**payload, "result_sha256": canonical_sha256(payload)}


def test_narrow_contract_is_adaptive_content_addressed_and_round_trips(tmp_path: Path) -> None:
    contract = _contract()

    assert contract["study_design_status"] == (
        "adaptive_post_selection_follow_up_with_untouched_noncenter_grid"
    )
    assert validate_narrow_recovery_contract(contract) == contract["result_sha256"]
    path = publish_narrow_recovery_contract(contract, tmp_path)
    assert load_narrow_recovery_contract(path) == contract


def test_narrow_specification_and_exact_job_plan_are_frozen() -> None:
    specification = narrow_recovery_specification()
    jobs = runner._jobs(_contract(), specification)

    assert specification.rate_trust_radius_decades == 0.02
    assert specification.rate_difference_step_decades == 0.004
    assert specification.truth_rate_offsets_decades == (-0.01, 0.01)
    assert specification.prior_sd[:2] == (0.02 / 3.0, 0.02 / 3.0)
    assert specification.random_seed == 2026111802
    assert len(jobs) == 190
    assert len([job for job in jobs if job["role"] == "production"]) == 187
    assert len([job for job in jobs if job["role"] == "tight_diagnostic"]) == 3
    assert {job["baseline_index"] for job in jobs} == {2}


def test_narrow_noncenter_grid_is_untouched_and_reuses_only_center_jobs() -> None:
    narrow_jobs = runner._jobs(_contract(), narrow_recovery_specification())
    parent_result, _ = _parent()
    baseline = cast(list[dict[str, object]], parent_result["baseline_results"])[2]["baseline"]
    broad_contract: dict[str, object] = {
        "result_sha256": "2c4766a03726c6253b21071956b50b685adc1fc12eb384a4cf1f7cbe5c0a07f9",
        "baseline_centers": [baseline],
        "source_baseline_indices": [2],
    }
    broad_jobs = runner._jobs(broad_contract, XuLocalRecoverySpecification())
    broad_identities = {canonical_sha256(runner._solver_job_identity(job)) for job in broad_jobs}
    overlap = [
        job
        for job in narrow_jobs
        if canonical_sha256(runner._solver_job_identity(job)) in broad_identities
    ]

    assert len(overlap) == 14
    assert all(job["delta_log10_kf"] == 0.0 and job["delta_log10_kr"] == 0.0 for job in overlap)


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ({"study_design_status": "prospective"}, "frozen adaptive study"),
        ({"source_baseline_indices": [0]}, "frozen adaptive study"),
    ],
)
def test_narrow_contract_mutations_fail_closed(mutation: dict[str, object], message: str) -> None:
    contract = deepcopy(_contract())
    contract.update(mutation)
    payload = {key: value for key, value in contract.items() if key != "result_sha256"}
    contract["result_sha256"] = canonical_sha256(payload)

    with pytest.raises(ValueError, match=message):
        validate_narrow_recovery_contract(contract)


def test_parent_selection_identity_and_refusal_are_mandatory() -> None:
    result, bundle = _parent()
    selected = cast(list[dict[str, object]], result["baseline_results"])[2]
    selected["status"] = "conditional_synthetic_results_available"

    with pytest.raises(ValueError, match="selected baseline"):
        build_narrow_recovery_contract(result, bundle)


def test_narrow_runner_and_loader_replay_and_reconstruct(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contract_path = publish_narrow_recovery_contract(_contract(), tmp_path / "contracts")
    calls = 0

    def execute(job: dict[str, object]) -> dict[str, object]:
        nonlocal calls
        calls += 1
        return _fake_record(job)

    monkeypatch.setattr(runner, "_execute_job", execute)
    monkeypatch.setattr(runner, "_build_result", _fake_result)
    bundle_path, result_path, result = run_narrow_recovery(contract_path, tmp_path / "outputs")

    assert calls == 380
    assert result["job_count"] == 190
    assert "adaptive post-selection" in cast(str, result["plain_english_summary"])
    assert load_narrow_recovery_result(result_path, bundle_path) == result


def test_narrow_runner_refuses_mismatched_embedded_specification(tmp_path: Path) -> None:
    contract = deepcopy(_contract())
    specification = cast(dict[str, object], contract["specification"])
    specification["random_seed"] = 1
    payload = {key: value for key, value in contract.items() if key != "result_sha256"}
    contract["result_sha256"] = canonical_sha256(payload)
    path = tmp_path / f"xu2021-narrow-local-recovery-contract-{contract['result_sha256']}.json"
    path.write_text(canonical_json_bytes(contract).decode())

    with pytest.raises(ValueError, match="frozen adaptive study"):
        load_narrow_recovery_contract(path)
