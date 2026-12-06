import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from typing import cast

import pytest

import paircraft.design.xu2021_local_recovery_runner as runner
from paircraft.design.xu2021_local_recovery import (
    XuLocalRecoverySpecification,
    publish_xu_local_recovery_contract,
    xu_local_recovery_contract,
)
from paircraft.spin.xu2021 import Xu2021Figure4Specification
from paircraft.sweeps.storage import canonical_sha256


def _ridge_report() -> dict[str, object]:
    candidates: list[dict[str, object]] = []
    for index in range(4):
        candidates.append(
            {
                "log10_forward_rate_per_second": float(index + 5),
                "log10_back_recombination_rate_per_second": float(index + 6),
                "profiled_dimensionless_optical_scale": float(index + 1),
                "scaled_mapping_rms_residual": float(index + 1) / 100.0,
                "profiled_scale_on_domain_boundary": index == 3,
            }
        )
    payload: dict[str, object] = {
        "schema_version": "paircraft-xu2021-field-ridge-audit-v1",
        "source_series_id": "xu2021-fig2ab-de",
        "source_series_sha256": "1" * 64,
        "source_artifact_sha256": "2" * 64,
        "supporting_artifact_sha256": ["3" * 64],
        "conformance_result_sha256": "4" * 64,
        "solver_specification_sha256": Xu2021Figure4Specification().specification_sha256,
        "model_hypotheses": {"scaled": "xu2021-integrated-forward-yield-scaled-v1"},
        "coarse_candidates": candidates,
    }
    return {**payload, "result_sha256": canonical_sha256(payload)}


def _contract() -> dict[str, object]:
    return xu_local_recovery_contract(_ridge_report())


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
    schema_version: str = "paircraft-xu2021-local-recovery-result-v1",
    claim_boundary: str = runner._CLAIM_BOUNDARY,
    plain_english_summary: str = runner.BROAD_RUNNER_IDENTITY.plain_english_summary,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_version": "test-xu-runner-result-v1",
        "contract": contract,
        "specification_sha256": specification.specification_sha256,
        "job_count": len(jobs),
        "record_count": len(records),
        "exact_bundle_sha256": bundle_sha,
        "forwarded_schema_version": schema_version,
        "forwarded_claim_boundary": claim_boundary,
        "forwarded_plain_english_summary": plain_english_summary,
    }
    return {**payload, "result_sha256": canonical_sha256(payload)}


def _affine_solver_record(job: dict[str, object]) -> dict[str, object]:
    baseline = cast(dict[str, object], job["baseline"])
    log_kf = cast(float, baseline["log10_kf_per_second"]) + cast(float, job["delta_log10_kf"])
    log_kr = cast(float, baseline["log10_kr_per_second"]) + cast(float, job["delta_log10_kr"])
    field = cast(float, job["field_tesla"])
    forward = 0.5 + field * (0.001 * log_kf + 0.002 * log_kr)
    result = {
        "field_tesla": field,
        "back_recombination_rate_per_second": 10.0**log_kr,
        "forward_rate_per_second": 10.0**log_kf,
        "forward_yield": forward,
        "singlet_recombination_yield": 1.0 - forward,
        "relative_residual": 1e-12,
        "iterations": 1,
        "requested_relative_tolerance": cast(float, job["relative_tolerance"]),
        "restart": cast(int, job["restart"]),
        "maximum_restart_cycles": cast(int, job["maximum_restart_cycles"]),
        "specification": asdict(Xu2021Figure4Specification()),
        "model_id": Xu2021Figure4Specification().model_id,
        "solver": "scipy.sparse.linalg.gmres",
        "solver_version": "test",
        "claim_boundary": Xu2021Figure4Specification().claim_boundary,
    }
    payload: dict[str, object] = {
        "schema_version": "paircraft-xu2021-local-exact-job-v1",
        "job_sha256": canonical_sha256(job),
        "job": job,
        "result": result,
    }
    return {**payload, "record_sha256": canonical_sha256(payload)}


def test_exact_plan_has_frozen_complete_job_matrix() -> None:
    jobs = runner._jobs(_contract(), XuLocalRecoverySpecification())

    assert len(jobs) == 570
    assert len({canonical_sha256(job) for job in jobs}) == 570
    production = [job for job in jobs if job["role"] == "production"]
    tight = [job for job in jobs if job["role"] == "tight_diagnostic"]
    assert len(production) == 3 * 17 * 11
    assert len(tight) == 3 * 3
    assert {job["contract_sha256"] for job in jobs} == {_contract()["result_sha256"]}
    assert all(job["solver_specification_sha256"] for job in jobs)


def test_runner_replays_every_job_and_resumes_canonical_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contract_path = publish_xu_local_recovery_contract(_contract(), tmp_path / "contracts")
    calls = 0

    def execute(job: dict[str, object]) -> dict[str, object]:
        nonlocal calls
        calls += 1
        return _fake_record(job)

    monkeypatch.setattr(runner, "_execute_job", execute)
    monkeypatch.setattr(runner, "_build_result", _fake_result)
    bundle_path, result_path, _ = runner.run_xu2021_local_recovery(
        contract_path, tmp_path / "outputs"
    )
    assert calls == 2 * 570
    assert bundle_path.is_file()
    assert result_path.is_file()

    calls = 0
    runner.run_xu2021_local_recovery(contract_path, tmp_path / "outputs")
    assert calls == 570


def test_strict_loader_refuses_coherently_rehashed_scientific_mutation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contract_path = publish_xu_local_recovery_contract(_contract(), tmp_path / "contracts")
    monkeypatch.setattr(runner, "_execute_job", _fake_record)
    monkeypatch.setattr(runner, "_build_result", _fake_result)
    bundle_path, result_path, _ = runner.run_xu2021_local_recovery(
        contract_path, tmp_path / "outputs"
    )

    assert runner.load_xu2021_local_recovery_result(result_path, bundle_path)["job_count"] == 570
    mutated = json.loads(result_path.read_text())
    assert isinstance(mutated, dict)
    typed = cast(dict[str, object], mutated)
    typed["job_count"] = 1
    typed["result_sha256"] = canonical_sha256(
        {key: value for key, value in typed.items() if key != "result_sha256"}
    )
    mutation_path = tmp_path / "outputs" / f"xu2021-local-recovery-{typed['result_sha256']}.json"
    mutation_path.write_text(json.dumps(typed, sort_keys=True, separators=(",", ":")))

    with pytest.raises(ValueError, match="not reproducible"):
        runner.load_xu2021_local_recovery_result(mutation_path, bundle_path)


def test_checkpoint_tampering_fails_closed(tmp_path: Path) -> None:
    job = runner._jobs(_contract(), XuLocalRecoverySpecification())[0]
    record = _fake_record(job)
    record_path = tmp_path / f"{canonical_sha256(job)}.json"
    record_path.write_text(json.dumps(record, sort_keys=True, separators=(",", ":")))
    tampered = deepcopy(record)
    cast(dict[str, object], tampered["result"])["deterministic_test_value"] = "forged"
    record_path.write_text(json.dumps(tampered, sort_keys=True, separators=(",", ":")))

    with pytest.raises(ValueError, match="content identity"):
        runner._load_or_execute(job, tmp_path)


def test_compatible_checkpoint_rebinding_preserves_only_solver_identical_results(
    tmp_path: Path,
) -> None:
    old_job = runner._jobs(_contract(), XuLocalRecoverySpecification())[0]
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    old_record = _fake_record(old_job)
    (source / f"{canonical_sha256(old_job)}.json").write_text(
        json.dumps(old_record, sort_keys=True, separators=(",", ":"))
    )
    new_job = {**old_job, "contract_sha256": "f" * 64}

    runner._seed_compatible_checkpoints(source, (new_job,), destination)

    rebound_path = destination / f"{canonical_sha256(new_job)}.json"
    rebound = json.loads(rebound_path.read_text())
    assert rebound["job"] == new_job
    assert rebound["result"] == old_record["result"]

    changed_job = {**new_job, "field_tesla": 0.123}
    second_destination = tmp_path / "second"
    second_destination.mkdir()
    runner._seed_compatible_checkpoints(source, (changed_job,), second_destination)
    assert list(second_destination.iterdir()) == []


def test_result_reconstruction_exercises_certified_design_and_refusal_boundaries() -> None:
    contract = _contract()
    specification = XuLocalRecoverySpecification()
    jobs = runner._jobs(contract, specification)
    records = {canonical_sha256(job): _affine_solver_record(job) for job in jobs}

    result = runner._build_result(contract, specification, jobs, records, "a" * 64)

    baselines = cast(list[dict[str, object]], result["baseline_results"])
    assert len(baselines) == 3
    assert all(item["status"] == "conditional_synthetic_results_available" for item in baselines)
    assert all(len(cast(list[object], item["design_rows"])) == 600 for item in baselines)
    assert result["withheld_variant_prediction"] == {
        "status": "refused_missing_variant_to_parameter_forward_map",
        "reason": (
            "The Xu reduced model has no authenticated mapping from a Cry4 variant to reaction "
            "rates, optical scale, or hyperfine parameters."
        ),
    }
