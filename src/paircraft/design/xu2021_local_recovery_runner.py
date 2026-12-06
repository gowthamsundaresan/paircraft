"""Crash-resumable exact Cry4 local-recovery execution and synthetic design."""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Callable
from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import combinations, product
from math import sqrt
from pathlib import Path
from typing import Final, cast

import numpy as np
from numpy.typing import NDArray

from paircraft.design.xu2021_local_recovery import (
    XuLocalBaseline,
    XuLocalLinearModel,
    XuLocalRecoverySpecification,
    YieldEvaluator,
    build_local_linear_model,
    certify_local_linear_model,
    load_xu_local_recovery_contract,
    shared_reference_contrast_covariance,
    validate_xu_local_recovery_contract,
)
from paircraft.spin.xu2021 import (
    Xu2021Figure4Specification,
    Xu2021ReactionYield,
    solve_xu2021_reaction_yield,
)
from paircraft.sweeps.storage import (
    DirectoryIdentity,
    acquire_lock,
    canonical_json_bytes,
    canonical_sha256,
    directory_identity,
    load_canonical_json_bytes,
    lstat_directory,
    publish_canonical_json_once,
    read_regular,
    require_directory_identity,
    require_locked_path,
)

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
_SCHEMA: Final = "paircraft-xu2021-local-recovery-result-v1"
_JOB_SCHEMA: Final = "paircraft-xu2021-local-exact-job-v1"
_MODEL_IDENTITY: Final = "xu2021-figure4-specification-plus-paircraft-solver-v1"
_Z95: Final = 1.959963984540054
_Z99: Final = 2.5758293035489004
_CLAIM_BOUNDARY: Final = (
    "Synthetic local recovery conditional on the fixed Xu 2021 reduced spin model, contract-"
    "supplied baseline hypotheses whose ridge calculation is not independently replay-"
    "authenticated here, declared priors/noise, and an unvalidated optical scale. Counts are "
    "conditional lower bounds if the reduced model is correct; they are not experimental sample-"
    "size guarantees, global calibration, variant prediction, or MagLOV evidence."
)
_PARAMETERS: Final = (
    {
        "name": "delta_log10_kf",
        "unit": "log10(s^-1)",
        "meaning": "offset from the selected spin-independent forward-rate baseline",
    },
    {
        "name": "delta_log10_kr",
        "unit": "log10(s^-1)",
        "meaning": "offset from the selected singlet back-recombination-rate baseline",
    },
    {
        "name": "relative_optical_scale_offset",
        "unit": "1",
        "meaning": "relative offset from the unvalidated optical-scale baseline",
    },
)


@dataclass(frozen=True, slots=True)
class RecoveryRunnerIdentity:
    """Content and filename identities for one fixed Cry4 recovery study."""

    lock_prefix: str
    exact_prefix: str
    result_prefix: str
    bundle_schema: str
    result_schema: str
    claim_boundary: str
    plain_english_summary: str


BROAD_RUNNER_IDENTITY: Final = RecoveryRunnerIdentity(
    lock_prefix="xu2021-local-exact",
    exact_prefix="xu2021-local-exact",
    result_prefix="xu2021-local-recovery",
    bundle_schema="paircraft-xu2021-local-exact-bundle-v1",
    result_schema=_SCHEMA,
    claim_boundary=_CLAIM_BOUNDARY,
    plain_english_summary=(
        "These are synthetic local lower bounds under the fixed Xu reduced model. "
        "Each baseline is reported separately; failed certificates produce no "
        "measurement recommendation."
    ),
)


def run_xu2021_local_recovery(
    contract_path: Path,
    output_root: Path,
    *,
    compatible_checkpoint_dir: Path | None = None,
) -> tuple[Path, Path, dict[str, object]]:
    """Execute/resume all exact jobs, authenticate them, and publish the recovery result."""

    return run_xu2021_recovery_contract(
        load_xu_local_recovery_contract(contract_path),
        XuLocalRecoverySpecification(),
        output_root,
        BROAD_RUNNER_IDENTITY,
        compatible_checkpoint_dir=compatible_checkpoint_dir,
    )


def run_xu2021_recovery_contract(
    contract: dict[str, object],
    specification: XuLocalRecoverySpecification,
    output_root: Path,
    identity: RecoveryRunnerIdentity,
    *,
    compatible_checkpoint_dir: Path | None = None,
) -> tuple[Path, Path, dict[str, object]]:
    """Execute one already-validated fixed Cry4 recovery contract."""

    _require_specification_binding(contract, specification)
    output_root.mkdir(parents=True, mode=0o700, exist_ok=True)
    root_identity = directory_identity(output_root, "Xu output root")
    contract_sha = cast(str, contract["result_sha256"])
    lock_path = output_root / f".{identity.lock_prefix}-{contract_sha}.lock"
    lock = acquire_lock(lock_path, expected_parent_identity=root_identity)
    try:
        return _run_locked(
            contract,
            output_root,
            root_identity,
            lock_path,
            lock,
            compatible_checkpoint_dir,
            specification,
            identity,
        )
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        os.close(lock)


def _run_locked(
    contract: dict[str, object],
    output_root: Path,
    root_identity: DirectoryIdentity,
    lock_path: Path,
    lock: int,
    compatible_checkpoint_dir: Path | None,
    spec: XuLocalRecoverySpecification,
    identity: RecoveryRunnerIdentity,
) -> tuple[Path, Path, dict[str, object]]:
    """Run while holding the content-addressed cooperative writer lock."""

    typed_root_identity = directory_identity(output_root, "Xu output root")
    if typed_root_identity != root_identity:
        raise ValueError("Xu output root was replaced before execution")
    require_locked_path(
        lock_path,
        lock,
        expected_parent_identity=typed_root_identity,
    )
    contract_sha = cast(str, contract["result_sha256"])
    jobs = _jobs(contract, spec)
    cache = output_root / f".{identity.exact_prefix}-{contract_sha}.partial"
    records_dir = cache / "records"
    if cache.exists() or cache.is_symlink():
        lstat_directory(cache, "Xu partial workspace")
    else:
        cache.mkdir(mode=0o700)
    cache_identity = directory_identity(cache, "Xu partial workspace")
    if records_dir.exists() or records_dir.is_symlink():
        lstat_directory(records_dir, "Xu checkpoint directory")
    else:
        records_dir.mkdir(mode=0o700)
    records_identity = directory_identity(records_dir, "Xu checkpoint directory")
    if compatible_checkpoint_dir is not None:
        _seed_compatible_checkpoints(compatible_checkpoint_dir, jobs, records_dir)
    records: dict[str, dict[str, object]] = {}
    for job in jobs:
        require_directory_identity(cache, cache_identity, "Xu partial workspace")
        require_directory_identity(records_dir, records_identity, "Xu checkpoint directory")
        record = _load_or_execute(job, records_dir)
        records[cast(str, record["job_sha256"])] = record
    for job in jobs:
        expected = records[canonical_sha256(job)]
        replayed = _execute_job(job)
        if canonical_json_bytes(replayed) != canonical_json_bytes(expected):
            raise ValueError("Xu exact checkpoint does not reproduce the canonical solver output")
    bundle_payload: dict[str, object] = {
        "schema_version": identity.bundle_schema,
        "contract": contract,
        "contract_sha256": contract_sha,
        "solver_specification_sha256": Xu2021Figure4Specification().specification_sha256,
        "authenticated_by_full_replay": True,
        "job_count": len(jobs),
        "jobs": list(jobs),
        "records": [records[canonical_sha256(job)] for job in jobs],
    }
    bundle_sha = canonical_sha256(bundle_payload)
    bundle = {**bundle_payload, "result_sha256": bundle_sha}
    bundle_path = output_root / f"{identity.exact_prefix}-{bundle_sha}.bundle.json"
    _publish_or_verify(bundle_path, bundle, "Xu exact bundle")
    result = _build_result(
        contract,
        spec,
        jobs,
        records,
        bundle_sha,
        schema_version=identity.result_schema,
        claim_boundary=identity.claim_boundary,
        plain_english_summary=identity.plain_english_summary,
    )
    result_path = output_root / f"{identity.result_prefix}-{result['result_sha256']}.json"
    _publish_or_verify(result_path, result, "Xu local recovery result")
    require_directory_identity(output_root, typed_root_identity, "Xu output root")
    require_locked_path(lock_path, lock, expected_parent_identity=typed_root_identity)
    return bundle_path, result_path, result


def load_xu2021_local_recovery_result(
    result_path: Path,
    bundle_path: Path,
) -> dict[str, object]:
    """Strictly replay and reconstruct one published Cry4 recovery result."""

    return load_xu2021_recovery_result(
        result_path,
        bundle_path,
        XuLocalRecoverySpecification(),
        BROAD_RUNNER_IDENTITY,
        validate_xu_local_recovery_contract,
    )


def load_xu2021_recovery_result(
    result_path: Path,
    bundle_path: Path,
    specification: XuLocalRecoverySpecification,
    identity: RecoveryRunnerIdentity,
    contract_validator: Callable[[dict[str, object]], str],
) -> dict[str, object]:
    """Strictly replay one result for a fixed validated recovery-study identity."""

    result = load_canonical_json_bytes(
        read_regular(result_path, "Xu local recovery result"),
        label="Xu local recovery result",
    )
    bundle = load_canonical_json_bytes(
        read_regular(bundle_path, "Xu exact bundle"),
        label="Xu exact bundle",
    )
    result_sha = _as_str(result.get("result_sha256"))
    bundle_sha = _as_str(bundle.get("result_sha256"))
    if result_path.name != f"{identity.result_prefix}-{result_sha}.json":
        raise ValueError("Xu local recovery filename contradicts its content identity")
    if bundle_path.name != f"{identity.exact_prefix}-{bundle_sha}.bundle.json":
        raise ValueError("Xu exact bundle filename contradicts its content identity")
    if (
        canonical_sha256({key: value for key, value in result.items() if key != "result_sha256"})
        != result_sha
    ):
        raise ValueError("Xu local recovery result content identity is invalid")
    if (
        canonical_sha256({key: value for key, value in bundle.items() if key != "result_sha256"})
        != bundle_sha
    ):
        raise ValueError("Xu exact bundle content identity is invalid")
    embedded_contract = bundle.get("contract")
    if embedded_contract is None:
        embedded_contract = result.get("contract")
    if not isinstance(embedded_contract, dict):
        raise ValueError("Xu result lacks its embedded contract")
    contract = cast(dict[str, object], embedded_contract)
    contract_validator(contract)
    spec = specification
    _require_specification_binding(contract, spec)
    jobs = _jobs(contract, spec)
    if bundle.get("jobs") != list(jobs) or bundle.get("job_count") != len(jobs):
        raise ValueError("Xu exact bundle job plan is not reproducible")
    raw_records = bundle.get("records")
    if not isinstance(raw_records, list) or len(raw_records) != len(jobs):
        raise ValueError("Xu exact bundle record count is invalid")
    records: dict[str, dict[str, object]] = {}
    for job, raw_record in zip(jobs, raw_records, strict=True):
        if not isinstance(raw_record, dict):
            raise ValueError("Xu exact bundle record must be an object")
        record = cast(dict[str, object], raw_record)
        _validate_record(record, job)
        replayed = _execute_job(job)
        if canonical_json_bytes(record) != canonical_json_bytes(replayed):
            raise ValueError("Xu exact bundle does not reproduce the canonical solver output")
        records[canonical_sha256(job)] = record
    expected_bundle_payload = {
        "schema_version": identity.bundle_schema,
        "contract": contract,
        "contract_sha256": contract["result_sha256"],
        "solver_specification_sha256": Xu2021Figure4Specification().specification_sha256,
        "authenticated_by_full_replay": True,
        "job_count": len(jobs),
        "jobs": list(jobs),
        "records": [records[canonical_sha256(job)] for job in jobs],
    }
    expected_bundle = {
        **expected_bundle_payload,
        "result_sha256": canonical_sha256(expected_bundle_payload),
    }
    if bundle != expected_bundle:
        raise ValueError("Xu exact bundle is not reproducible")
    expected_result = _build_result(
        contract,
        spec,
        jobs,
        records,
        bundle_sha,
        schema_version=identity.result_schema,
        claim_boundary=identity.claim_boundary,
        plain_english_summary=identity.plain_english_summary,
    )
    if canonical_json_bytes(result) != canonical_json_bytes(expected_result):
        raise ValueError("Xu local recovery result is not reproducible")
    return result


def _jobs(
    contract: dict[str, object], spec: XuLocalRecoverySpecification
) -> tuple[dict[str, object], ...]:
    baselines = _baseline_entries(contract)
    radius = spec.rate_trust_radius_decades
    diff = spec.rate_difference_step_decades
    truth = spec.truth_rate_offsets_decades
    offsets = {
        (0.0, 0.0),
        (-diff, 0.0),
        (diff, 0.0),
        (0.0, -diff),
        (0.0, diff),
        (-radius, -radius),
        (-radius, 0.0),
        (-radius, radius),
        (0.0, -radius),
        (0.0, radius),
        (radius, -radius),
        (radius, 0.0),
        (radius, radius),
        *product(truth, repeat=2),
    }
    fields = (0.0, *spec.candidate_fields_tesla, spec.withheld_field_tesla)
    jobs: list[dict[str, object]] = []
    for baseline_index, baseline in baselines:
        for delta_kf, delta_kr in sorted(offsets):
            for field in fields:
                jobs.append(
                    _job(
                        contract,
                        baseline_index,
                        baseline,
                        delta_kf,
                        delta_kr,
                        field,
                        spec.production_solver_relative_tolerance,
                        "production",
                    )
                )
        for field in (0.0, 50e-6, spec.withheld_field_tesla):
            jobs.append(
                _job(
                    contract,
                    baseline_index,
                    baseline,
                    0.0,
                    0.0,
                    field,
                    spec.tight_solver_relative_tolerance,
                    "tight_diagnostic",
                )
            )
    return tuple(jobs)


def _job(
    contract: dict[str, object],
    baseline_index: int,
    baseline: XuLocalBaseline,
    delta_kf: float,
    delta_kr: float,
    field: float,
    tolerance: float,
    role: str,
) -> dict[str, object]:
    return {
        "schema_version": _JOB_SCHEMA,
        "contract_sha256": contract["result_sha256"],
        "solver_specification_sha256": Xu2021Figure4Specification().specification_sha256,
        "baseline_index": baseline_index,
        "baseline": asdict(baseline),
        "delta_log10_kf": delta_kf,
        "delta_log10_kr": delta_kr,
        "field_tesla": field,
        "relative_tolerance": tolerance,
        "restart": 100,
        "maximum_restart_cycles": 50,
        "role": role,
    }


def _load_or_execute(job: dict[str, object], records_dir: Path) -> dict[str, object]:
    job_sha = canonical_sha256(job)
    path = records_dir / f"{job_sha}.json"
    if path.exists():
        value = json.loads(read_regular(path, "Xu exact checkpoint"))
        if not isinstance(value, dict):
            raise ValueError("Xu exact checkpoint must contain one object")
        record = cast(dict[str, object], value)
        _validate_record(record, job)
        return record
    record = _execute_job(job)
    publish_canonical_json_once(path, record)
    return record


def _seed_compatible_checkpoints(
    source_records_dir: Path,
    jobs: tuple[dict[str, object], ...],
    destination_records_dir: Path,
) -> None:
    """Rebind solver-identical checkpoints; mandatory full replay still authenticates them."""

    lstat_directory(source_records_dir, "compatible Xu checkpoint directory")
    available: dict[str, dict[str, object]] = {}
    for path in sorted(source_records_dir.iterdir()):
        if path.suffix != ".json":
            raise ValueError("compatible Xu checkpoint directory contains an unexpected entry")
        record = load_canonical_json_bytes(
            read_regular(path, "compatible Xu checkpoint"),
            label="compatible Xu checkpoint",
        )
        old_job = record.get("job")
        if not isinstance(old_job, dict):
            raise ValueError("compatible Xu checkpoint lacks its original job")
        typed_old_job = cast(dict[str, object], old_job)
        _validate_record(record, typed_old_job)
        identity = canonical_sha256(_solver_job_identity(typed_old_job))
        if identity in available:
            raise ValueError("compatible Xu checkpoints contain duplicate solver inputs")
        available[identity] = record
    for job in jobs:
        path = destination_records_dir / f"{canonical_sha256(job)}.json"
        if path.exists() or path.is_symlink():
            continue
        source = available.get(canonical_sha256(_solver_job_identity(job)))
        if source is None:
            continue
        payload: dict[str, object] = {
            "schema_version": _JOB_SCHEMA,
            "job_sha256": canonical_sha256(job),
            "job": job,
            "result": source["result"],
        }
        publish_canonical_json_once(
            path,
            {**payload, "record_sha256": canonical_sha256(payload)},
        )


def _solver_job_identity(job: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in job.items() if key != "contract_sha256"}


def _execute_job(job: dict[str, object]) -> dict[str, object]:
    baseline = cast(dict[str, object], job["baseline"])
    kf = 10.0 ** (_as_float(baseline["log10_kf_per_second"]) + _as_float(job["delta_log10_kf"]))
    kr = 10.0 ** (_as_float(baseline["log10_kr_per_second"]) + _as_float(job["delta_log10_kr"]))
    solved = solve_xu2021_reaction_yield(
        _as_float(job["field_tesla"]),
        kr,
        kf,
        relative_tolerance=_as_float(job["relative_tolerance"]),
        restart=_as_int(job["restart"]),
        maximum_restart_cycles=_as_int(job["maximum_restart_cycles"]),
    )
    normalized_result = json.loads(canonical_json_bytes(asdict(solved)))
    if not isinstance(normalized_result, dict):
        raise AssertionError("serialized Xu solver result must be an object")
    payload: dict[str, object] = {
        "schema_version": _JOB_SCHEMA,
        "job_sha256": canonical_sha256(job),
        "job": job,
        "result": normalized_result,
    }
    return {**payload, "record_sha256": canonical_sha256(payload)}


def _validate_record(record: dict[str, object], job: dict[str, object]) -> None:
    payload = {key: value for key, value in record.items() if key != "record_sha256"}
    if record.get("record_sha256") != canonical_sha256(payload):
        raise ValueError("Xu exact checkpoint content identity is invalid")
    if record.get("job_sha256") != canonical_sha256(job) or record.get("job") != job:
        raise ValueError("Xu exact checkpoint is bound to a different job")


def _build_result(
    contract: dict[str, object],
    spec: XuLocalRecoverySpecification,
    jobs: tuple[dict[str, object], ...],
    records: dict[str, dict[str, object]],
    bundle_sha: str,
    *,
    schema_version: str = _SCHEMA,
    claim_boundary: str = _CLAIM_BOUNDARY,
    plain_english_summary: str = BROAD_RUNNER_IDENTITY.plain_english_summary,
) -> dict[str, object]:
    lookup = _yield_lookup(jobs, records, role="production")
    tight = _yield_lookup(jobs, records, role="tight_diagnostic")
    baseline_results: list[dict[str, object]] = []
    for baseline_index, baseline in _baseline_entries(contract):
        evaluator = _lookup_evaluator(lookup, baseline_index, baseline)
        model = build_local_linear_model(
            baseline,
            evaluator,
            evaluator_model_identity=_MODEL_IDENTITY,
            specification=spec,
        )
        certificate = certify_local_linear_model(
            model,
            evaluator,
            evaluator_model_identity=_MODEL_IDENTITY,
            specification=spec,
        )
        stability = _stability_diagnostic(lookup, tight, baseline_index, baseline, spec)
        if not cast(bool, certificate["passed"]) or not cast(bool, stability["passed"]):
            baseline_results.append(
                {
                    "baseline_index": baseline_index,
                    "baseline": asdict(baseline),
                    "certificate": certificate,
                    "numerical_stability": stability,
                    "status": "refused",
                    "design_rows": [],
                }
            )
            continue
        rows = _design_rows(baseline_index, baseline, model, evaluator, spec)
        baseline_results.append(
            {
                "baseline_index": baseline_index,
                "baseline": asdict(baseline),
                "certificate": certificate,
                "numerical_stability": stability,
                "status": "conditional_synthetic_results_available",
                "design_rows": rows,
                "minimum_by_scenario_and_noise": _minimum_rows(rows, spec),
            }
        )
    diagnostics = [cast(dict[str, object], record["result"]) for record in records.values()]
    payload: dict[str, object] = {
        "schema_version": schema_version,
        "claim_boundary": claim_boundary,
        "contract": contract,
        "contract_sha256": contract["result_sha256"],
        "specification": asdict(spec),
        "specification_sha256": spec.specification_sha256,
        "exact_bundle_sha256": bundle_sha,
        "solver_specification_sha256": Xu2021Figure4Specification().specification_sha256,
        "solver_diagnostics": {
            "maximum_relative_residual": max(
                _as_float(item["relative_residual"]) for item in diagnostics
            ),
            "iteration_range": [
                min(_as_int(item["iterations"]) for item in diagnostics),
                max(_as_int(item["iterations"]) for item in diagnostics),
            ],
        },
        "baseline_results": baseline_results,
        "baseline_provenance_status": contract["baseline_provenance_status"],
        "parameter_order": list(_PARAMETERS),
        "field_semantics": (
            "proposed ideal scalar magnetic flux density B; not a calibrated or measured field"
        ),
        "withheld_variant_prediction": {
            "status": "refused_missing_variant_to_parameter_forward_map",
            "reason": (
                "The Xu reduced model has no authenticated mapping from a Cry4 variant to "
                "reaction rates, optical scale, or hyperfine parameters."
            ),
        },
        "synthetic_noise_assumption": (
            "Gaussian contrast covariance is frozen at the local center for every displaced "
            "synthetic truth; this is an optimistic local-design approximation."
        ),
        "plain_english_summary": plain_english_summary,
    }
    if "study_design_status" in contract:
        payload["study_design_status"] = contract["study_design_status"]
    if "adaptive_selection_context" in contract:
        payload["adaptive_selection_context"] = contract["adaptive_selection_context"]
    return {**payload, "result_sha256": canonical_sha256(payload)}


def _yield_lookup(
    jobs: tuple[dict[str, object], ...],
    records: dict[str, dict[str, object]],
    *,
    role: str,
) -> dict[tuple[int, float, float, float], Xu2021ReactionYield]:
    output: dict[tuple[int, float, float, float], Xu2021ReactionYield] = {}
    for job in jobs:
        if job["role"] != role:
            continue
        result = cast(dict[str, object], records[canonical_sha256(job)]["result"])
        specification = Xu2021Figure4Specification()
        solved = Xu2021ReactionYield(
            field_tesla=_as_float(result["field_tesla"]),
            back_recombination_rate_per_second=_as_float(
                result["back_recombination_rate_per_second"]
            ),
            forward_rate_per_second=_as_float(result["forward_rate_per_second"]),
            forward_yield=_as_float(result["forward_yield"]),
            singlet_recombination_yield=_as_float(result["singlet_recombination_yield"]),
            relative_residual=_as_float(result["relative_residual"]),
            iterations=_as_int(result["iterations"]),
            requested_relative_tolerance=_as_float(result["requested_relative_tolerance"]),
            restart=_as_int(result["restart"]),
            maximum_restart_cycles=_as_int(result["maximum_restart_cycles"]),
            specification=specification,
            model_id=_as_str(result["model_id"]),
            solver=_as_str(result["solver"]),
            solver_version=_as_str(result["solver_version"]),
            claim_boundary=_as_str(result["claim_boundary"]),
        )
        key = (
            _as_int(job["baseline_index"]),
            _as_float(job["delta_log10_kf"]),
            _as_float(job["delta_log10_kr"]),
            _as_float(job["field_tesla"]),
        )
        output[key] = solved
    return output


def _lookup_evaluator(
    lookup: dict[tuple[int, float, float, float], Xu2021ReactionYield],
    baseline_index: int,
    baseline: XuLocalBaseline,
) -> YieldEvaluator:
    def evaluate(field: float, kr: float, kf: float) -> float:
        delta_kf = round(np.log10(kf) - baseline.log10_kf_per_second, 12)
        delta_kr = round(np.log10(kr) - baseline.log10_kr_per_second, 12)
        key = (baseline_index, delta_kf, delta_kr, round(field, 12))
        if key not in lookup:
            raise ValueError(f"exact Xu solve is absent for {key}")
        return lookup[key].forward_yield

    return evaluate


def _stability_diagnostic(
    production: dict[tuple[int, float, float, float], Xu2021ReactionYield],
    tight: dict[tuple[int, float, float, float], Xu2021ReactionYield],
    baseline_index: int,
    baseline: XuLocalBaseline,
    spec: XuLocalRecoverySpecification,
) -> dict[str, object]:
    fields = (50e-6, spec.withheld_field_tesla)
    production_zero = production[(baseline_index, 0.0, 0.0, 0.0)].forward_yield
    tight_zero = tight[(baseline_index, 0.0, 0.0, 0.0)].forward_yield
    differences: list[float] = []
    for field in fields:
        key = (baseline_index, 0.0, 0.0, round(field, 12))
        production_response = (
            baseline.optical_scale
            * (production[key].forward_yield - production_zero)
            / production_zero
        )
        tight_response = (
            baseline.optical_scale * (tight[key].forward_yield - tight_zero) / tight_zero
        )
        differences.append(abs(production_response - tight_response))
    maximum = max(differences)
    return {
        "maximum_absolute_normalized_response_difference": maximum,
        "limit": spec.numerical_response_stability_limit,
        "passed": maximum <= spec.numerical_response_stability_limit,
        "interpretation": "observed tolerance sensitivity, not a rigorous numerical error bound",
    }


def _design_rows(
    baseline_index: int,
    baseline: XuLocalBaseline,
    model: XuLocalLinearModel,
    evaluator: YieldEvaluator,
    spec: XuLocalRecoverySpecification,
) -> list[dict[str, object]]:
    fields_all = np.asarray(spec.candidate_fields_tesla, dtype=np.float64)
    center_all = np.asarray(model.center_response[:-1], dtype=np.float64)
    jac_all = np.asarray(model.jacobian[:-1], dtype=np.float64)
    scenarios: list[tuple[str, float | None, float | None]] = [("field_free_scale", None, None)]
    scenarios.extend(
        (f"field_constrained_scale_sd_{sd:g}", sd, None) for sd in spec.scale_constraint_sd
    )
    scenarios.extend(
        (f"field_plus_direct_kf_sd_{sd:g}", None, sd) for sd in spec.direct_log10_kf_constraint_sd
    )
    rows: list[dict[str, object]] = []
    for scenario, scale_sd, kf_sd in scenarios:
        for noise, replicates, field_count in product(
            spec.noise_fractions, spec.replicates_per_field, spec.field_counts_including_zero
        ):
            indices = _choose_fields(
                jac_all, center_all, noise, replicates, field_count - 1, spec, scale_sd, kf_sd
            )
            row = _recover_design(
                baseline_index,
                baseline,
                evaluator,
                fields_all[list(indices)],
                center_all[list(indices)],
                jac_all[list(indices)],
                scenario,
                scale_sd,
                kf_sd,
                noise,
                replicates,
                spec,
            )
            rows.append(row)
    return rows


def _choose_fields(
    jacobian: FloatArray,
    center: FloatArray,
    noise: float,
    replicates: int,
    count: int,
    spec: XuLocalRecoverySpecification,
    scale_sd: float | None,
    kf_sd: float | None,
) -> tuple[int, ...]:
    best: tuple[int, ...] | None = None
    best_score = -np.inf
    prior_precision = np.diag(1.0 / np.asarray(spec.prior_sd) ** 2)
    if scale_sd is not None:
        prior_precision[2, 2] += 1.0 / scale_sd**2
    if kf_sd is not None:
        prior_precision[0, 0] += 1.0 / kf_sd**2
    for indices in combinations(range(len(center)), count):
        covariance = shared_reference_contrast_covariance(
            noise, replicates, tuple(float(center[index]) for index in indices)
        )
        x = jacobian[list(indices)]
        precision = prior_precision + x.T @ np.linalg.solve(covariance, x)
        sign, score = np.linalg.slogdet(precision)
        if sign > 0 and (
            score > best_score or (score == best_score and (best is None or indices < best))
        ):
            best = indices
            best_score = float(score)
    if best is None:
        raise ArithmeticError("Cry4 field design lacks positive-definite posterior precision")
    return best


def _recover_design(
    baseline_index: int,
    baseline: XuLocalBaseline,
    evaluator: YieldEvaluator,
    fields: FloatArray,
    center: FloatArray,
    jacobian: FloatArray,
    scenario: str,
    scale_sd: float | None,
    kf_sd: float | None,
    noise: float,
    replicates: int,
    spec: XuLocalRecoverySpecification,
) -> dict[str, object]:
    covariance = shared_reference_contrast_covariance(
        noise, replicates, tuple(float(value) for value in center)
    )
    inverse_covariance = np.linalg.inv(covariance)
    prior_precision = np.diag(1.0 / np.asarray(spec.prior_sd) ** 2)
    extra_precision = np.zeros((3, 3), dtype=np.float64)
    if scale_sd is not None:
        extra_precision[2, 2] = 1.0 / scale_sd**2
    if kf_sd is not None:
        extra_precision[0, 0] = 1.0 / kf_sd**2
    posterior_covariance = np.linalg.inv(
        prior_precision + extra_precision + jacobian.T @ inverse_covariance @ jacobian
    )
    posterior_sd = np.sqrt(np.diag(posterior_covariance))
    truths = tuple(
        product(
            spec.truth_rate_offsets_decades,
            spec.truth_rate_offsets_decades,
            spec.truth_scale_offsets,
        )
    )
    parameter_covered: list[BoolArray] = []
    parameter_errors: list[FloatArray] = []
    withheld_errors: list[FloatArray] = []
    withheld_covered: list[BoolArray] = []
    local_valid: list[BoolArray] = []
    truth_summaries: list[dict[str, object]] = []
    for truth in truths:
        theta = np.asarray(truth, dtype=np.float64)
        exact = _exact_response(baseline, evaluator, fields, theta)
        exact_withheld = float(
            _exact_response(
                baseline,
                evaluator,
                np.asarray((spec.withheld_field_tesla,)),
                theta,
            )[0]
        )
        rng = np.random.default_rng(
            _seed(
                spec.random_seed,
                (baseline_index, scenario, noise, replicates, truth, fields.tolist()),
            )
        )
        observation_noise = rng.multivariate_normal(
            np.zeros(len(fields)), covariance, size=spec.monte_carlo_trials
        )
        rhs = (jacobian.T @ inverse_covariance @ (exact + observation_noise - center).T).T
        if scale_sd is not None:
            measured = theta[2] + rng.normal(0.0, scale_sd, size=spec.monte_carlo_trials)
            rhs[:, 2] += measured / scale_sd**2
        if kf_sd is not None:
            measured = theta[0] + rng.normal(0.0, kf_sd, size=spec.monte_carlo_trials)
            rhs[:, 0] += measured / kf_sd**2
        means = rhs @ posterior_covariance.T
        truth_parameter_errors = means - theta
        truth_parameter_covered = np.abs(truth_parameter_errors) <= _Z95 * posterior_sd
        truth_local_valid = np.all(
            np.abs(means) + _Z99 * posterior_sd
            <= np.asarray(
                (
                    spec.rate_trust_radius_decades,
                    spec.rate_trust_radius_decades,
                    spec.scale_offset_trust_radius,
                )
            ),
            axis=1,
        )
        parameter_errors.append(truth_parameter_errors)
        parameter_covered.append(truth_parameter_covered)
        local_valid.append(truth_local_valid)
        withheld_center = float(model_value_at_withheld(baseline, evaluator, spec))
        withheld_jacobian = _withheld_jacobian(baseline, evaluator, spec)
        predicted = withheld_center + means @ withheld_jacobian
        predictive_sd = sqrt(float(withheld_jacobian @ posterior_covariance @ withheld_jacobian))
        errors = predicted - exact_withheld
        truth_withheld_covered = np.abs(errors) <= _Z95 * predictive_sd
        withheld_errors.append(errors)
        withheld_covered.append(truth_withheld_covered)
        truth_coverage = np.mean(truth_parameter_covered, axis=0)
        truth_withheld_coverage = float(np.mean(truth_withheld_covered))
        truth_withheld_rmse = float(np.sqrt(np.mean(errors**2)))
        truth_summaries.append(
            {
                "truth": theta.tolist(),
                "parameter_95_coverage": truth_coverage.tolist(),
                "parameter_intervals_calibrated": bool(
                    np.all(
                        (truth_coverage >= spec.coverage_acceptance[0])
                        & (truth_coverage <= spec.coverage_acceptance[1])
                    )
                ),
                "local_validity_fraction": float(np.mean(truth_local_valid)),
                "withheld_200_microtesla": {
                    "response_rmse": truth_withheld_rmse,
                    "latent_mean_95_coverage": truth_withheld_coverage,
                    "prediction_calibrated": (
                        spec.coverage_acceptance[0]
                        <= truth_withheld_coverage
                        <= spec.coverage_acceptance[1]
                        and truth_withheld_rmse <= noise
                    ),
                },
            }
        )
    errors_all = np.vstack(parameter_errors)
    covered_all = np.vstack(parameter_covered)
    withheld_error_all = np.concatenate(withheld_errors)
    withheld_covered_all = np.concatenate(withheld_covered)
    local_valid_all = np.concatenate(local_valid)
    coverage = np.mean(covered_all, axis=0)
    ratios = posterior_sd / np.asarray(spec.prior_sd)
    identifiable = bool(np.all(ratios <= spec.identifiability_sd_ratio))
    intervals_calibrated = all(
        item["parameter_intervals_calibrated"] is True for item in truth_summaries
    )
    withheld_coverage = float(np.mean(withheld_covered_all))
    withheld_rmse = float(np.sqrt(np.mean(withheld_error_all**2)))
    prediction_calibrated = all(
        cast(dict[str, object], item["withheld_200_microtesla"])["prediction_calibrated"] is True
        for item in truth_summaries
    )
    minimum_local_validity = min(
        _as_float(item["local_validity_fraction"]) for item in truth_summaries
    )
    return {
        "scenario": scenario,
        "noise_fraction_of_zero_field_signal": noise,
        "proposed_ideal_flux_density_B_tesla": [0.0, *(float(value) for value in fields)],
        "field_count_including_zero": len(fields) + 1,
        "replicates_per_field": replicates,
        "total_raw_measurements": (len(fields) + 1) * replicates,
        "posterior_sd": posterior_sd.tolist(),
        "posterior_to_prior_sd_ratio": ratios.tolist(),
        "parameter_recovery_rmse": np.sqrt(np.mean(errors_all**2, axis=0)).tolist(),
        "parameter_95_coverage": coverage.tolist(),
        "truth_corner_results": truth_summaries,
        "parameter_identifiable": identifiable,
        "parameter_intervals_calibrated": intervals_calibrated,
        "local_validity_fraction": float(np.mean(local_valid_all)),
        "minimum_truth_corner_local_validity_fraction": minimum_local_validity,
        "withheld_200_microtesla": {
            "response_rmse": withheld_rmse,
            "latent_mean_95_coverage": withheld_coverage,
            "prediction_calibrated": prediction_calibrated,
        },
        "stable_parameter_fit": (
            identifiable
            and intervals_calibrated
            and minimum_local_validity >= spec.minimum_local_validity_fraction
        ),
        "synthetic_conditional_lower_bound": True,
    }


def model_value_at_withheld(
    baseline: XuLocalBaseline,
    evaluator: YieldEvaluator,
    spec: XuLocalRecoverySpecification,
) -> float:
    return float(
        _exact_response(baseline, evaluator, np.asarray((spec.withheld_field_tesla,)), np.zeros(3))[
            0
        ]
    )


def _withheld_jacobian(
    baseline: XuLocalBaseline,
    evaluator: YieldEvaluator,
    spec: XuLocalRecoverySpecification,
) -> FloatArray:
    step = spec.rate_difference_step_decades
    field = np.asarray((spec.withheld_field_tesla,))
    center = _exact_response(baseline, evaluator, field, np.zeros(3))[0]
    plus_kf = _exact_response(baseline, evaluator, field, np.asarray((step, 0.0, 0.0)))[0]
    minus_kf = _exact_response(baseline, evaluator, field, np.asarray((-step, 0.0, 0.0)))[0]
    plus_kr = _exact_response(baseline, evaluator, field, np.asarray((0.0, step, 0.0)))[0]
    minus_kr = _exact_response(baseline, evaluator, field, np.asarray((0.0, -step, 0.0)))[0]
    return np.asarray(
        ((plus_kf - minus_kf) / (2 * step), (plus_kr - minus_kr) / (2 * step), center)
    )


def _exact_response(
    baseline: XuLocalBaseline,
    evaluator: YieldEvaluator,
    fields: FloatArray,
    theta: FloatArray,
) -> FloatArray:
    kf = 10.0 ** (baseline.log10_kf_per_second + float(theta[0]))
    kr = 10.0 ** (baseline.log10_kr_per_second + float(theta[1]))
    scale = baseline.optical_scale * (1.0 + float(theta[2]))
    reference = evaluator(0.0, kr, kf)
    return np.asarray(
        [scale * (evaluator(float(field), kr, kf) - reference) / reference for field in fields]
    )


def _seed(root: int, key: object) -> int:
    digest = sha256(canonical_json_bytes({"root": root, "key": key})).digest()
    return int.from_bytes(digest[:8], "big")


def _minimum_rows(
    rows: list[dict[str, object]], spec: XuLocalRecoverySpecification
) -> list[dict[str, object]]:
    output: list[dict[str, object]] = []
    keys = sorted(
        {
            (_as_str(row["scenario"]), _as_float(row["noise_fraction_of_zero_field_signal"]))
            for row in rows
        }
    )
    for scenario, noise in keys:
        candidates = [
            row
            for row in rows
            if row["scenario"] == scenario
            and row["noise_fraction_of_zero_field_signal"] == noise
            and row["stable_parameter_fit"] is True
            and cast(dict[str, object], row["withheld_200_microtesla"])["prediction_calibrated"]
            is True
            and _as_float(row["local_validity_fraction"]) >= spec.minimum_local_validity_fraction
        ]
        best = (
            min(
                candidates,
                key=lambda item: (
                    _as_int(item["total_raw_measurements"]),
                    _as_int(item["field_count_including_zero"]),
                    _as_int(item["replicates_per_field"]),
                    canonical_json_bytes(item["proposed_ideal_flux_density_B_tesla"]),
                ),
            )
            if candidates
            else None
        )
        output.append(
            {
                "scenario": scenario,
                "noise_fraction": noise,
                "minimum": best,
                "status": "success" if best is not None else "never_succeeds",
            }
        )
    return output


def _baselines(contract: dict[str, object]) -> tuple[XuLocalBaseline, ...]:
    raw = cast(list[dict[str, object]], contract["baseline_centers"])
    return tuple(
        XuLocalBaseline(
            log10_kf_per_second=_as_float(item["log10_kf_per_second"]),
            log10_kr_per_second=_as_float(item["log10_kr_per_second"]),
            optical_scale=_as_float(item["optical_scale"]),
            processed_curve_rms=_as_float(item["processed_curve_rms"]),
        )
        for item in raw
    )


def _baseline_entries(
    contract: dict[str, object],
) -> tuple[tuple[int, XuLocalBaseline], ...]:
    baselines = _baselines(contract)
    raw_indices = contract.get("source_baseline_indices")
    if raw_indices is None:
        indices = tuple(range(len(baselines)))
    elif isinstance(raw_indices, list) and all(
        isinstance(item, int) and not isinstance(item, bool) for item in raw_indices
    ):
        indices = tuple(cast(list[int], raw_indices))
    else:
        raise ValueError("source baseline indices must be an integer array")
    if len(indices) != len(baselines) or len(set(indices)) != len(indices):
        raise ValueError("source baseline indices must uniquely match the baselines")
    return tuple(zip(indices, baselines, strict=True))


def _require_specification_binding(
    contract: dict[str, object], specification: XuLocalRecoverySpecification
) -> None:
    if contract.get("specification_sha256") != specification.specification_sha256:
        raise ValueError("Xu recovery contract contradicts the supplied specification")
    embedded = contract.get("specification")
    if embedded is not None and canonical_json_bytes(embedded) != canonical_json_bytes(
        asdict(specification)
    ):
        raise ValueError("Xu recovery contract contradicts the supplied specification")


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


def _publish_or_verify(path: Path, document: dict[str, object], label: str) -> None:
    expected = canonical_json_bytes(document)
    if path.exists():
        if read_regular(path, label) != expected:
            raise ValueError(f"existing {label} contradicts its content-addressed name")
        return
    publish_canonical_json_once(path, document)
