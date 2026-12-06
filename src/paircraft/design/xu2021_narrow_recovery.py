"""Adaptive, untouched-grid Cry4 narrow local-recovery follow-up."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Final, cast

from paircraft.design.xu2021_local_recovery import (
    NARROW_CLAIM_BOUNDARY,
    NARROW_SCHEMA,
    XuLocalRecoverySpecification,
)
from paircraft.design.xu2021_local_recovery_runner import (
    RecoveryRunnerIdentity,
    _jobs,
    _solver_job_identity,
    load_xu2021_local_recovery_result,
    load_xu2021_recovery_result,
    run_xu2021_recovery_contract,
)
from paircraft.sweeps.storage import (
    canonical_json_bytes,
    canonical_sha256,
    load_canonical_json_bytes,
    publish_canonical_json_once,
    read_regular,
)

_CONTRACT_SCHEMA: Final = "paircraft-xu2021-narrow-local-recovery-v1"
_RESULT_SCHEMA: Final = "paircraft-xu2021-narrow-local-recovery-result-v1"
_BUNDLE_SCHEMA: Final = "paircraft-xu2021-narrow-local-exact-bundle-v1"
_PARENT_CONTRACT_SHA: Final = "2c4766a03726c6253b21071956b50b685adc1fc12eb384a4cf1f7cbe5c0a07f9"
_PARENT_RESULT_SHA: Final = "05c8cb2b3508285ddec8b4fe27581c2497841608b16535e6986bc4184cf84436"
_PARENT_BUNDLE_SHA: Final = "591e56cf51415e9b70041b0b591cff7ae867b294f814da3bcf3161d687e9553f"
_SOURCE_BASELINE_INDEX: Final = 2
_BASELINE: Final = {
    "log10_kf_per_second": 9.0,
    "log10_kr_per_second": 9.0,
    "optical_scale": 33.7834615356412,
    "processed_curve_rms": 0.010221655746427099,
}
_CLAIM_BOUNDARY: Final = NARROW_CLAIM_BOUNDARY

NARROW_RUNNER_IDENTITY: Final = RecoveryRunnerIdentity(
    lock_prefix="xu2021-narrow-local-exact",
    exact_prefix="xu2021-narrow-local-exact",
    result_prefix="xu2021-narrow-local-recovery",
    bundle_schema=_BUNDLE_SCHEMA,
    result_schema=_RESULT_SCHEMA,
    claim_boundary=_CLAIM_BOUNDARY,
    plain_english_summary=(
        "This adaptive post-selection result uses baseline 2 and a narrowed exact grid chosen "
        "after inspecting the refused broad study. It is a synthetic conditional lower bound "
        "under the fixed Xu reduced model, not prospective evidence, continuous-domain proof, "
        "variant prediction, or a wet-lab measurement guarantee."
    ),
)


def narrow_recovery_specification() -> XuLocalRecoverySpecification:
    """Return the frozen adaptive follow-up assumptions."""

    return XuLocalRecoverySpecification(
        rate_trust_radius_decades=0.02,
        rate_difference_step_decades=0.004,
        prior_sd=(0.02 / 3.0, 0.02 / 3.0, 0.5 / 3.0),
        truth_rate_offsets_decades=(-0.01, 0.01),
        random_seed=2026111802,
        schema_version=NARROW_SCHEMA,
        claim_boundary=NARROW_CLAIM_BOUNDARY,
    )


def build_narrow_recovery_contract(
    parent_result: dict[str, object],
    parent_bundle: dict[str, object],
) -> dict[str, object]:
    """Build the fixed adaptive contract from strictly authenticated broad artifacts."""

    _require_parent(parent_result, parent_bundle)
    return _canonical_contract()


def prepare_narrow_recovery_contract(
    parent_result_path: Path,
    parent_bundle_path: Path,
    output_root: Path,
) -> Path:
    """Strictly replay the broad study and publish the adaptive follow-up contract."""

    parent_result = load_xu2021_local_recovery_result(parent_result_path, parent_bundle_path)
    parent_bundle = _load_parent_bundle(parent_bundle_path)
    contract = build_narrow_recovery_contract(parent_result, parent_bundle)
    return publish_narrow_recovery_contract(contract, output_root)


def publish_narrow_recovery_contract(contract: dict[str, object], output_root: Path) -> Path:
    """Publish one immutable adaptive Cry4 contract."""

    result_sha = validate_narrow_recovery_contract(contract)
    destination = output_root / f"xu2021-narrow-local-recovery-contract-{result_sha}.json"
    return publish_canonical_json_once(destination, contract)


def load_narrow_recovery_contract(path: Path) -> dict[str, object]:
    """Load and authenticate one adaptive Cry4 contract."""

    try:
        value = json.loads(read_regular(path, "narrow Cry4 recovery contract"))
    except json.JSONDecodeError as error:
        raise ValueError("narrow Cry4 recovery contract is not valid JSON") from error
    if not isinstance(value, dict):
        raise ValueError("narrow Cry4 recovery contract must contain one object")
    contract = cast(dict[str, object], value)
    result_sha = validate_narrow_recovery_contract(contract)
    if path.name != f"xu2021-narrow-local-recovery-contract-{result_sha}.json":
        raise ValueError("narrow Cry4 contract filename contradicts its content identity")
    return contract


def validate_narrow_recovery_contract(contract: dict[str, object]) -> str:
    """Authenticate the complete fixed adaptive contract."""

    result_sha = contract.get("result_sha256")
    payload = {key: value for key, value in contract.items() if key != "result_sha256"}
    if not isinstance(result_sha, str) or result_sha != canonical_sha256(payload):
        raise ValueError("narrow Cry4 contract content identity is invalid")
    if contract != _canonical_contract():
        raise ValueError("narrow Cry4 contract contradicts the frozen adaptive study")
    return result_sha


def run_narrow_recovery(
    contract_path: Path,
    output_root: Path,
    *,
    compatible_checkpoint_dir: Path | None = None,
) -> tuple[Path, Path, dict[str, object]]:
    """Execute and replay-authenticate the adaptive narrow study."""

    contract = load_narrow_recovery_contract(contract_path)
    return run_xu2021_recovery_contract(
        contract,
        narrow_recovery_specification(),
        output_root,
        NARROW_RUNNER_IDENTITY,
        compatible_checkpoint_dir=compatible_checkpoint_dir,
    )


def load_narrow_recovery_result(result_path: Path, bundle_path: Path) -> dict[str, object]:
    """Strictly replay and reconstruct one adaptive narrow result."""

    return load_xu2021_recovery_result(
        result_path,
        bundle_path,
        narrow_recovery_specification(),
        NARROW_RUNNER_IDENTITY,
        validate_narrow_recovery_contract,
    )


def _canonical_contract() -> dict[str, object]:
    spec = narrow_recovery_specification()
    specification = json.loads(canonical_json_bytes(asdict(spec)))
    payload: dict[str, object] = {
        "schema_version": _CONTRACT_SCHEMA,
        "claim_boundary": _CLAIM_BOUNDARY,
        "specification": specification,
        "specification_sha256": spec.specification_sha256,
        "system": "ErCry4 WT pH 8",
        "model_family_id": "xu2021-three-nitrogen-adaptive-narrow-local-linear-v1",
        "baseline_centers": [dict(_BASELINE)],
        "source_baseline_indices": [_SOURCE_BASELINE_INDEX],
        "baseline_provenance_status": (
            "contract_supplied_hypothesis_from_self_consistent_unreplayed_ridge_snapshot"
        ),
        "study_design_status": "adaptive_post_selection_follow_up_with_untouched_noncenter_grid",
        "adaptive_selection_context": {
            "parent_contract_sha256": _PARENT_CONTRACT_SHA,
            "parent_result_sha256": _PARENT_RESULT_SHA,
            "parent_exact_bundle_sha256": _PARENT_BUNDLE_SHA,
            "source_baseline_index": _SOURCE_BASELINE_INDEX,
            "selection_evidence_status": (
                "post_hoc_exploratory_read_of_generated_broad_truth_corners_and_refusal"
            ),
            "selection_evidence_authentication": "contextual_not_independently_replayed",
            "broad_outcome_exposed_rate_offsets_decades": [-0.025, 0.025],
            "narrow_noncenter_points_absent_from_broad_grid": True,
        },
        "candidate_fields_tesla": list(spec.candidate_fields_tesla),
        "withheld_field_tesla": spec.withheld_field_tesla,
        "observation_hypothesis": "A * [Phi_forward(B)-Phi_forward(0)] / Phi_forward(0)",
        "observation_scenarios": [
            "field_free_scale",
            "field_constrained_scale",
            "field_plus_direct_kf",
        ],
        "certificate_scope": "eight exact boundary points on the enumerated rate-offset grid",
        "execution_status": "pending_exact_narrow_local_certificate",
    }
    return {**payload, "result_sha256": canonical_sha256(payload)}


def _require_parent(parent_result: dict[str, object], parent_bundle: dict[str, object]) -> None:
    if (
        parent_result.get("result_sha256") != _PARENT_RESULT_SHA
        or parent_result.get("exact_bundle_sha256") != _PARENT_BUNDLE_SHA
        or parent_result.get("contract_sha256") != _PARENT_CONTRACT_SHA
        or parent_bundle.get("result_sha256") != _PARENT_BUNDLE_SHA
    ):
        raise ValueError("broad Cry4 parent identities do not match the frozen adaptive selection")
    baselines = parent_result.get("baseline_results")
    if not isinstance(baselines, list) or len(baselines) <= _SOURCE_BASELINE_INDEX:
        raise ValueError("broad Cry4 parent lacks the selected source baseline")
    selected = baselines[_SOURCE_BASELINE_INDEX]
    if (
        not isinstance(selected, dict)
        or selected.get("baseline_index") != _SOURCE_BASELINE_INDEX
        or selected.get("baseline") != _BASELINE
        or selected.get("status") != "refused"
    ):
        raise ValueError("broad Cry4 selected baseline contradicts the adaptive contract")
    _require_untouched_grid(parent_bundle)


def _require_untouched_grid(parent_bundle: dict[str, object]) -> None:
    raw_parent_jobs = parent_bundle.get("jobs")
    if not isinstance(raw_parent_jobs, list) or not all(
        isinstance(job, dict) for job in raw_parent_jobs
    ):
        raise ValueError("broad Cry4 parent lacks its authenticated exact job plan")
    parent_identities = {
        canonical_sha256(_solver_job_identity(cast(dict[str, object], job)))
        for job in raw_parent_jobs
    }
    narrow_jobs = _jobs(_canonical_contract(), narrow_recovery_specification())
    overlap = [
        job
        for job in narrow_jobs
        if canonical_sha256(_solver_job_identity(job)) in parent_identities
    ]
    if len(overlap) != 14 or any(
        job["delta_log10_kf"] != 0.0 or job["delta_log10_kr"] != 0.0 for job in overlap
    ):
        raise ValueError("adaptive Cry4 non-center grid is not untouched by the broad study")


def _load_parent_bundle(path: Path) -> dict[str, object]:
    bundle = load_canonical_json_bytes(
        read_regular(path, "broad Cry4 exact bundle"), label="broad Cry4 exact bundle"
    )
    result_sha = bundle.get("result_sha256")
    payload = {key: value for key, value in bundle.items() if key != "result_sha256"}
    if result_sha != canonical_sha256(payload):
        raise ValueError("broad Cry4 exact bundle content identity is invalid")
    return bundle
