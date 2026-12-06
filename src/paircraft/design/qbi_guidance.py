"""Cross-system QBI measurement guidance without cross-observable pooling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final, cast

from paircraft.design.maglov_readout import (
    load_maglov2_readout_design_contract,
    validate_maglov2_readout_design_contract,
)
from paircraft.design.xu2021_local_recovery import (
    load_xu_local_recovery_contract,
    validate_xu_local_recovery_contract,
)
from paircraft.sweeps.storage import canonical_sha256, publish_canonical_json_once, read_regular

_SCHEMA: Final = "paircraft-qbi-measurement-guidance-v1"
_CLAIM_BOUNDARY: Final = (
    "Federated synthetic measurement guidance. Cry4 absorbance and MagLOV2 fluorescence remain "
    "separate model/observable tables with separate units and assumptions. Shared requests concern "
    "experimental integrity only. There is no pooled measurement count, universal noise threshold, "
    "wet-lab sample-size guarantee, partnership claim, or calibrated MagLOV2 field prediction."
)


def build_qbi_measurement_guidance(
    cry4_contract: dict[str, object],
    maglov2_contract: dict[str, object],
) -> dict[str, object]:
    """Build a federated ask from authenticated lane contracts."""

    _validate_embedded_contract(
        cry4_contract, "paircraft-xu2021-local-recovery-v1", "Cry4 local contract"
    )
    _validate_embedded_contract(
        maglov2_contract,
        "paircraft-maglov2-synthetic-readout-design-v1",
        "MagLOV2 readout contract",
    )
    payload: dict[str, object] = {
        "schema_version": _SCHEMA,
        "claim_boundary": _CLAIM_BOUNDARY,
        "input_contracts": {
            "cry4": cry4_contract,
            "maglov2": maglov2_contract,
        },
        "input_results": [
            {
                "system_id": "ErCry4-WT-pH8",
                "model_family_id": cry4_contract["model_family_id"],
                "result_sha256": cry4_contract["result_sha256"],
                "observation_layer": "processed fractional 530-nm absorbance",
                "eligibility_status": "pending_exact_local_certificate",
            },
            {
                "system_id": "MagLOV2",
                "model_family_id": "maglov2-readout-candidate-federation-v1",
                "result_sha256": maglov2_contract["result_sha256"],
                "observation_layer": "exposure-integrated fluorescence",
                "eligibility_status": "readout_design_only",
            },
        ],
        "model_observable_tables": [
            {
                "system_id": "ErCry4-WT-pH8",
                "observation_layer": "processed fractional 530-nm absorbance",
                "observable_unit": "1",
                "design_control_id": "magnetic flux density B",
                "design_control_unit": "T",
                "control_evidence_status": "Xu-model local design; experimental calibration needed",
                "independence_unit": "independent preparation/acquisition",
                "status": "numeric rows pending exact local certificate",
            },
            {
                "system_id": "MagLOV2",
                "observation_layer": "exposure-integrated fluorescence",
                "observable_unit": "camera-dependent fluorescence unit",
                "design_control_id": "nominal OFF/ON control schedule",
                "design_control_unit": "state label and seconds",
                "control_evidence_status": "readout-only; no tesla optimization",
                "independence_unit": "independent preparation/acquisition",
                "status": "numeric rows pending synthetic schedule sweep",
            },
        ],
        "robust_core_ask": _robust_core_ask(),
        "model_specific_addons": {
            "Cry4": [
                "calibrated tesla-valued fields selected only after the exact local certificate",
                "shared-reference covariance-aware zero-field acquisitions",
                "independent measurement of effective spin-independent forward rate k_f",
            ],
            "MagLOV2": [
                "measured OFF/ON switch and exposure timestamps",
                "multiple calibrated illumination levels",
                "dark/background observations and recovery kinetics",
                "multiple calibrated B values to build the missing field-to-yield map",
            ],
        },
        "cross_model_exclusions": _cross_model_exclusions(),
        "discovery_call_summary": _discovery_call_summary(),
    }
    payload["result_sha256"] = canonical_sha256(payload)
    return payload


def build_qbi_measurement_guidance_from_paths(
    cry4_contract_path: Path,
    maglov2_contract_path: Path,
) -> dict[str, object]:
    """Load both authenticated lane contracts and build guidance."""

    return build_qbi_measurement_guidance(
        load_xu_local_recovery_contract(cry4_contract_path),
        load_maglov2_readout_design_contract(maglov2_contract_path),
    )


def publish_qbi_measurement_guidance(guidance: dict[str, object], output_root: Path) -> Path:
    """Publish one immutable QBI-guidance report."""

    result_sha256 = _authenticate_guidance(guidance)
    return publish_canonical_json_once(
        output_root / f"qbi-measurement-guidance-{result_sha256}.json", guidance
    )


def load_qbi_measurement_guidance(path: Path) -> dict[str, object]:
    """Load and authenticate one QBI-guidance report."""

    raw = read_regular(path, "QBI measurement guidance")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("QBI measurement guidance is not valid JSON") from error
    if not isinstance(value, dict):
        raise ValueError("QBI measurement guidance must contain one object")
    guidance = cast(dict[str, object], value)
    result_sha256 = _authenticate_guidance(guidance)
    if path.name != f"qbi-measurement-guidance-{result_sha256}.json":
        raise ValueError("QBI guidance filename contradicts its content identity")
    return guidance


def _validate_embedded_contract(
    contract: dict[str, object], expected_schema: str, label: str
) -> None:
    if expected_schema == "paircraft-xu2021-local-recovery-v1":
        validate_xu_local_recovery_contract(contract)
    elif expected_schema == "paircraft-maglov2-synthetic-readout-design-v1":
        validate_maglov2_readout_design_contract(contract)
    else:
        raise ValueError(f"{label} uses an unsupported schema")


def _authenticate_guidance(guidance: dict[str, object]) -> str:
    result_sha256 = guidance.get("result_sha256")
    payload = {key: value for key, value in guidance.items() if key != "result_sha256"}
    if guidance.get("schema_version") != _SCHEMA:
        raise ValueError("QBI measurement guidance uses an unsupported schema")
    if not isinstance(result_sha256, str) or result_sha256 != canonical_sha256(payload):
        raise ValueError("QBI measurement guidance content identity is invalid")
    if guidance.get("claim_boundary") != _CLAIM_BOUNDARY:
        raise ValueError("QBI measurement guidance contradicts its fixed claim boundary")
    if guidance.get("robust_core_ask") != _robust_core_ask():
        raise ValueError("QBI measurement guidance contradicts the robust core ask")
    if guidance.get("cross_model_exclusions") != _cross_model_exclusions():
        raise ValueError("QBI measurement guidance lacks the fixed cross-model exclusions")
    if guidance.get("discovery_call_summary") != _discovery_call_summary():
        raise ValueError("QBI measurement guidance contradicts the bounded call summary")
    inputs = guidance.get("input_contracts")
    if not isinstance(inputs, dict):
        raise ValueError("QBI measurement guidance lacks its authenticated input contracts")
    cry4 = inputs.get("cry4")
    maglov2 = inputs.get("maglov2")
    if not isinstance(cry4, dict) or not isinstance(maglov2, dict):
        raise ValueError("QBI measurement guidance input contracts are malformed")
    cry4_typed = cast(dict[str, object], cry4)
    maglov2_typed = cast(dict[str, object], maglov2)
    validate_xu_local_recovery_contract(cry4_typed)
    validate_maglov2_readout_design_contract(maglov2_typed)
    if guidance != build_qbi_measurement_guidance(cry4_typed, maglov2_typed):
        raise ValueError("QBI measurement guidance is not reproducible from its input contracts")
    return result_sha256


def _robust_core_ask() -> list[dict[str, object]]:
    requests = (
        ("construct_identity", "Exact construct and sequence identity"),
        ("independence_hierarchy", "Independent preparation, acquisition, and ROI identifiers"),
        ("field_calibration", "Calibrated field vector/readback including OFF residual field"),
        ("timing", "Acquired frame timestamps, exposure windows, and switch triggers"),
        ("conditions", "Wavelength, irradiance, temperature, oxygen, medium, and temporal mode"),
        ("raw_observations", "Raw or minimally processed observations with full hierarchy"),
        ("controls", "Dark/background and matched no-response controls"),
        ("replication", "Repeated same-construct acquisitions across preparations"),
    )
    return [
        {
            "ask_id": ask_id,
            "request": request,
            "support_type": "required_input",
            "status": "provisional_pending_numeric_lane_results",
        }
        for ask_id, request in requests
    ]


def _cross_model_exclusions() -> list[str]:
    return [
        "no pooled absorbance and fluorescence measurement count",
        "no universal noise threshold",
        "no conversion of coil current into B without a cited calibration",
        "no counting frames, cycles, cells, or ROI rows as independent experiments",
        "no MagLOV2 tesla optimization without a construct-specific field-to-yield map",
        "no Xu Figure 2d transient joined to the infinite-time yield model",
    ]


def _discovery_call_summary() -> str:
    return (
        "For Cry4, the published spin model lets Paircraft test which calibrated low-field points "
        "and independent k_f constraints reduce local uncertainty, conditional on an unvalidated "
        "optical map. For MagLOV2, Paircraft can design timestamped OFF/ON fluorescence "
        "acquisition "
        "and recovery measurements, but cannot honestly choose field strengths until calibrated B "
        "and a MagLOV2 field-to-yield map exist. We need independent preparations, exact construct "
        "identity, calibrated field including OFF residual, raw timestamped observations, "
        "illumination/temperature/oxygen/medium, and dark/background controls. Numeric matrices "
        "remain synthetic lower bounds until prospective measurements quantify model discrepancy."
    )
