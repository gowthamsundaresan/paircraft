"""Auditable MagLOV2 candidate-model readiness and QBI observable guidance.

The public literature supports a proposed FMN radical-anion/W89 radical-cation
mechanism and several calculated ingredients.  It does not yet support a complete,
construct-specific spin-to-fluorescence forward model.  This module makes that
boundary executable: missing inputs produce a successful, content-addressed refusal
rather than an assumption-filled numerical curve.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Final, cast

from paircraft.sweeps.storage import canonical_sha256, publish_canonical_json_once, read_regular

_SCHEMA: Final = "paircraft-maglov2-candidate-readiness-v1"
_CONSTRUCT_AA_SHA256: Final = "b9c12f623ad2100698bb4e96672c72f6360910e7cf34fac2705c39fe00c28b9b"
_FIELD_PREPRINT: Final = "https://doi.org/10.64898/2026.02.18.706690"
_PARAMETER_PREPRINT: Final = "https://doi.org/10.64898/2026.02.27.708212"
_ODMR_ARTICLE: Final = "https://doi.org/10.1038/s41586-025-09971-3"
_CLAIM_BOUNDARY: Final = (
    "Public-data readiness audit for a proposed MagLOV2 FMN radical-anion/W89 radical-cation "
    "candidate model. This is not a calibrated Hamiltonian, parameter posterior, uncertainty "
    "ensemble, magnetic-field prediction, fluorescence reproduction, mutation prediction, or "
    "wet-lab sample-size recommendation. Retrospective public outcomes are reference-only."
)


def build_maglov2_candidate_readiness() -> dict[str, object]:
    """Build the canonical public-evidence readiness audit and bounded QBI ask."""

    inputs = _candidate_inputs()
    blockers = [
        cast(str, item["blocker_code"])
        for item in inputs
        if item["simulator_readiness"] == "blocking"
    ]
    payload: dict[str, object] = {
        "schema_version": _SCHEMA,
        "claim_boundary": _CLAIM_BOUNDARY,
        "candidate_identity": {
            "system": "MagLOV2 R10 pRSET domain candidate",
            "domain_amino_acid_sha256": _CONSTRUCT_AA_SHA256,
            "sequence_length_amino_acids": 144,
            "sequence_source": "ENA source-exact pRSET construct normalized by Paircraft",
            "experiment_mapping_status": (
                "The field paper labels pRSET-MagLOV2 but does not bind its tested batch to this "
                "sequence hash; source-exact experimental mapping remains required."
            ),
            "proposed_radical_pair": "FMN radical anion / W89H radical cation",
            "radical_pair_evidence_status": "proposed_from_calculation_and_mechanistic_inference",
            "initial_spin_state_status": "triplet_birth_inferred_not_directly_measured",
        },
        "source_artifacts": [
            {
                "source": _PARAMETER_PREPRINT,
                "member": "bioRxiv v2 main PDF, posted 2026-08-28",
                "sha256": "fbc4cbdb3cd945928f3859575618ac8a29d48968416842079596effe585d041f",
                "publication_status": "preprint_not_peer_reviewed",
                "license": "CC BY-NC-ND 4.0",
            },
            {
                "source": _PARAMETER_PREPRINT,
                "member": "bioRxiv v2 supplementary PDF DC1/media-1.pdf",
                "sha256": "314ba79ee4f260bff3a7f1549338e02c4126ca10251f8e552958cee6973f7fe7",
                "publication_status": "preprint_supplement",
                "license": "CC BY-NC-ND 4.0",
            },
        ],
        "candidate_input_records": inputs,
        "readiness": {
            "execution_status": "refused",
            "solver_invoked": False,
            "numerical_curve_emitted": False,
            "feature_metrics_emitted": False,
            "blocker_codes": blockers,
            "reason": (
                "The public record lacks the complete, mutually consistent Hamiltonian, "
                "spin-selective kinetics, relaxation model, calibrated field vectors, and "
                "spin-to-fluorescence observation operator required for a quantitative "
                "MagLOV2 forward solve."
            ),
        },
        "retrospective_contract": _retrospective_contract(),
        "rights": {
            "scientific_reference_use": "eligible_with_stated_limitations",
            "commercial_computational_use": "not_established",
            "numerical_si_redistribution": "not_established",
            "source_license_note": (
                "The parameter preprint and its supplementary document are reported under "
                "CC BY-NC-ND 4.0; reusable numerical tensor arrays were not supplied, and "
                "scientific relevance is separate from commercial reuse rights."
            ),
        },
        "qbi_observable_ranking": _observable_ranking(),
        "plain_english_summary": (
            "Public work makes FMN/W89 the leading MagLOV2 candidate mechanism, but it does not "
            "yet define a complete forward model. Paircraft therefore refuses a numerical "
            "MagLOV2 prediction. The highest-value QBI contribution is a matched, "
            "vector-calibrated "
            "sub-mT fluorescence series with raw timing and independent preparations, followed by "
            "full ODMR spectra and matched radical-pair/recovery kinetics. Those observations "
            "would let Paircraft test identifiability and either calibrate or refuse the model."
        ),
    }
    payload["result_sha256"] = canonical_sha256(payload)
    return payload


def publish_maglov2_candidate_readiness(report: dict[str, object], output_root: Path) -> Path:
    """Publish one immutable readiness report."""

    result_sha256 = validate_maglov2_candidate_readiness(report)
    return publish_canonical_json_once(
        output_root / f"maglov2-candidate-readiness-{result_sha256}.json", report
    )


def load_maglov2_candidate_readiness(path: Path) -> dict[str, object]:
    """Load and authenticate one immutable readiness report."""

    raw = read_regular(path, "MagLOV2 candidate readiness report")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("MagLOV2 candidate readiness report is not valid JSON") from error
    if not isinstance(value, dict):
        raise ValueError("MagLOV2 candidate readiness report must contain one object")
    report = cast(dict[str, object], value)
    result_sha256 = validate_maglov2_candidate_readiness(report)
    if path.name != f"maglov2-candidate-readiness-{result_sha256}.json":
        raise ValueError("MagLOV2 candidate readiness filename contradicts its content identity")
    return report


def validate_maglov2_candidate_readiness(report: dict[str, object]) -> str:
    """Authenticate the report and reproduce the fixed scientific decision."""

    result_sha256 = report.get("result_sha256")
    payload = {key: value for key, value in report.items() if key != "result_sha256"}
    if report.get("schema_version") != _SCHEMA:
        raise ValueError("MagLOV2 candidate readiness schema is unsupported")
    if not isinstance(result_sha256, str) or result_sha256 != canonical_sha256(payload):
        raise ValueError("MagLOV2 candidate readiness content identity is invalid")
    if report != build_maglov2_candidate_readiness():
        raise ValueError("MagLOV2 candidate readiness contradicts the canonical evidence audit")
    return result_sha256


def _candidate_inputs() -> list[dict[str, object]]:
    records: tuple[dict[str, object], ...] = (
        _record(
            "radical_pair_identity",
            "proposed FMN radical anion / W89H radical cation",
            "calculated_and_inferred",
            "available_with_limitation",
            _PARAMETER_PREPRINT,
            "Results and Supplementary Information: proposed FMN/W89 radical pair",
            None,
        ),
        _record(
            "construct_identity",
            f"MagLOV2 R10 domain AA sha256:{_CONSTRUCT_AA_SHA256}",
            "measured_sequence_record",
            "blocking",
            "data/public-inputs/constructs/constructs.jsonl",
            "record construct-maglov2-domain-aa and its normalized FASTA member",
            "M2-CONSTRUCT-BINDING",
        ),
        _record(
            "hyperfine_tensors",
            "plots and scalar summaries are reported, but signed tensor arrays are not deposited",
            "calculated",
            "blocking",
            _PARAMETER_PREPRINT,
            "Main Methods section 4.4 pp.15-17; SI section S8.2 pp.S30-S83",
            "M2-HFC-NUMERICS",
        ),
        _record(
            "electron_g_tensors",
            "no construct-specific MagLOV2 electron g tensors found",
            "not_reported",
            "blocking",
            _PARAMETER_PREPRINT,
            "Methods, Supplementary Methods, and supplied parameter descriptions checked",
            "M2-G-TENSOR",
        ),
        _record(
            "exchange_interaction",
            "distance-dependent exchange treatment is inherited/model-dependent",
            "inherited",
            "blocking",
            _PARAMETER_PREPRINT,
            "Supplementary model description",
            "M2-EXCHANGE-TRANSFER",
        ),
        _record(
            "dipolar_interaction",
            "variant-specific dipolar modulation is calculated from MD structures",
            "calculated",
            "blocking",
            _PARAMETER_PREPRINT,
            "Main equation 1 pp.15-16; SI section S8.1 pp.S29-S30",
            "M2-DIPOLAR-FRAME",
        ),
        _record(
            "spin_relaxation",
            "zero-frequency modulation summaries do not uniquely define field-dependent T1/T2",
            "calculated_summary",
            "blocking",
            _PARAMETER_PREPRINT,
            "Supplementary correlation-time and relaxation analysis",
            "M2-RELAXATION-OPERATOR",
        ),
        _record(
            "spin_selective_kinetics",
            "BET estimates are model-derived; complete formation/recombination rates are absent",
            "calculated_and_incomplete",
            "blocking",
            _PARAMETER_PREPRINT,
            "Marcus-type BET analysis and Discussion",
            "M2-SPIN-KINETICS",
        ),
        _record(
            "initial_spin_state",
            "triplet-born assignment is mechanistically inferred rather than directly measured",
            "inferred",
            "blocking",
            _FIELD_PREPRINT,
            "RPM interpretation of field-response sign structure",
            "M2-BIRTH-STATE",
        ),
        _record(
            "magnetic_field_vectors",
            "ON magnitudes are reported; OFF and ON vectors, residuals, maps, and covariance "
            "are absent",
            "partially_measured",
            "blocking",
            _FIELD_PREPRINT,
            "Methods: electromagnet calibration and geomagnetic OFF condition",
            "M2-SUBMT-EVIDENCE",
        ),
        _record(
            "observation_operator",
            "no calibrated spin-yield to transient fluorescence map is reported",
            "not_reported",
            "blocking",
            _FIELD_PREPRINT,
            "Fluorescence field-response measurements and Discussion",
            "M2-READOUT-OPERATOR",
        ),
        _record(
            "numerical_conformance_target",
            "no author-supplied MagLOV2 Hamiltonian forward surface is reported",
            "not_reported",
            "blocking",
            _PARAMETER_PREPRINT,
            "Discussion: full spin-kinetic simulation remains future work",
            "M2-NUMERICAL-CONFORMANCE",
        ),
        _record(
            "processed_odmr_spectra",
            "Oxford v3 contains processed frequency sweeps, but the deposited Figure 1e axis "
            "transformation requires conformance audit",
            "processed_measurement",
            "available_with_limitation",
            _ODMR_ARTICLE,
            "Oxford v3 Figure 1d/1e NPZ payloads, metadata, and analysis notebooks",
            None,
        ),
    )
    return list(records)


def _record(
    input_id: str,
    finding: str,
    evidence_status: str,
    simulator_readiness: str,
    source: str,
    source_location: str,
    blocker_code: str | None,
) -> dict[str, object]:
    return {
        "input_id": input_id,
        "finding": finding,
        "evidence_status": evidence_status,
        "simulator_readiness": simulator_readiness,
        "source": source,
        "source_location": source_location,
        "uncertainty_status": "not_reported_or_not_jointly_propagated",
        "blocker_code": blocker_code,
    }


def _retrospective_contract() -> dict[str, object]:
    return {
        "status": "refused_before_numerical_execution",
        "outcome_access": "retrospective_outcome_exposed_reference_only",
        "candidate_model_family": "maglov2-fmn-w89-candidate-v1",
        "required_comparators": ["triplet_born", "singlet_born", "exact_null_field_response"],
        "public_curve_semantics": {
            "observable": "processed relative fluorescence response",
            "on_control": "reported applied upward vertical magnetic-flux-density magnitude",
            "off_reference": (
                "approximately geomagnetic ambient field plus unquantified apparatus contribution; "
                "not B=0"
            ),
            "lowest_reported_on_field_tesla": 0.0005,
            "highest_reported_on_field_tesla": 0.1,
            "sub_earth_field_observations": False,
        },
        "frozen_retrospective_features": [
            "positive response at 0.5-1 mT",
            "zero crossing bracketed near 1.5-2 mT",
            "negative response above the crossing",
            "high-field plateau reported near 70 mT",
            "ramp-order comparison retained",
        ],
        "forbidden_interpretations": [
            "no experimental OFF reference replaced by B=0",
            "no outcome-exposed cell called prospective evaluation",
            "no spin yield compared directly with fluorescence",
            "no scenario spread called uncertainty or posterior",
        ],
        "spin_to_readout_adapter_status": "refused_missing_calibrated_observation_operator",
    }


def _observable_ranking() -> list[dict[str, object]]:
    rows = (
        (
            1,
            "Source-exact tested construct and acquisition hierarchy",
            "sequence/measurement provenance",
            "M2-CONSTRUCT-BINDING",
            "all fields",
            "prerequisite",
            "Exact sequence or plasmid member, computational input FASTA/model, batch, "
            "preparation, plate, acquisition, colony/cell, and cycle IDs.",
            (
                "data/public-inputs/constructs/constructs.jsonl",
                _PARAMETER_PREPRINT,
                _FIELD_PREPRINT,
            ),
        ),
        (
            2,
            "Vector-calibrated sub-mT fluorescence field series",
            "field control and fluorescence readout",
            "M2-SUBMT-EVIDENCE;M2-READOUT-OPERATOR",
            "controlled OFF through 0.5 mT, with dense coverage below 200 uT",
            "prerequisite_and_model_logic",
            "Full B(t) vector/readback, OFF residual and spatial map, raw frames, "
            "switch/exposure timestamps, both ramp orders, and independent preparations.",
            (_FIELD_PREPRINT,),
        ),
        (
            3,
            "Matched-condition ODMR frequency spectra and linewidths",
            "spin-sensitive spectroscopy",
            "M2-G-TENSOR;M2-EXCHANGE-TRANSFER",
            "multiple calibrated static fields spanning the observed resonance regime",
            "model_logic",
            "Frequency-axis spectra, B0 vector, RF B1 or power at sample, power sweep, fit "
            "convention/covariance, illumination, temperature, and preparation IDs.",
            (_ODMR_ARTICLE, _PARAMETER_PREPRINT),
        ),
        (
            4,
            "Matched radical-pair and recovery kinetics",
            "spin-selective kinetics and photocycle",
            "M2-SPIN-KINETICS;M2-RELAXATION-OPERATOR;M2-BIRTH-STATE",
            "same fields and illumination as the fluorescence series",
            "model_logic",
            "Time-resolved spin-state or radical-pair population observable plus formation/decay, "
            "BET proxy, dark recovery, oxygen, temperature, medium, and independent preparations. "
            "If spin populations are not resolved, M2-BIRTH-STATE remains blocked.",
            (_FIELD_PREPRINT, _PARAMETER_PREPRINT),
        ),
        (
            5,
            "Construct-resolved tensor package or calculation protocol",
            "spin Hamiltonian inputs",
            "M2-HFC-NUMERICS;M2-DIPOLAR-FRAME;M2-NUMERICAL-CONFORMANCE",
            "not a field sweep",
            "prerequisite",
            "Complete HFC and g tensors in one defined molecular frame, atom assignments, "
            "units, chemical states, snapshots/weights, and a reference numerical surface.",
            (_PARAMETER_PREPRINT,),
        ),
    )
    return [
        {
            "rank": rank,
            "observable": observable,
            "physical_layer": layer,
            "blocker_codes_addressed": blocker_codes.split(";"),
            "relevant_field_region": field_region,
            "ranking_basis": basis,
            "required_matched_conditions_and_independence": requirements,
            "sample_size_status": "not_recommended_without_real_noise_and_model_discrepancy",
            "evidence_sources": list(evidence_sources),
        }
        for (
            rank,
            observable,
            layer,
            blocker_codes,
            field_region,
            basis,
            requirements,
            evidence_sources,
        ) in rows
    ]
