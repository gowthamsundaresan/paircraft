from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest

from paircraft.design.maglov2_candidate import (
    build_maglov2_candidate_readiness,
    load_maglov2_candidate_readiness,
    publish_maglov2_candidate_readiness,
    validate_maglov2_candidate_readiness,
)


def test_public_evidence_refuses_numerical_maglov2_execution() -> None:
    report = build_maglov2_candidate_readiness()
    readiness = cast(dict[str, object], report["readiness"])

    assert readiness["execution_status"] == "refused"
    assert readiness["solver_invoked"] is False
    assert readiness["numerical_curve_emitted"] is False
    assert readiness["feature_metrics_emitted"] is False
    assert {
        "M2-G-TENSOR",
        "M2-SUBMT-EVIDENCE",
        "M2-READOUT-OPERATOR",
    }.issubset(cast(list[str], readiness["blocker_codes"]))


def test_evidence_status_rights_and_readiness_remain_separate() -> None:
    report = build_maglov2_candidate_readiness()
    records = cast(list[dict[str, object]], report["candidate_input_records"])
    pair = next(item for item in records if item["input_id"] == "radical_pair_identity")
    exchange = next(item for item in records if item["input_id"] == "exchange_interaction")
    rights = cast(dict[str, object], report["rights"])

    assert pair["evidence_status"] == "calculated_and_inferred"
    assert pair["simulator_readiness"] == "available_with_limitation"
    assert exchange["evidence_status"] == "inherited"
    assert exchange["simulator_readiness"] == "blocking"
    assert rights["scientific_reference_use"] == "eligible_with_stated_limitations"
    assert rights["commercial_computational_use"] == "not_established"


def test_retrospective_contract_never_turns_off_reference_into_zero_field() -> None:
    report = build_maglov2_candidate_readiness()
    contract = cast(dict[str, object], report["retrospective_contract"])
    semantics = cast(dict[str, object], contract["public_curve_semantics"])

    assert semantics["sub_earth_field_observations"] is False
    assert semantics["lowest_reported_on_field_tesla"] == 0.0005
    assert "not B=0" in cast(str, semantics["off_reference"])
    assert cast(str, contract["spin_to_readout_adapter_status"]).startswith("refused_")


def test_qbi_ranking_is_blocker_based_and_emits_no_sample_size() -> None:
    report = build_maglov2_candidate_readiness()
    rows = cast(list[dict[str, object]], report["qbi_observable_ranking"])

    assert [row["rank"] for row in rows] == [1, 2, 3, 4, 5]
    assert rows[1]["ranking_basis"] == "prerequisite_and_model_logic"
    assert all(
        row["sample_size_status"] == "not_recommended_without_real_noise_and_model_discrepancy"
        for row in rows
    )


def test_readiness_report_round_trips_and_tampering_fails(tmp_path: Path) -> None:
    report = build_maglov2_candidate_readiness()
    path = publish_maglov2_candidate_readiness(report, tmp_path)

    assert path.name == f"maglov2-candidate-readiness-{report['result_sha256']}.json"
    assert load_maglov2_candidate_readiness(path) == report

    changed = deepcopy(report)
    cast(dict[str, object], changed["readiness"])["execution_status"] = "passed"
    with pytest.raises(ValueError, match="content identity"):
        validate_maglov2_candidate_readiness(changed)


def test_readiness_loader_fails_closed_on_malformed_content_and_name(tmp_path: Path) -> None:
    malformed = tmp_path / "maglov2-candidate-readiness-bad.json"
    malformed.write_text("not-json")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_maglov2_candidate_readiness(malformed)

    wrong_shape = tmp_path / "maglov2-candidate-readiness-list.json"
    wrong_shape.write_text("[]")
    with pytest.raises(ValueError, match="must contain one object"):
        load_maglov2_candidate_readiness(wrong_shape)

    report = build_maglov2_candidate_readiness()
    published = publish_maglov2_candidate_readiness(report, tmp_path / "published")
    wrong_name = tmp_path / "wrong-name.json"
    wrong_name.write_bytes(published.read_bytes())
    with pytest.raises(ValueError, match="filename contradicts"):
        load_maglov2_candidate_readiness(wrong_name)
