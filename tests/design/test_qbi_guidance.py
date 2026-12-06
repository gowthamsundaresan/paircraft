import json
from copy import deepcopy
from pathlib import Path
from typing import cast

import pytest

from paircraft.design.maglov_readout import (
    load_maglov2_readout_design_contract,
    maglov2_readout_design_contract,
    publish_maglov2_readout_design_contract,
)
from paircraft.design.qbi_guidance import (
    build_qbi_measurement_guidance,
    build_qbi_measurement_guidance_from_paths,
    load_qbi_measurement_guidance,
    publish_qbi_measurement_guidance,
)
from paircraft.design.xu2021_local_recovery import (
    load_xu_local_recovery_contract,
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
        "model_hypotheses": {
            "scaled": "xu2021-integrated-forward-yield-scaled-v1",
        },
        "coarse_candidates": candidates,
    }
    return {**payload, "result_sha256": canonical_sha256(payload)}


def test_guidance_federates_models_without_pooled_count_or_noise() -> None:
    guidance = build_qbi_measurement_guidance(
        xu_local_recovery_contract(_ridge_report()),
        maglov2_readout_design_contract(),
    )

    tables = cast(list[dict[str, object]], guidance["model_observable_tables"])
    assert isinstance(tables, list)
    assert {table["system_id"] for table in tables} == {"ErCry4-WT-pH8", "MagLOV2"}
    serialized = str(guidance)
    assert "no universal noise threshold" in serialized
    assert "no pooled absorbance and fluorescence measurement count" in serialized
    assert "minimum_measurement_count" not in serialized
    assert "contract_supplied_hypotheses" in str(
        xu_local_recovery_contract(_ridge_report())["baseline_provenance_status"]
    )


def test_maglov2_addon_requests_fields_but_does_not_optimize_them() -> None:
    maglov = maglov2_readout_design_contract()
    guidance = build_qbi_measurement_guidance(xu_local_recovery_contract(_ridge_report()), maglov)

    assert str(maglov["tesla_optimization_status"]).startswith("refused_")
    maglov_table = next(
        table
        for table in cast(list[dict[str, object]], guidance["model_observable_tables"])
        if table["system_id"] == "MagLOV2"
    )
    assert maglov_table["design_control_unit"] == "state label and seconds"


def test_all_three_contracts_publish_and_reload_content_addressed(tmp_path: Path) -> None:
    cry4_path = publish_xu_local_recovery_contract(
        xu_local_recovery_contract(_ridge_report()), tmp_path
    )
    maglov_path = publish_maglov2_readout_design_contract(
        maglov2_readout_design_contract(), tmp_path
    )
    guidance = build_qbi_measurement_guidance_from_paths(cry4_path, maglov_path)
    guidance_path = publish_qbi_measurement_guidance(guidance, tmp_path)

    assert load_xu_local_recovery_contract(cry4_path)["result_sha256"]
    assert load_maglov2_readout_design_contract(maglov_path)["result_sha256"]
    assert load_qbi_measurement_guidance(guidance_path) == guidance


def test_mutated_input_contract_is_refused() -> None:
    cry4 = xu_local_recovery_contract(_ridge_report())
    mutated = deepcopy(maglov2_readout_design_contract())
    mutated["primary_system"] = "MagLOV"

    with pytest.raises(ValueError, match="content identity"):
        build_qbi_measurement_guidance(cry4, mutated)


def test_self_consistent_scientific_rewrites_are_refused() -> None:
    cry4 = xu_local_recovery_contract(_ridge_report())
    maglov = maglov2_readout_design_contract()
    rewritten_maglov = deepcopy(maglov)
    rewritten_maglov["tesla_optimization_status"] = "allowed"
    rewritten_maglov["result_sha256"] = canonical_sha256(
        {key: value for key, value in rewritten_maglov.items() if key != "result_sha256"}
    )
    with pytest.raises(ValueError, match="canonical scientific contract"):
        build_qbi_measurement_guidance(cry4, rewritten_maglov)

    rewritten_cry4 = deepcopy(cry4)
    rewritten_cry4["claim_boundary"] = "weaker"
    rewritten_cry4["result_sha256"] = canonical_sha256(
        {key: value for key, value in rewritten_cry4.items() if key != "result_sha256"}
    )
    with pytest.raises(ValueError, match="fixed scientific specification"):
        build_qbi_measurement_guidance(rewritten_cry4, maglov)

    rewritten_baseline = deepcopy(cry4)
    baselines = cast(list[dict[str, object]], rewritten_baseline["baseline_centers"])
    baselines[0]["optical_scale"] = 999.0
    rewritten_baseline["result_sha256"] = canonical_sha256(
        {key: value for key, value in rewritten_baseline.items() if key != "result_sha256"}
    )
    with pytest.raises(ValueError, match="not reproducible"):
        build_qbi_measurement_guidance(rewritten_baseline, maglov)


def test_self_consistent_guidance_status_rewrite_is_refused(tmp_path: Path) -> None:
    guidance = build_qbi_measurement_guidance(
        xu_local_recovery_contract(_ridge_report()), maglov2_readout_design_contract()
    )
    rewritten = deepcopy(guidance)
    results = cast(list[dict[str, object]], rewritten["input_results"])
    results[1]["eligibility_status"] = "calibrated"
    rewritten["result_sha256"] = canonical_sha256(
        {key: value for key, value in rewritten.items() if key != "result_sha256"}
    )
    path = tmp_path / f"qbi-measurement-guidance-{rewritten['result_sha256']}.json"
    path.write_text(json.dumps(rewritten))

    with pytest.raises(ValueError, match="not reproducible"):
        load_qbi_measurement_guidance(path)
