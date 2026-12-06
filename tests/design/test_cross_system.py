"""Cross-system evidence audit tests."""

from pathlib import Path
from typing import cast

import pytest

from paircraft.design.cross_system import (
    build_cross_system_evidence_audit,
    publish_cross_system_evidence_audit,
)
from paircraft.experiments.published import (
    PublishedArtifact,
    PublishedObservable,
    PublishedSeries,
    ReuseRightsStatus,
)


def test_cross_system_audit_separates_observations_from_model_readiness(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact = PublishedArtifact(
        source_id="test",
        source_url="https://example.test",
        exact_location="figure.xlsx",
        sha256="a" * 64,
        citation="Test source",
        rights_status=ReuseRightsStatus.UNRESOLVED,
    )
    series = PublishedSeries(
        series_id="ercry4-field",
        system="ErCry4",
        construct="WT",
        observable=PublishedObservable.FIELD_RESPONSE,
        x_name="magnetic_flux_density",
        x_unit="tesla",
        x_values_si=(0.0, 0.001),
        signal_name="source_figure_ordinate",
        signal_unit=None,
        signal_values=(0.0, -0.1),
        source_sheet="Fig2ab",
        source_columns="A:B",
        artifact=artifact,
        supporting_artifacts=(),
        conditions=(("source_header", "ErCry4 WT"),),
        limitations=("Processed figure input.",),
    )
    monkeypatch.setattr(
        "paircraft.design.cross_system.load_xu2021_figure_2",
        lambda workbook: (series,),
    )
    audit = build_cross_system_evidence_audit(tmp_path / "source.xlsx")
    current_answer = cast(dict[str, object], audit["current_answer"])
    observations = cast(list[dict[str, object]], audit["authenticated_local_observations"])
    candidates = cast(list[dict[str, object]], audit["candidate_systems"])
    assert current_answer["can_repeat_maeda_recovery_across_these_systems_now"] is False
    assert len(observations) == 1
    assert {item["system"] for item in candidates} >= {
        "ErCry4/GgCry4/ClCry4",
        "DmCRY",
        "GgCry4a variants",
    }
    destination = publish_cross_system_evidence_audit(audit, tmp_path / "out")
    assert destination.name == f"cross-system-evidence-{audit['result_sha256']}.json"


def test_cross_system_audit_rejects_mutated_result(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="hash"):
        publish_cross_system_evidence_audit({"result_sha256": "0" * 64}, tmp_path)
