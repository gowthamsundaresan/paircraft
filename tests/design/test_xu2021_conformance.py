"""Tests for Xu 2021 source-surface conformance reporting."""

from pathlib import Path

import pytest

from paircraft.design.xu2021_conformance import (
    publish_xu2021_figure4_conformance,
    run_xu2021_figure4_conformance,
)
from paircraft.experiments.published import (
    PublishedArtifact,
    ReuseRightsStatus,
)
from paircraft.experiments.xu2021 import Xu2021Figure4Point, Xu2021Figure4Surface
from paircraft.spin.xu2021 import Xu2021Figure4Specification, Xu2021ReactionYield


def _surface(surface_id: str, field: float) -> Xu2021Figure4Surface:
    artifact = PublishedArtifact(
        source_id="test",
        source_url="https://example.test",
        exact_location="figure4.xlsx",
        sha256="a" * 64,
        citation="Test source",
        rights_status=ReuseRightsStatus.UNRESOLVED,
    )
    points = tuple(
        Xu2021Figure4Point(
            log10_forward_rate_per_second=round(4.0 + 0.1 * forward, 10),
            log10_back_recombination_rate_per_second=round(4.0 + 0.1 * back, 10),
            absolute_forward_yield_effect=0.0,
        )
        for back in range(51)
        for forward in range(51)
    )
    return Xu2021Figure4Surface(surface_id, field, "sheet", points, artifact)


def test_conformance_report_preserves_failed_source_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    surfaces = (
        _surface("xu2021-figure4b-30mT", 0.03),
        _surface("xu2021-figure4c-50uT", 50e-6),
    )
    monkeypatch.setattr(
        "paircraft.design.xu2021_conformance.load_xu2021_figure_4", lambda _: surfaces
    )

    def fake_effect(
        field: float, back: float, forward: float
    ) -> tuple[float, Xu2021ReactionYield, Xu2021ReactionYield]:
        specification = Xu2021Figure4Specification()
        target = Xu2021ReactionYield(
            field, back, forward, 0.5, 0.5, 0.0, 1, 1e-8, 100, 50, specification
        )
        reference = Xu2021ReactionYield(
            0.0, back, forward, 0.5, 0.5, 0.0, 1, 1e-8, 100, 50, specification
        )
        return 0.01, target, reference

    monkeypatch.setattr(
        "paircraft.design.xu2021_conformance.xu2021_absolute_magnetic_field_effect",
        fake_effect,
    )
    report = run_xu2021_figure4_conformance(tmp_path / "source.xlsx")
    assert report["overall_conformance"] is False
    destination = publish_xu2021_figure4_conformance(report, tmp_path / "out")
    assert destination.name == f"xu2021-figure4-conformance-{report['result_sha256']}.json"


def test_conformance_publication_rejects_mutated_report(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="hash"):
        publish_xu2021_figure4_conformance({"result_sha256": "0" * 64}, tmp_path)
