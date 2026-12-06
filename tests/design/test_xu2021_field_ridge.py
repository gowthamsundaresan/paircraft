"""Tests for the Xu field-only rate/scale ridge audit."""

from __future__ import annotations

from math import log10
from pathlib import Path

import pytest

from paircraft.design.xu2021_field_ridge import (
    publish_xu2021_field_ridge_audit,
    run_xu2021_field_ridge_audit,
)
from paircraft.experiments.published import (
    PublishedArtifact,
    PublishedObservable,
    PublishedSeries,
    ReuseRightsStatus,
)
from paircraft.spin.xu2021 import Xu2021Figure4Specification
from paircraft.sweeps.storage import canonical_json_bytes, canonical_sha256


def _series() -> PublishedSeries:
    artifact = PublishedArtifact(
        source_id="test",
        source_url="https://example.test",
        exact_location="source.xlsx",
        sha256="a" * 64,
        citation="Test",
        rights_status=ReuseRightsStatus.UNRESOLVED,
    )
    return PublishedSeries(
        series_id="xu2021-fig2ab-de",
        system="ErCry4",
        construct="WT",
        observable=PublishedObservable.FIELD_RESPONSE,
        x_name="magnetic_flux_density",
        x_unit="tesla",
        x_values_si=(0.0, 0.00375, 0.03),
        signal_name="fractional_magnetic_field_effect_on_530_nm_radical_absorbance",
        signal_unit="1",
        signal_values=(0.0, -0.02, -0.08),
        source_sheet="Fig2ab",
        source_columns="D:E",
        artifact=artifact,
        supporting_artifacts=(),
        conditions=(("pH", "8"),),
        limitations=("Processed means.",),
    )


def _conformance(tmp_path: Path, *, passing: bool = True) -> Path:
    payload: dict[str, object] = {
        "overall_conformance": passing,
        "specification_sha256": Xu2021Figure4Specification().specification_sha256,
    }
    digest = canonical_sha256(payload)
    report = {**payload, "result_sha256": digest}
    path = tmp_path / f"xu2021-figure4-conformance-{digest}.json"
    path.write_bytes(canonical_json_bytes(report))
    return path


def _fake_yield(field: float, back: float, forward: float) -> float:
    if field == 0.0:
        return 0.5
    position = field / 0.03
    effect = -0.004 * log10(forward) * position - 0.002 * log10(back) * position**2
    return 0.5 * (1.0 + effect)


def test_field_ridge_audit_is_deterministic_and_keeps_low_field_as_extrapolation(
    tmp_path: Path,
) -> None:
    report = run_xu2021_field_ridge_audit(
        _series(),
        _conformance(tmp_path),
        evaluator=_fake_yield,
    )
    assert report["zero_field_likelihood_status"] == "excluded; contrast is zero by construction"
    low_field = report["fifty_microtesla_diagnostic"]
    assert isinstance(low_field, dict)
    assert low_field["extrapolation_only"] is True
    assert low_field["field_gap_ratio"] == 75.0
    assert report["verdict"] == "local_rank_deficient_under_declared_geometry"
    destination = publish_xu2021_field_ridge_audit(report, tmp_path / "out")
    assert destination.name == f"xu2021-field-ridge-{report['result_sha256']}.json"


def test_field_ridge_audit_requires_passing_authenticated_conformance(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="passing"):
        run_xu2021_field_ridge_audit(
            _series(),
            _conformance(tmp_path, passing=False),
            evaluator=_fake_yield,
        )
