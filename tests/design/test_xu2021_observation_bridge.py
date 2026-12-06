"""Tests for the hypothesis-only Xu optical observation bridge."""

from __future__ import annotations

import pytest

from paircraft.design.xu2021_observation_bridge import (
    compare_xu2021_ercry4_wt_ph8_yield_hypothesis,
)
from paircraft.experiments.published import (
    PublishedArtifact,
    PublishedObservable,
    PublishedSeries,
    ReuseRightsStatus,
)
from paircraft.spin.xu2021 import Xu2021Figure4Specification, Xu2021ReactionYield


def _series() -> PublishedSeries:
    artifact = PublishedArtifact(
        source_id="test",
        source_url="https://example.test",
        exact_location="test.xlsx",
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
        x_values_si=(0.0, 0.03),
        signal_name="fractional_magnetic_field_effect_on_530_nm_radical_absorbance",
        signal_unit="1",
        signal_values=(0.0, -0.08),
        source_sheet="Fig2ab",
        source_columns="D:E",
        artifact=artifact,
        supporting_artifacts=(),
        conditions=(("pH", "8"),),
        limitations=("Processed test fixture.",),
    )


def _yield(field_tesla: float, forward_yield: float) -> Xu2021ReactionYield:
    return Xu2021ReactionYield(
        field_tesla=field_tesla,
        back_recombination_rate_per_second=1e7,
        forward_rate_per_second=1e7,
        forward_yield=forward_yield,
        singlet_recombination_yield=1.0 - forward_yield,
        relative_residual=1e-10,
        iterations=2,
        requested_relative_tolerance=1e-8,
        restart=100,
        maximum_restart_cycles=50,
        specification=Xu2021Figure4Specification(),
    )


def test_bridge_exposes_assumption_without_fitting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "paircraft.design.xu2021_observation_bridge.solve_xu2021_reaction_yield",
        lambda field, _back, _forward: _yield(field, 0.5 if field == 0.0 else 0.46),
    )
    result = compare_xu2021_ercry4_wt_ph8_yield_hypothesis(
        _series(),
        back_recombination_rate_per_second=1e7,
        forward_rate_per_second=1e7,
    )
    assert result.mapping_status == "hypothesis_only_not_calibrated"
    assert result.points[1].hypothesized_fractional_forward_yield_effect == pytest.approx(-0.08)
    assert result.points[1].residual == pytest.approx(0.0, abs=1e-15)
    assert result.root_mean_squared_residual == pytest.approx(0.0, abs=1e-15)
