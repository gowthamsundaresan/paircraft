"""Tests for crash-resumable Xu surrogate construction and certification."""

from __future__ import annotations

from math import log10
from pathlib import Path
from typing import cast

from paircraft.design.xu2021_surrogate import (
    Xu2021AdaptiveSurrogateSpecification,
    Xu2021SurrogateSpecification,
    build_xu2021_adaptive_surrogate,
    build_xu2021_field_surrogate,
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
        x_values_si=(0.0, 0.01, 0.03),
        signal_name="fractional_magnetic_field_effect_on_530_nm_radical_absorbance",
        signal_unit="1",
        signal_values=(0.0, -0.01, -0.02),
        source_sheet="Fig2ab",
        source_columns="D:E",
        artifact=artifact,
        supporting_artifacts=(),
        conditions=(("pH", "8"),),
        limitations=("Processed means.",),
    )


def _conformance(tmp_path: Path) -> Path:
    payload: dict[str, object] = {
        "overall_conformance": True,
        "specification_sha256": Xu2021Figure4Specification().specification_sha256,
    }
    digest = canonical_sha256(payload)
    report = {**payload, "result_sha256": digest}
    path = tmp_path / f"xu2021-figure4-conformance-{digest}.json"
    path.write_bytes(canonical_json_bytes(report))
    return path


def test_surrogate_resumes_exact_grid_and_certifies_bilinear_fixture(tmp_path: Path) -> None:
    calls = 0

    def evaluator(field: float, back: float, forward: float) -> float:
        nonlocal calls
        calls += 1
        log_forward, log_back = log10(forward), log10(back)
        reference = 0.4 + 0.01 * log_forward + 0.02 * log_back
        effect = field * (0.001 * log_forward + 0.002 * log_back + 0.0001 * log_forward * log_back)
        return reference + effect

    specification = Xu2021SurrogateSpecification(
        log10_rate_grid=(4.0, 5.0, 6.0),
        validation_log10_rate_pairs=((4.5, 4.5),),
        maximum_absolute_fractional_response_error=1e-12,
    )
    report = build_xu2021_field_surrogate(
        _series(),
        _conformance(tmp_path),
        tmp_path / "out",
        specification=specification,
        evaluator=evaluator,
    )
    first_calls = calls
    assert report["grid_point_count"] == 9
    assert report["certified_for_recovery"] is True
    assert cast(float, report["maximum_validation_error"]) < 1e-12
    repeated = build_xu2021_field_surrogate(
        _series(),
        _conformance(tmp_path),
        tmp_path / "out",
        specification=specification,
        evaluator=evaluator,
    )
    assert repeated["result_sha256"] == report["result_sha256"]
    assert calls - first_calls == 4


def test_surrogate_refuses_interpolation_above_threshold(tmp_path: Path) -> None:
    def nonlinear(field: float, back: float, forward: float) -> float:
        log_forward, log_back = log10(forward), log10(back)
        return 0.5 + field * (log_forward**2 + log_back**2)

    report = build_xu2021_field_surrogate(
        _series(),
        _conformance(tmp_path),
        tmp_path / "refused",
        specification=Xu2021SurrogateSpecification(
            log10_rate_grid=(4.0, 5.0, 6.0),
            validation_log10_rate_pairs=((4.5, 4.5),),
            maximum_absolute_fractional_response_error=1e-12,
        ),
        evaluator=nonlinear,
    )
    assert report["certified_for_recovery"] is False
    assert report["verdict"] == "refused_interpolation_error_exceeds_threshold"


def test_adaptive_surrogate_keeps_selection_and_certification_disjoint(tmp_path: Path) -> None:
    def evaluator(field: float, back: float, forward: float) -> float:
        log_forward, log_back = log10(forward), log10(back)
        reference = 0.4 + 0.01 * log_forward + 0.02 * log_back
        return reference + field * (0.001 * log_forward + 0.002 * log_back)

    base = build_xu2021_field_surrogate(
        _series(),
        _conformance(tmp_path),
        tmp_path / "base",
        specification=Xu2021SurrogateSpecification(
            log10_rate_grid=(4.0, 5.0, 6.0),
            validation_log10_rate_pairs=((4.5, 4.5),),
            maximum_absolute_fractional_response_error=1e-10,
        ),
        evaluator=evaluator,
    )
    base_path = tmp_path / "base" / f"xu2021-surrogate-{base['result_sha256']}.json"
    adaptive = build_xu2021_adaptive_surrogate(
        base_path,
        tmp_path / "adaptive",
        specification=Xu2021AdaptiveSurrogateSpecification(
            refinement_log10_rate_pairs=((4.25, 4.25),),
            selection_log10_rate_pairs=((4.75, 4.25),),
            certification_log10_rate_pairs=((4.25, 4.75),),
        ),
        evaluator=evaluator,
    )
    assert adaptive["certified_for_recovery"] is True
    assert cast(float, adaptive["maximum_certification_error"]) < 1e-10
