from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import paircraft.design.maeda_recovery as recovery_module
from paircraft.design.maeda_recovery import (
    LocalResponseProfile,
    MaedaRecoverySpecification,
    load_authenticated_recovery_profiles,
    load_recovery_study,
    publish_maeda_recovery_study,
    recovery_study_json,
    run_maeda_recovery_study,
)
from paircraft.spin.maeda_sensitivity import SensitivityDimension
from paircraft.sweeps.storage import canonical_json_bytes


def profile(parent: str = "synthetic-parent") -> LocalResponseProfile:
    fields = (0.0, 10e-6, 20e-6, 50e-6, 100e-6, 200e-6)
    baseline = np.asarray((0.0, 0.0005, 0.0015, 0.004, 0.006, 0.007), dtype=np.float64)
    family_ids = ["baseline"]
    dimensions = [SensitivityDimension.FORWARD_RATE.value]
    directions = ["baseline-exp-0"]
    curves = [tuple(float(value) for value in baseline)]
    shapes = (
        (0.0, 0.1, 0.3, 0.7, 1.0, 0.8),
        (0.0, 0.2, 0.5, 0.9, 0.7, 0.3),
        (0.0, 0.4, 0.8, 0.6, 0.2, -0.2),
        (0.0, 0.7, 0.5, 0.1, -0.3, -0.5),
        (0.0, 0.9, 0.2, -0.4, -0.6, 0.1),
        (0.0, 0.5, -0.3, -0.7, 0.2, 0.6),
        (0.0, -0.2, -0.6, 0.3, 0.8, -0.4),
        (0.0, -0.5, 0.4, 0.8, -0.1, -0.7),
    )
    scales = (0.008, 0.007, 0.006, 0.005, 0.004, 0.003, 0.002, 0.001)
    for dimension, shape, scale in zip(SensitivityDimension, shapes, scales, strict=True):
        derivative = np.asarray(shape, dtype=np.float64) * scale
        for direction, sign in (
            ("lower-exp-minus-0.05", -1.0),
            ("higher-exp-plus-0.05", 1.0),
        ):
            family_ids.append(f"{dimension.value}:{direction}")
            dimensions.append(dimension.value)
            directions.append(direction)
            curves.append(tuple(float(value) for value in baseline + sign * 0.05 * derivative))
    return LocalResponseProfile(
        parent_system=parent,
        fields_tesla=fields,
        baseline_response=tuple(float(value) for value in baseline),
        family_ids=tuple(family_ids),
        family_dimensions=tuple(dimensions),
        family_directions=tuple(directions),
        family_responses=tuple(curves),
    )


def fast_specification() -> MaedaRecoverySpecification:
    return MaedaRecoverySpecification(monte_carlo_trials=100)


def test_specification_and_profile_reject_invalid_contracts() -> None:
    specification = fast_specification()
    assert len(specification.specification_sha256) == 64
    with pytest.raises(ValueError, match="coverage bounds"):
        replace(specification, minimum_coverage=0.99, maximum_coverage=0.90)
    with pytest.raises(ValueError, match="noise fractions"):
        replace(specification, noise_fractions=(0.001, 0.0001))
    with pytest.raises(ValueError, match="3/6/10"):
        replace(specification, field_counts=(3, 6))
    with pytest.raises(ValueError, match="replicate grid"):
        replace(specification, replicates_per_field=(1,))
    with pytest.raises(ValueError, match="variant grid"):
        replace(specification, measured_variant_counts=(1,))
    with pytest.raises(ValueError, match="at least 100"):
        replace(specification, monte_carlo_trials=99)
    with pytest.raises(ValueError, match="exact source grid"):
        replace(profile(), fields_tesla=(0.0,))


def test_pure_rank_design_and_recovery_are_deterministic() -> None:
    synthetic = profile()
    specification = fast_specification()
    ranking, selected, jacobian = recovery_module._dimension_ranking(
        synthetic, specification.sensitivity_energy_cutoff
    )
    assert ranking[0]["dimension"] == SensitivityDimension.FAD_N5_HYPERFINE.value
    assert len(selected) < len(SensitivityDimension)
    family_ranking = recovery_module._family_ranking(synthetic)
    assert len(family_ranking) == 17
    assert family_ranking[-1]["family_id"] == "baseline"
    fields = recovery_module._choose_fields(jacobian, 6, specification.prior_log_parameter_sd)
    assert fields[0] == 0.0
    assert len(fields) == 6
    assert 200e-6 not in fields
    names = tuple(cast_row["dimension"] for cast_row in ranking[: len(selected)])
    first = recovery_module._run_design(
        synthetic,
        names,  # type: ignore[arg-type]
        jacobian,
        fields,
        0.0001,
        20,
        3,
        specification,
    )
    second = recovery_module._run_design(
        synthetic,
        names,  # type: ignore[arg-type]
        jacobian,
        fields,
        0.0001,
        20,
        3,
        specification,
    )
    assert first == second
    assert first["total_measurement_count"] == 360
    assert len(first["parameters"]) == len(selected)  # type: ignore[arg-type]
    heldout = first["withheld_exchangeable_variant"]
    assert heldout["evaluation_fields_tesla"] == list(synthetic.fields_tesla[1:])  # type: ignore[index]


def test_complete_study_summary_and_content_addressed_publication(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    profiles = (profile("alpha"), profile("beta"))
    monkeypatch.setattr(
        recovery_module,
        "load_authenticated_recovery_profiles",
        lambda *_: (profiles, {"bundle_sha256": "a" * 64}),
    )
    study = run_maeda_recovery_study(Path("bundle"), Path("qa"), fast_specification())
    assert len(study["result_sha256"]) == 64  # type: ignore[arg-type]
    assert "optimistic lower bounds" in study["plain_english_summary"]  # type: ignore[operator]
    tables = study["minimum_measurement_tables"]
    assert len(tables) == 2  # type: ignore[arg-type]
    destination = publish_maeda_recovery_study(study, tmp_path)
    assert destination.name == f"maeda-recovery-{study['result_sha256']}.json"
    assert load_recovery_study(destination) == json.loads(recovery_study_json(study))
    assert recovery_study_json(study) == destination.read_bytes()
    with pytest.raises(FileExistsError):
        publish_maeda_recovery_study(study, tmp_path)
    broken = {**study, "result_sha256": "0" * 64}
    with pytest.raises(ValueError, match="result hash"):
        recovery_study_json(broken)
    renamed = tmp_path / "wrong.json"
    renamed.write_bytes(destination.read_bytes())
    with pytest.raises(ValueError, match="filename"):
        load_recovery_study(renamed)


def test_source_loader_requires_exact_regenerated_qa(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    plan = SimpleNamespace(plan_sha256="1" * 64)
    report = SimpleNamespace(bundle_sha256="2" * 64, report_sha256="3" * 64, rows=())
    expected = canonical_json_bytes({"authenticated": True})
    qa_path = tmp_path / "qa.json"
    qa_path.write_bytes(canonical_json_bytes({"authenticated": False}))
    monkeypatch.setattr(recovery_module, "default_maeda_local_sensitivity", object)
    monkeypatch.setattr(recovery_module, "materialize_maeda_local_sensitivity", lambda _: plan)
    monkeypatch.setattr(
        recovery_module, "build_maeda_sensitivity_qa_report", lambda *_args, **_kwargs: report
    )
    monkeypatch.setattr(recovery_module, "maeda_sensitivity_qa_json", lambda _: expected)
    with pytest.raises(ValueError, match="does not match"):
        load_authenticated_recovery_profiles(tmp_path / "bundle", qa_path)


def test_recovery_document_rejects_non_json(tmp_path: Path) -> None:
    path = tmp_path / "maeda-recovery-bad.json"
    path.write_text("not-json")
    with pytest.raises(ValueError, match="not valid JSON"):
        load_recovery_study(path)


def test_study_json_is_canonical(monkeypatch: pytest.MonkeyPatch) -> None:
    profiles = (profile("alpha"), profile("beta"))
    monkeypatch.setattr(
        recovery_module,
        "load_authenticated_recovery_profiles",
        lambda *_: (profiles, {"bundle_sha256": "a" * 64}),
    )
    study = run_maeda_recovery_study(Path("bundle"), Path("qa"), fast_specification())
    decoded = json.loads(recovery_study_json(study))
    assert decoded["result_sha256"] == study["result_sha256"]
