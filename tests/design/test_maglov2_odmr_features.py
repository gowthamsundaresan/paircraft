from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from paircraft.design import maglov2_odmr_features
from paircraft.design.maglov2_odmr_features import fit_odmr_line_shape
from paircraft.experiments.oxford_odmr import OxfordOdmrAcquisition, OxfordOdmrSpec
from paircraft.sweeps.storage import canonical_sha256


def test_bounded_shape_fits_recover_synthetic_resonance() -> None:
    frequency_hz = np.linspace(785.7179797979799e6, 426.1220202020202e6, 90)
    centre_hz = 600.0e6
    fwhm_hz = 80.0e6
    scaled = (frequency_hz - centre_hz) / fwhm_hz
    line_shape = 0.1 + 0.8 / (1.0 + 4.0 * np.square(scaled))

    fit = fit_odmr_line_shape("lorentzian", frequency_hz, line_shape)

    assert fit["status"] == "accepted_retrospective_feature"
    assert cast(float, fit["centre_hz"]) == pytest.approx(centre_hz, rel=1e-8)
    assert cast(float, fit["effective_fwhm_hz"]) == pytest.approx(fwhm_hz, rel=1e-8)
    covariance = cast(list[dict[str, object]], fit["fit_covariance_diagonal"])
    assert [(item["parameter"], item["squared_unit"]) for item in covariance] == [
        ("normalized_offset", "1^2"),
        ("normalized_amplitude", "1^2"),
        ("centre_hz", "Hz^2"),
        ("effective_fwhm_hz", "Hz^2"),
    ]
    assert "not_measurement_uncertainty" in cast(str, fit["covariance_status"])


def test_shape_fit_rejects_unsupported_or_malformed_inputs() -> None:
    frequency_hz = np.linspace(1.0, 4.0, 4)
    with pytest.raises(ValueError, match="unsupported"):
        fit_odmr_line_shape("voigt", frequency_hz, np.ones(4))
    with pytest.raises(ValueError, match="aligned"):
        fit_odmr_line_shape("gaussian", frequency_hz, np.ones(3))
    nonfinite = np.ones(4)
    nonfinite[1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        fit_odmr_line_shape("gaussian", frequency_hz, nonfinite)


def test_contract_does_not_promote_author_plot_band_to_uncertainty() -> None:
    contract = maglov2_odmr_features._analysis_contract()
    reference = cast(dict[str, object], contract["reference_diagnostic"])

    assert reference["author_code_b0_band_half_width_tesla"] == 0.00025
    assert reference["band_statistical_meaning"] == "not_reported"
    assert "uncertainty" not in reference
    assert reference["status"] == "author_code_reference_band_not_calibrated_uncertainty"


def test_technical_repeat_summary_keeps_biological_independence_unresolved() -> None:
    feature = {
        "status": "accepted_retrospective_feature",
        "centre_hz": 600.0e6,
        "effective_fwhm_hz": 80.0e6,
    }
    rows: list[dict[str, object]] = [{"fits": {"lorentzian": feature, "gaussian": feature}}]

    summary = maglov2_odmr_features._technical_summary(rows)

    assert summary["status"] == "technical_repeat_descriptive_only"
    assert summary["independent_biological_replicates"] == "unresolved"
    lorentzian = cast(dict[str, object], summary["lorentzian"])
    assert lorentzian["accepted_sweep_count"] == 1


def test_reference_residuals_label_author_code_band_and_refuse_missing_fit() -> None:
    fits: dict[str, object] = {
        "lorentzian": {"status": "accepted_retrospective_feature", "centre_hz": 610.0e6},
        "gaussian": {"status": "refused_fit_gate"},
    }

    residuals = maglov2_odmr_features._reference_residuals(fits, 600.0e6)

    lorentzian = cast(dict[str, object], residuals["lorentzian"])
    assert lorentzian == {
        "centre_minus_reference_hz": 10.0e6,
        "author_code_reference_band_half_width_hz": 7.0e6,
    }
    assert residuals["gaussian"] == {"status": "refused_missing_fit"}


def test_line_shape_normalization_refuses_flat_or_nonfinite_signal() -> None:
    with pytest.raises(ValueError, match="no finite line-shape range"):
        maglov2_odmr_features._normalize_line_shape(np.ones(20))
    values = np.linspace(0.0, 1.0, 20)
    values[-1] = np.inf
    with pytest.raises(ValueError, match="no finite line-shape range"):
        maglov2_odmr_features._normalize_line_shape(values)


def test_shape_fit_reports_optimizer_failure_and_boundary_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    frequency_hz = np.linspace(4.0, 1.0, 20)
    line_shape = np.linspace(0.0, 1.0, 20)

    def fail(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("synthetic optimizer failure")

    monkeypatch.setattr(maglov2_odmr_features, "curve_fit", fail)
    failed = fit_odmr_line_shape("lorentzian", frequency_hz, line_shape)
    assert failed == {"status": "refused_fit_failure", "reason": "RuntimeError"}

    def boundary(*_args: object, **_kwargs: object) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray([-1.0, 1.0, 2.0, 1.5]), np.eye(4)

    monkeypatch.setattr(maglov2_odmr_features, "curve_fit", boundary)
    assert fit_odmr_line_shape("lorentzian", frequency_hz, line_shape) == {
        "status": "refused_fit_gate"
    }


def test_build_and_run_bind_sources_and_publish_deterministically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    input_root = tmp_path / "inputs"
    input_root.mkdir()
    paths = {
        "metadata": tmp_path / "metadata.json",
        "panel_d_notebook": tmp_path / "panel-d.ipynb",
        "panel_e_notebook": tmp_path / "panel-e.ipynb",
        "panel_d_cache": tmp_path / "cache.npz",
        "utils": input_root / "59258276_utils.py",
        "provider": tmp_path / "provider.json",
    }
    for label, path in paths.items():
        path.write_bytes(f"authenticated-{label}".encode())
    for constant, label in (
        ("_METADATA_SHA256", "metadata"),
        ("_PANEL_D_NOTEBOOK_SHA256", "panel_d_notebook"),
        ("_PANEL_E_NOTEBOOK_SHA256", "panel_e_notebook"),
        ("_PANEL_D_CACHE_SHA256", "panel_d_cache"),
        ("_UTILS_SHA256", "utils"),
    ):
        monkeypatch.setattr(
            maglov2_odmr_features, constant, sha256(paths[label].read_bytes()).hexdigest()
        )

    acquisitions: list[OxfordOdmrAcquisition] = []
    panel_d_spec = OxfordOdmrSpec(
        "figure_1d", None, None, 1, "panel-d.npz", "panel-d.npz", 1, "0" * 64, None
    )
    acquisitions.append(OxfordOdmrAcquisition(panel_d_spec, np.ones((1, 100)), 1.0, 1))
    for position in (-2, -1, 0, 1, 2):
        for sweep in range(4):
            spec = OxfordOdmrSpec(
                "figure_1e",
                position,
                sweep,
                10 + len(acquisitions),
                f"{position}/{sweep}.npz",
                f"{position}-{sweep}.npz",
                1,
                f"{len(acquisitions):064x}",
                0.021 + position * 0.001,
            )
            acquisitions.append(OxfordOdmrAcquisition(spec, np.ones((1, 100)), 1.0, 1))

    def authenticated_loader(root: Path, provider: Path) -> tuple[OxfordOdmrAcquisition, ...]:
        assert root == input_root
        assert provider.read_bytes() == b"authenticated-provider"
        return tuple(acquisitions)

    monkeypatch.setattr(maglov2_odmr_features, "load_oxford_maglov2_odmr", authenticated_loader)
    monkeypatch.setattr(
        maglov2_odmr_features,
        "build_maglov2_odmr_axis_conformance",
        lambda *_args: {"result_sha256": "axis-result"},
    )
    monkeypatch.setattr(
        maglov2_odmr_features,
        "_analyze_panel_d",
        lambda *_args: {"status": "panel-d"},
    )
    monkeypatch.setattr(
        maglov2_odmr_features,
        "_analyze_panel_e",
        lambda *_args: [],
    )
    arguments = {
        "input_root": input_root,
        "provider_record_path": paths["provider"],
        "metadata_path": paths["metadata"],
        "panel_d_notebook_path": paths["panel_d_notebook"],
        "panel_e_notebook_path": paths["panel_e_notebook"],
        "panel_d_cache_path": paths["panel_d_cache"],
    }
    first = maglov2_odmr_features.build_maglov2_odmr_feature_audit(**arguments)
    second = maglov2_odmr_features.build_maglov2_odmr_feature_audit(**arguments)
    assert first == second
    assert first["result_sha256"] == canonical_sha256(
        {key: value for key, value in first.items() if key != "result_sha256"}
    )
    assert len(cast(list[object], first["acquisition_manifest"])) == 21
    source_artifacts = cast(dict[str, object], first["source_artifacts"])
    assert "deposited_processing_operators" in source_artifacts

    output_path, published = maglov2_odmr_features.run_maglov2_odmr_feature_audit(
        **arguments, output_root=tmp_path / "outputs"
    )
    assert published == first
    assert first["result_sha256"] in output_path.name
    with pytest.raises(FileExistsError, match="already exists"):
        maglov2_odmr_features.run_maglov2_odmr_feature_audit(
            **arguments, output_root=tmp_path / "outputs"
        )


def test_panel_operators_preserve_separate_estimands_and_nested_repeats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    accepted = {
        "status": "accepted_retrospective_feature",
        "centre_hz": 600.0e6,
        "effective_fwhm_hz": 80.0e6,
    }
    paired_fits = {"lorentzian": accepted, "gaussian": accepted}
    monkeypatch.setattr(
        maglov2_odmr_features,
        "_percent_residual",
        lambda y, _start, _end: np.linspace(-1.0, 1.0, y.size),
    )
    monkeypatch.setattr(maglov2_odmr_features, "_fit_both", lambda *_args: paired_fits)
    monkeypatch.setattr(
        maglov2_odmr_features, "_load_panel_d_cache", lambda _path: np.ones((280, 100))
    )

    panel_d_spec = OxfordOdmrSpec("figure_1d", None, None, 1, "d.npz", "d.npz", 2, "0" * 64, None)
    panel_d = OxfordOdmrAcquisition(panel_d_spec, np.ones((2, 100)), 1.0, 1)
    panel_d_result = maglov2_odmr_features._analyze_panel_d(
        panel_d, np.linspace(805.920e6, 405.920e6, 100), tmp_path / "unused.npz"
    )
    assert panel_d_result["estimand"] == "separate_single_selected_spectrum_diagnostic"
    assert panel_d_result["pooling_status"] == "forbidden_with_figure_1e_without_discrepancy_model"

    panel_e: list[OxfordOdmrAcquisition] = []
    notebook_fields = {-2: 0.01925, -1: 0.02028, 0: 0.0213, 1: 0.02248, 2: 0.02375}
    for position in (-2, -1, 0, 1, 2):
        for sweep in range(4):
            spec = OxfordOdmrSpec(
                "figure_1e",
                position,
                sweep,
                100 + len(panel_e),
                f"{position}/{sweep}.npz",
                f"{position}-{sweep}.npz",
                2,
                f"{len(panel_e) + 1:064x}",
                notebook_fields[position],
            )
            panel_e.append(OxfordOdmrAcquisition(spec, np.ones((2, 100)), 1.0, 1))
    results = maglov2_odmr_features._analyze_panel_e(
        tuple(panel_e),
        np.linspace(785.717e6, 426.122e6, 90),
        np.linspace(805.920e6, 405.920e6, 90),
    )
    assert len(results) == 5
    assert all(row["technical_sweep_count"] == 4 for row in results)
    assert all(
        cast(dict[str, object], row["technical_repeat_summary"])[
            "independent_biological_replicates"
        ]
        == "unresolved"
        for row in results
    )
    assert results[0]["metadata_b0_tesla"] == 0.02164
    assert results[0]["notebook_measured_b0_tesla"] == 0.01925


def test_baseline_operator_and_panel_d_cache_have_explicit_failure_boundaries(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fixed_fit(*_args: object, **_kwargs: object) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray([1.0, 0.0, 0.0, 0.0, 0.0]), np.eye(5)

    monkeypatch.setattr(maglov2_odmr_features, "curve_fit", fixed_fit)
    residual = maglov2_odmr_features._percent_residual(np.linspace(1.0, 2.0, 100), 10, 80)
    assert residual is not None
    assert np.isfinite(residual).all()

    def failed_fit(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError

    monkeypatch.setattr(maglov2_odmr_features, "curve_fit", failed_fit)
    assert maglov2_odmr_features._percent_residual(np.ones(100), 10, 80) is None

    cache = tmp_path / "cache.npz"
    np.savez(cache, detrended=np.ones((280, 100), dtype=np.float64))
    monkeypatch.setattr(
        maglov2_odmr_features,
        "_PANEL_D_CACHE_SHA256",
        sha256(cache.read_bytes()).hexdigest(),
    )
    loaded = maglov2_odmr_features._load_panel_d_cache(cache)
    assert loaded.shape == (280, 100)


def test_qbi_guidance_and_summary_keep_forward_model_boundary() -> None:
    guidance = maglov2_odmr_features._qbi_guidance()
    assert "sub-mT magnetic-field-effect response" in cast(list[str], guidance["cannot_resolve"])
    assert guidance["sample_size_status"] == (
        "not_recommended_without_independent_preparations_and_discrepancy"
    )
    accepted = {
        "status": "accepted_retrospective_feature",
        "centre_hz": 600.0e6,
        "effective_fwhm_hz": 80.0e6,
    }
    rows: list[dict[str, object]] = [
        {"corrected_axis_fits": {"lorentzian": accepted, "gaussian": accepted}}
    ]
    summary = maglov2_odmr_features._plain_english(rows)
    assert "2 accepted group-level shape fits" in summary
    assert "do not calibrate the sub-mT MagLOV2 forward model" in summary
    assert maglov2_odmr_features._rmse(np.zeros(2), np.ones(2)) == 1.0
