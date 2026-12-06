from pathlib import Path
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

import paircraft.design.maglov_readout_sweep as sweep
from paircraft.design.maglov_readout import (
    Maglov2ReadoutDesignSpecification,
    TimingRealization,
    maglov2_readout_design_contract,
    publish_maglov2_readout_design_contract,
)
from paircraft.sweeps.storage import canonical_sha256


def test_empirical_exposure_integral_matches_dense_quadrature() -> None:
    segments = sweep._schedule(3.0, 15, 1, TimingRealization.UNIFORM, 0.2)
    exact = sweep._empirical_template(segments, 10.0)
    first_on = 15
    exposure = segments[1].exposures[0]
    start_state = 0.0
    times = np.linspace(exposure.start_seconds, exposure.stop_seconds, 10001)
    dense = np.trapezoid(1.0 + (start_state - 1.0) * np.exp(-times / 10.0), times) / 0.2

    assert exact[first_on] == pytest.approx(dense, rel=1e-9)


def test_four_state_template_is_effective_not_a_microscopic_yield() -> None:
    segments = sweep._schedule(3.0, 15, 1, TimingRealization.GAP_AFTER, 0.2)
    template = sweep._four_state_template(segments, 0.01, 1.0)

    assert template.shape == (30,)
    assert np.all(np.isfinite(template))
    assert np.max(np.abs(template)) > 0.0


def test_template_grid_executes_registered_families_and_refuses_unknown_family() -> None:
    spec = Maglov2ReadoutDesignSpecification()
    segments = sweep._schedule(3.0, 15, 1, TimingRealization.GAP_AFTER, 0.2)

    empirical, empirical_error = sweep._template_grid(
        "maglov2_empirical_single_tau_v1", segments, (1.0,), 1.0, spec
    )
    four_state, four_state_error = sweep._template_grid(
        "maglov2_four_state_effective_v1", segments, (1.0,), -2.0, spec
    )

    assert set(empirical) == {-0.25, -0.01, 0.0, 0.01, 0.25}
    assert set(four_state) == set(empirical)
    assert empirical_error == 0.0
    assert 0.0 <= four_state_error <= 5e-7
    with pytest.raises(ValueError, match="unsupported"):
        sweep._family_template("unknown", segments, (1.0,), 0.0)


def test_direct_recovery_constraint_only_tightens_effective_rate() -> None:
    spec = Maglov2ReadoutDesignSpecification()
    grid = np.linspace(0.0, 1.0, 30)
    templates = {
        -0.25: grid**1.2,
        -0.01: grid**1.01,
        0.0: grid,
        0.01: grid**0.99,
        0.25: grid**0.8,
    }
    free = sweep._recover(
        "maglov2_four_state_effective_v1",
        0.05,
        -2.0,
        3.0,
        15,
        1,
        TimingRealization.UNIFORM,
        (1.0,),
        0.01,
        1,
        False,
        templates,
        0.0,
        spec,
    )
    constrained = sweep._recover(
        "maglov2_four_state_effective_v1",
        0.05,
        -2.0,
        3.0,
        15,
        1,
        TimingRealization.UNIFORM,
        (1.0,),
        0.01,
        1,
        True,
        templates,
        0.0,
        spec,
    )
    free_sd = cast(list[float], free["posterior_sd"])
    constrained_sd = cast(list[float], constrained["posterior_sd"])

    assert constrained_sd[1] < free_sd[1]
    assert constrained_sd[0] <= free_sd[0]
    assert free["independent_acquisitions_per_illumination_condition"] == 1
    assert free["total_acquisition_series"] == 1
    assert free["camera_exposures_per_acquisition"] == 30

    three_condition = sweep._recover(
        "maglov2_four_state_effective_v1",
        0.05,
        -2.0,
        3.0,
        15,
        1,
        TimingRealization.UNIFORM,
        (0.5, 1.0, 2.0),
        0.01,
        2,
        True,
        templates,
        0.0,
        spec,
    )
    assert three_condition["total_acquisition_series"] == 6
    assert three_condition["total_camera_exposures"] == 180


def test_full_contract_records_impossible_camera_cell_and_refusals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_recover(
        family: str,
        amplitude: float,
        rate: float,
        dwell: float,
        frames: int,
        cycles: int,
        timing: TimingRealization,
        factors: tuple[float, ...],
        noise: float,
        acquisitions: int,
        direct: bool,
        templates: dict[float, NDArray[np.float64]],
        maximum_conservation_error: float,
        spec: Maglov2ReadoutDesignSpecification,
    ) -> dict[str, object]:
        del rate, templates, maximum_conservation_error, spec
        return {
            "family": family,
            "amplitude_center": amplitude,
            "state_dwell_seconds": dwell,
            "frames_per_state": frames,
            "cycles": cycles,
            "timing_realization": timing.value,
            "illumination_factors": list(factors),
            "noise_fraction_of_off_signal": noise,
            "independent_acquisitions_per_illumination_condition": acquisitions,
            "direct_recovery_constraint": direct,
        }

    monkeypatch.setattr(sweep, "_template_grid", lambda *_: ({}, 0.0))
    monkeypatch.setattr(sweep, "_recover", fake_recover)
    monkeypatch.setattr(sweep, "_minimum_designs", lambda *_: [])

    result = sweep.build_maglov2_readout_sweep(maglov2_readout_design_contract())

    excluded = cast(list[dict[str, object]], result["excluded_design_cells"])
    assert {item["state_dwell_seconds"] for item in excluded} == {3.0}
    assert {item["frames_per_state"] for item in excluded} == {45}
    assert result["tesla_optimization_status"] == (
        "refused_missing_maglov2_field_to_yield_forward_map"
    )
    assert result["timing_robust_minimum_status"] == "refused_missing_measured_timestamps"
    rows = cast(list[dict[str, object]], result["design_rows"])
    empirical = [item for item in rows if item["family"] == "maglov2_empirical_single_tau_v1"]
    assert {tuple(cast(list[float], item["illumination_factors"])) for item in empirical} == {
        (1.0,)
    }
    assert result["ross_reference_inputs_sha256"]
    assert "refused_absolute_yields_nonidentifiable" in str(result["family_status"])


def test_sweep_publication_and_strict_reload_reconstruct_the_document(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path
    contract_path = publish_maglov2_readout_design_contract(
        maglov2_readout_design_contract(), root / "contracts"
    )
    payload: dict[str, object] = {
        "schema_version": "test-maglov-sweep-v1",
        "contract": maglov2_readout_design_contract(),
        "design_rows": [],
    }
    document = {**payload, "result_sha256": canonical_sha256(payload)}
    monkeypatch.setattr(sweep, "build_maglov2_readout_sweep", lambda *_: document)

    path, published = sweep.run_maglov2_readout_sweep(contract_path, root / "outputs")

    assert published == document
    assert sweep.load_maglov2_readout_sweep(path) == document
    path.write_text("{}")
    with pytest.raises(ValueError):
        sweep.run_maglov2_readout_sweep(contract_path, root / "outputs")


def test_minimum_designs_rank_total_cost_and_retain_never_succeeds() -> None:
    spec = Maglov2ReadoutDesignSpecification()
    base: dict[str, object] = {
        "family": "maglov2_empirical_single_tau_v1",
        "amplitude_center": 0.05,
        "noise_fraction_of_off_signal": 0.01,
        "direct_recovery_constraint": False,
        "timing_realization": TimingRealization.UNIFORM.value,
        "effective_parameters_recovered": True,
        "total_acquisition_series": 3,
        "total_camera_exposures": 90,
        "state_dwell_seconds": 10.0,
    }
    cheaper = {**base, "total_acquisition_series": 1, "total_camera_exposures": 30}
    failed = {
        **base,
        "amplitude_center": -0.05,
        "effective_parameters_recovered": False,
    }

    minima = sweep._minimum_designs([base, cheaper, failed], spec)

    successful = next(item for item in minima if item["amplitude_center"] == 0.05)
    refused = next(item for item in minima if item["amplitude_center"] == -0.05)
    assert successful["minimum"] == cheaper
    assert successful["status"] == "success"
    assert refused["minimum"] is None
    assert refused["status"] == "never_succeeds"
