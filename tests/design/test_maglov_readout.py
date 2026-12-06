from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest

import paircraft.design.maglov_readout as maglov_module
from paircraft.design.maglov_readout import (
    ExposureWindow,
    Maglov2ReadoutDesignSpecification,
    ReadoutSegment,
    TimingRealization,
    YieldControlState,
    maglov2_readout_design_contract,
    proposed_state_segment,
    simulate_readout_schedule,
)
from paircraft.readout import FourStateModel, ground_state, ross_2026_reference_inputs


def test_exposure_integral_matches_dense_numerical_quadrature() -> None:
    reference = ross_2026_reference_inputs()
    segment = ReadoutSegment(
        YieldControlState.OFF,
        0.5,
        (ExposureWindow(0.1, 0.4),),
    )
    result = simulate_readout_schedule(
        reference.rates,
        reference.field_off_yield,
        reference.field_on_yield,
        (segment,),
        initial=ground_state(),
    )
    model = FourStateModel(reference.rates, reference.field_off_yield)
    times = tuple(float(value) for value in np.linspace(0.0, 0.4, 4001))
    states = model.evolve(ground_state(), times)
    rates = np.asarray([model.fluorescence_emission_rate(state) for state in states])
    mask = np.asarray(times) >= 0.1
    independent = np.trapezoid(rates[mask], np.asarray(times)[mask])

    assert result.exposures[0].integrated_emission == pytest.approx(independent, rel=2e-5)


def test_switching_is_state_continuous_and_conserves_population() -> None:
    reference = ross_2026_reference_inputs()
    off = proposed_state_segment(
        YieldControlState.OFF,
        duration_seconds=1.0,
        frames=2,
        exposure_seconds=0.2,
        timing=TimingRealization.GAP_AFTER,
    )
    on = replace(off, control_state=YieldControlState.ON)
    result = simulate_readout_schedule(
        reference.rates,
        reference.field_off_yield,
        reference.field_on_yield,
        (off, on),
        initial=ground_state(),
    )

    assert result.total_duration_seconds == 2.0
    assert len(result.exposures) == 4
    assert sum(result.final_state.as_tuple()) == pytest.approx(1.0, abs=1e-10)
    assert result.exposures[2].start_seconds == 1.0


def test_registered_timing_realizations_remain_distinct() -> None:
    segments = [
        proposed_state_segment(
            YieldControlState.OFF,
            duration_seconds=10.0,
            frames=45,
            exposure_seconds=0.2,
            timing=timing,
        )
        for timing in TimingRealization
    ]

    starts = [tuple(item.start_seconds for item in segment.exposures) for segment in segments]
    assert len(set(starts)) == 3
    assert starts[1][0] == 0.0
    assert starts[2][0] == pytest.approx(1.0)


def test_contract_refuses_tesla_optimization_and_keeps_maglov2_primary() -> None:
    contract = maglov2_readout_design_contract()

    assert contract["primary_system"] == "MagLOV2"
    assert contract["field_semantics"] == "nominal_off_on_control_only"
    assert str(contract["tesla_optimization_status"]).startswith("refused_")
    assert "not pooled" in str(contract["secondary_system_policy"])
    assert contract["result_sha256"] == maglov2_readout_design_contract()["result_sha256"]


def test_nonconserving_matrix_propagation_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    reference = ross_2026_reference_inputs()
    segment = proposed_state_segment(
        YieldControlState.OFF,
        duration_seconds=1.0,
        frames=1,
        exposure_seconds=0.5,
        timing=TimingRealization.GAP_AFTER,
    )
    monkeypatch.setattr(maglov_module, "expm", lambda _matrix: 2.0 * np.eye(5))

    with pytest.raises(ArithmeticError, match="conservation"):
        simulate_readout_schedule(
            reference.rates,
            reference.field_off_yield,
            reference.field_on_yield,
            (segment,),
            initial=ground_state(),
        )

    with pytest.raises(ValueError, match="primary system"):
        Maglov2ReadoutDesignSpecification(primary_system="MagLOV")


@pytest.mark.parametrize(
    "builder",
    [
        lambda: ExposureWindow(-1.0, 1.0),
        lambda: ExposureWindow(1.0, 1.0),
        lambda: ReadoutSegment(
            YieldControlState.OFF,
            1.0,
            (ExposureWindow(0.5, 1.1),),
        ),
        lambda: proposed_state_segment(
            YieldControlState.OFF,
            duration_seconds=1.0,
            frames=10,
            exposure_seconds=0.2,
            timing=TimingRealization.UNIFORM,
        ),
    ],
)
def test_invalid_proposed_schedules_fail_closed(builder: Callable[[], object]) -> None:
    with pytest.raises(ValueError):
        builder()
