"""Tests for the Xu 2021 Figure 4 spin-dynamics reconstruction."""

import pytest

from paircraft.spin.xu2021 import (
    Xu2021Figure4Specification,
    solve_xu2021_reaction_yield,
    xu2021_absolute_magnetic_field_effect,
)


def test_xu_reconstruction_conserves_probability_and_matches_implemented_equation() -> None:
    effect, target, reference = xu2021_absolute_magnetic_field_effect(0.03, 1e7, 1e7)
    low_field_effect, _, _ = xu2021_absolute_magnetic_field_effect(50e-6, 1e7, 1e7)
    assert effect == pytest.approx(-0.0812806284072588, abs=2e-10)
    assert low_field_effect == pytest.approx(0.0006943616279210252, abs=2e-10)
    assert target.total_yield == pytest.approx(1.0, abs=1e-7)
    assert reference.total_yield == pytest.approx(1.0, abs=1e-7)
    assert target.relative_residual <= target.requested_relative_tolerance


def test_xu_specification_and_solver_fail_closed_on_altered_or_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="fixed"):
        Xu2021Figure4Specification(relaxation_rate_per_second=2e6)
    with pytest.raises(ValueError, match="nonnegative"):
        solve_xu2021_reaction_yield(-1e-6, 1e7, 1e7)
    with pytest.raises(ValueError, match="strictly positive"):
        solve_xu2021_reaction_yield(0.0, 0.0, 1e7)
