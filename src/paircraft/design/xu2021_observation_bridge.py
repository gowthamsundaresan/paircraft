"""Explicit hypothesis connecting Xu spin yields to one processed optical observable."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Final

from paircraft.experiments.published import PublishedObservable, PublishedSeries
from paircraft.spin.xu2021 import Xu2021Figure4Specification, solve_xu2021_reaction_yield

_MAPPING_STATUS: Final = "hypothesis_only_not_calibrated"
_CLAIM_BOUNDARY: Final = (
    "This diagnostic assumes that the fractional 530-nm radical-absorbance response equals the "
    "fractional change in the Xu Figure 4 forward yield. The publication does not establish that "
    "observation operator. The result is not a fit, calibrated prediction, or validation of Cry4."
)


@dataclass(frozen=True, slots=True)
class Xu2021ObservationBridgePoint:
    """One observed field response and the corresponding hypothesis-only model response."""

    field_tesla: float
    observed_fractional_effect: float
    hypothesized_fractional_forward_yield_effect: float
    residual: float
    target_solver_relative_residual: float
    reference_solver_relative_residual: float


@dataclass(frozen=True, slots=True)
class Xu2021ObservationBridge:
    """A deliberately uncalibrated comparison for the ErCry4 WT pH 8 series."""

    source_series_id: str
    source_series_sha256: str
    back_recombination_rate_per_second: float
    forward_rate_per_second: float
    specification_sha256: str
    points: tuple[Xu2021ObservationBridgePoint, ...]
    root_mean_squared_residual: float
    mapping_status: str = _MAPPING_STATUS
    claim_boundary: str = _CLAIM_BOUNDARY

    def __post_init__(self) -> None:
        if self.mapping_status != _MAPPING_STATUS or self.claim_boundary != _CLAIM_BOUNDARY:
            raise ValueError("Xu observation bridge claim boundary is fixed")
        if not self.points or not isfinite(self.root_mean_squared_residual):
            raise ValueError("Xu observation bridge requires finite comparison points")


def compare_xu2021_ercry4_wt_ph8_yield_hypothesis(
    series: PublishedSeries,
    *,
    back_recombination_rate_per_second: float,
    forward_rate_per_second: float,
) -> Xu2021ObservationBridge:
    """Compare one fixed rate pair with the processed ErCry4 WT pH 8 field series.

    This function intentionally performs no fitting. It exposes the missing observation model
    rather than allowing a numerical optimizer to make that assumption invisible.
    """

    conditions = dict(series.conditions)
    if (
        series.observable is not PublishedObservable.FIELD_RESPONSE
        or series.system != "ErCry4"
        or series.construct != "WT"
        or conditions.get("pH") != "8"
        or series.x_name != "magnetic_flux_density"
        or series.x_unit != "tesla"
        or series.signal_unit != "1"
    ):
        raise ValueError("Xu observation bridge accepts only the ErCry4 WT pH 8 Figure 2ab series")

    reference = solve_xu2021_reaction_yield(
        0.0,
        back_recombination_rate_per_second,
        forward_rate_per_second,
    )
    if reference.forward_yield <= 0:
        raise ArithmeticError("Xu zero-field forward yield must be strictly positive")
    points: list[Xu2021ObservationBridgePoint] = []
    for field_tesla, observed in zip(series.x_values_si, series.signal_values, strict=True):
        target = (
            reference
            if field_tesla == 0.0
            else solve_xu2021_reaction_yield(
                field_tesla,
                back_recombination_rate_per_second,
                forward_rate_per_second,
            )
        )
        predicted = (target.forward_yield - reference.forward_yield) / reference.forward_yield
        points.append(
            Xu2021ObservationBridgePoint(
                field_tesla=field_tesla,
                observed_fractional_effect=observed,
                hypothesized_fractional_forward_yield_effect=predicted,
                residual=predicted - observed,
                target_solver_relative_residual=target.relative_residual,
                reference_solver_relative_residual=reference.relative_residual,
            )
        )
    rms = (sum(point.residual**2 for point in points) / len(points)) ** 0.5
    return Xu2021ObservationBridge(
        source_series_id=series.series_id,
        source_series_sha256=series.datum_sha256,
        back_recombination_rate_per_second=back_recombination_rate_per_second,
        forward_rate_per_second=forward_rate_per_second,
        specification_sha256=Xu2021Figure4Specification().specification_sha256,
        points=tuple(points),
        root_mean_squared_residual=rms,
    )
