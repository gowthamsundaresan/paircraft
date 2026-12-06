"""Conformance comparison between the Xu 2021 model reconstruction and source surfaces."""

from __future__ import annotations

from dataclasses import asdict
from math import sqrt
from pathlib import Path
from typing import Final, cast

from paircraft.experiments.xu2021 import load_xu2021_figure_4
from paircraft.spin.xu2021 import (
    Xu2021Figure4Specification,
    xu2021_absolute_magnetic_field_effect,
)
from paircraft.sweeps.storage import canonical_sha256, publish_canonical_json_once

_SCHEMA: Final = "paircraft-xu2021-figure4-conformance-v1"
_ANCHORS: Final = ((4.0, 4.0), (7.0, 6.0), (6.0, 7.0), (7.0, 7.0), (9.0, 9.0))
_ABSOLUTE_CONFORMANCE_TOLERANCE: Final = 1e-8
_CLAIM_BOUNDARY: Final = (
    "Independent selected-point reconstruction of the deposited Xu 2021 Figure 4 calculation, "
    "not a fit or experimental validation. A mismatch can establish that this implementation and "
    "the deposited surface differ; by itself it cannot identify whether the cause is an "
    "implementation error, an unstated numerical convention, or a difference between the "
    "deposited code and the workbook used for publication."
)


def run_xu2021_figure4_conformance(workbook_path: Path) -> dict[str, object]:
    """Evaluate predeclared anchor coordinates on both deposited Figure 4 surfaces."""

    surfaces = load_xu2021_figure_4(workbook_path)
    rows: list[dict[str, object]] = []
    for surface in surfaces:
        for log_forward, log_back in _ANCHORS:
            deposited = surface.point(log_forward, log_back)
            predicted, target, reference = xu2021_absolute_magnetic_field_effect(
                surface.field_tesla,
                10.0**log_back,
                10.0**log_forward,
            )
            residual = predicted - deposited.absolute_forward_yield_effect
            rows.append(
                {
                    "surface_id": surface.surface_id,
                    "field_tesla": surface.field_tesla,
                    "log10_forward_rate_per_second": log_forward,
                    "log10_back_recombination_rate_per_second": log_back,
                    "deposited_absolute_forward_yield_effect": (
                        deposited.absolute_forward_yield_effect
                    ),
                    "reconstructed_absolute_forward_yield_effect": predicted,
                    "signed_difference": residual,
                    "absolute_difference": abs(residual),
                    "within_declared_conformance_tolerance": (
                        abs(residual) <= _ABSOLUTE_CONFORMANCE_TOLERANCE
                    ),
                    "target_solver_relative_residual": target.relative_residual,
                    "reference_solver_relative_residual": reference.relative_residual,
                    "requested_solver_relative_tolerance": target.requested_relative_tolerance,
                    "solver_restart": target.restart,
                    "solver_maximum_restart_cycles": target.maximum_restart_cycles,
                    "target_probability_total": target.total_yield,
                    "reference_probability_total": reference.total_yield,
                }
            )
    summaries: list[dict[str, object]] = []
    for surface in surfaces:
        selected = [row for row in rows if row["surface_id"] == surface.surface_id]
        errors = [cast(float, row["signed_difference"]) for row in selected]
        summaries.append(
            {
                "surface_id": surface.surface_id,
                "field_tesla": surface.field_tesla,
                "anchor_count": len(selected),
                "maximum_absolute_difference": max(abs(error) for error in errors),
                "root_mean_squared_difference": sqrt(
                    sum(error**2 for error in errors) / len(errors)
                ),
                "all_anchors_conform": all(
                    cast(bool, row["within_declared_conformance_tolerance"]) for row in selected
                ),
                "deposited_surface_sha256": surface.datum_sha256,
            }
        )
    specification = Xu2021Figure4Specification()
    payload: dict[str, object] = {
        "schema_version": _SCHEMA,
        "claim_boundary": _CLAIM_BOUNDARY,
        "specification": asdict(specification),
        "specification_sha256": specification.specification_sha256,
        "workbook_sha256": surfaces[0].artifact.sha256,
        "anchor_coordinates": [list(anchor) for anchor in _ANCHORS],
        "absolute_conformance_tolerance": _ABSOLUTE_CONFORMANCE_TOLERANCE,
        "conformance_tolerance_rationale": (
            "Absolute yield tolerance equal to the requested linear-solver relative tolerance; "
            "it is 50,000 times smaller than the narrowest 0.0005 published contour interval."
        ),
        "rows": rows,
        "surface_summaries": summaries,
        "overall_conformance": all(
            cast(bool, summary["all_anchors_conform"]) for summary in summaries
        ),
        "interpretation": (
            "Passing establishes selected-point numerical agreement with the deposited simulation "
            "surfaces. It does not validate the optical observation operator, Cry4 parameters, "
            "experimental calibration, or mutation-level prediction. A failure blocks oracle use "
            "until the mismatch is resolved or bounded by an explicit discrepancy model."
        ),
    }
    return {**payload, "result_sha256": canonical_sha256(payload)}


def publish_xu2021_figure4_conformance(report: dict[str, object], output_root: Path) -> Path:
    """Publish one immutable content-addressed conformance report."""

    payload = {key: value for key, value in report.items() if key != "result_sha256"}
    expected = canonical_sha256(payload)
    if report.get("result_sha256") != expected:
        raise ValueError("Xu Figure 4 conformance result hash is invalid")
    destination = output_root / f"xu2021-figure4-conformance-{expected}.json"
    return publish_canonical_json_once(destination, report)
