"""Crash-resumable exact grid and certified interpolation for the Xu field model."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final, Literal, cast

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import RBFInterpolator

from paircraft.experiments.published import PublishedSeries
from paircraft.spin.xu2021 import Xu2021Figure4Specification, solve_xu2021_reaction_yield
from paircraft.sweeps.storage import (
    canonical_json_bytes,
    canonical_sha256,
    publish_canonical_json_once,
    read_regular,
)

_SCHEMA: Final = "paircraft-xu2021-field-surrogate-v1"
_POINT_SCHEMA: Final = "paircraft-xu2021-field-surrogate-point-v1"
_CLAIM_BOUNDARY: Final = (
    "Deterministic interpolation of the source-conformant Xu reduced spin model. Certification "
    "bounds interpolation error only; it does not validate Cry4 parameters, the optical mapping, "
    "experimental calibration, commercial reuse rights, or low-field prediction."
)
FloatArray = NDArray[np.float64]
YieldEvaluator = Callable[[float, float, float], float]


@dataclass(frozen=True, slots=True)
class Xu2021SurrogateSpecification:
    """Immutable rate grid, validation points, and fail-closed error threshold."""

    log10_rate_grid: tuple[float, ...] = tuple(4.0 + 0.5 * index for index in range(11))
    validation_log10_rate_pairs: tuple[tuple[float, float], ...] = (
        (4.25, 4.25),
        (4.75, 6.25),
        (5.25, 8.25),
        (5.75, 5.25),
        (6.25, 7.75),
        (6.75, 4.75),
        (7.25, 6.75),
        (8.25, 8.75),
    )
    maximum_absolute_fractional_response_error: float = 5e-6

    def __post_init__(self) -> None:
        if len(self.log10_rate_grid) < 2 or any(
            right <= left
            for left, right in zip(self.log10_rate_grid, self.log10_rate_grid[1:], strict=False)
        ):
            raise ValueError("Xu surrogate rate grid must be strictly increasing")
        lower, upper = self.log10_rate_grid[0], self.log10_rate_grid[-1]
        if any(
            not lower < forward < upper or not lower < back < upper
            for forward, back in self.validation_log10_rate_pairs
        ):
            raise ValueError("Xu surrogate validation points must lie inside the rate domain")
        if self.maximum_absolute_fractional_response_error <= 0:
            raise ValueError("Xu surrogate error threshold must be strictly positive")


@dataclass(frozen=True, slots=True)
class Xu2021AdaptiveSurrogateSpecification:
    """Disjoint refinement, model-selection, and final-certification coordinates."""

    refinement_log10_rate_pairs: tuple[tuple[float, float], ...] = (
        (4.25, 4.25),
        (4.75, 6.25),
        (5.25, 8.25),
        (5.75, 5.25),
        (6.25, 7.75),
        (6.75, 4.75),
        (7.25, 6.75),
        (8.25, 8.75),
    )
    selection_log10_rate_pairs: tuple[tuple[float, float], ...] = (
        (4.25, 5.25),
        (4.75, 7.25),
        (5.25, 4.75),
        (5.75, 8.75),
        (6.25, 6.25),
        (7.75, 5.75),
    )
    certification_log10_rate_pairs: tuple[tuple[float, float], ...] = (
        (4.25, 7.75),
        (4.75, 4.25),
        (5.25, 6.75),
        (5.75, 7.25),
        (6.75, 5.25),
        (7.25, 8.25),
        (8.25, 5.75),
        (8.75, 7.25),
    )

    def __post_init__(self) -> None:
        groups = (
            set(self.refinement_log10_rate_pairs),
            set(self.selection_log10_rate_pairs),
            set(self.certification_log10_rate_pairs),
        )
        if any(not group for group in groups):
            raise ValueError("Xu adaptive surrogate coordinate groups must be nonempty")
        if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
            raise ValueError("Xu adaptive surrogate coordinate groups must be disjoint")


def _forward_yield(field_tesla: float, back: float, forward: float) -> float:
    return solve_xu2021_reaction_yield(field_tesla, back, forward).forward_yield


def _authenticate_conformance(path: Path) -> dict[str, object]:
    raw = read_regular(path, "Xu Figure 4 conformance report")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("Xu conformance report is not valid JSON") from error
    if not isinstance(value, dict):
        raise ValueError("Xu conformance report must contain one object")
    report = cast(dict[str, object], value)
    result_sha256 = report.get("result_sha256")
    payload = {key: item for key, item in report.items() if key != "result_sha256"}
    if not isinstance(result_sha256, str) or result_sha256 != canonical_sha256(payload):
        raise ValueError("Xu conformance report content identity is invalid")
    if report.get("overall_conformance") is not True:
        raise ValueError("Xu surrogate requires passing Figure 4 conformance")
    if report.get("specification_sha256") != Xu2021Figure4Specification().specification_sha256:
        raise ValueError("Xu conformance report uses a different solver specification")
    return report


def _point_payload(
    log_forward: float,
    log_back: float,
    fields: tuple[float, ...],
    evaluator: YieldEvaluator,
) -> dict[str, object]:
    forward = 10.0**log_forward
    back = 10.0**log_back
    reference = evaluator(0.0, back, forward)
    if not 0 < reference <= 1:
        raise ArithmeticError("Xu surrogate zero-field yield must lie in (0, 1]")
    effects = [evaluator(field, back, forward) - reference for field in fields]
    payload: dict[str, object] = {
        "schema_version": _POINT_SCHEMA,
        "log10_forward_rate_per_second": log_forward,
        "log10_back_recombination_rate_per_second": log_back,
        "fields_tesla": list(fields),
        "zero_field_forward_yield": reference,
        "absolute_forward_yield_effects": effects,
        "solver_specification_sha256": Xu2021Figure4Specification().specification_sha256,
    }
    return {**payload, "result_sha256": canonical_sha256(payload)}


def _load_point(path: Path, expected: dict[str, object]) -> dict[str, object]:
    raw = read_regular(path, "Xu surrogate grid point")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("Xu surrogate grid point is not valid JSON") from error
    if not isinstance(value, dict):
        raise ValueError("Xu surrogate grid point must contain one object")
    point = cast(dict[str, object], value)
    payload = {key: item for key, item in point.items() if key != "result_sha256"}
    if point.get("result_sha256") != canonical_sha256(payload):
        raise ValueError("Xu surrogate grid point content identity is invalid")
    for key, expected_value in expected.items():
        if point.get(key) != expected_value:
            raise ValueError("Xu surrogate cached point contradicts the immutable plan")
    return point


def _interpolate(
    grid: tuple[float, ...],
    values: FloatArray,
    log_forward: float,
    log_back: float,
) -> FloatArray:
    forward_index = int(np.searchsorted(grid, log_forward) - 1)
    back_index = int(np.searchsorted(grid, log_back) - 1)
    f0, f1 = grid[forward_index], grid[forward_index + 1]
    b0, b1 = grid[back_index], grid[back_index + 1]
    wf = (log_forward - f0) / (f1 - f0)
    wb = (log_back - b0) / (b1 - b0)
    return np.asarray(
        (
            (1 - wf) * (1 - wb) * values[forward_index, back_index]
            + wf * (1 - wb) * values[forward_index + 1, back_index]
            + (1 - wf) * wb * values[forward_index, back_index + 1]
            + wf * wb * values[forward_index + 1, back_index + 1]
        ),
        dtype=np.float64,
    )


def build_xu2021_field_surrogate(
    series: PublishedSeries,
    conformance_path: Path,
    output_root: Path,
    *,
    specification: Xu2021SurrogateSpecification = Xu2021SurrogateSpecification(),
    evaluator: YieldEvaluator = _forward_yield,
) -> dict[str, object]:
    """Build, resume, validate, and publish inputs for one exact interpolation grid."""

    conformance = _authenticate_conformance(conformance_path)
    fields = tuple(dict.fromkeys((*series.x_values_si[1:], 50e-6)))
    plan: dict[str, object] = {
        "schema_version": _SCHEMA,
        "source_series_sha256": series.datum_sha256,
        "conformance_result_sha256": conformance["result_sha256"],
        "solver_specification_sha256": Xu2021Figure4Specification().specification_sha256,
        "fields_tesla": list(fields),
        "specification": asdict(specification),
    }
    plan_sha256 = canonical_sha256(plan)
    cache_root = output_root / "cache" / plan_sha256
    grid = specification.log10_rate_grid
    points: list[dict[str, object]] = []
    for forward_index, log_forward in enumerate(grid):
        for back_index, log_back in enumerate(grid):
            expected = {
                "schema_version": _POINT_SCHEMA,
                "log10_forward_rate_per_second": log_forward,
                "log10_back_recombination_rate_per_second": log_back,
                "fields_tesla": list(fields),
                "solver_specification_sha256": Xu2021Figure4Specification().specification_sha256,
            }
            matches = tuple(cache_root.glob(f"point-{forward_index}-{back_index}-*.json"))
            if len(matches) > 1:
                raise ValueError("Xu surrogate cache contains competing point results")
            if matches:
                point = _load_point(matches[0], expected)
            else:
                point = _point_payload(log_forward, log_back, fields, evaluator)
                digest = cast(str, point["result_sha256"])
                publish_canonical_json_once(
                    cache_root / f"point-{forward_index}-{back_index}-{digest}.json",
                    point,
                )
            points.append(point)

    size = len(grid)
    references = np.empty((size, size), dtype=np.float64)
    effects = np.empty((size, size, len(fields)), dtype=np.float64)
    for point in points:
        forward_index = grid.index(cast(float, point["log10_forward_rate_per_second"]))
        back_index = grid.index(cast(float, point["log10_back_recombination_rate_per_second"]))
        references[forward_index, back_index] = cast(float, point["zero_field_forward_yield"])
        effects[forward_index, back_index] = np.asarray(
            cast(list[float], point["absolute_forward_yield_effects"]), dtype=np.float64
        )

    validation_rows: list[dict[str, object]] = []
    maximum_error = 0.0
    for log_forward, log_back in specification.validation_log10_rate_pairs:
        exact = _point_payload(log_forward, log_back, fields, evaluator)
        exact_reference = cast(float, exact["zero_field_forward_yield"])
        exact_fractional = (
            np.asarray(cast(list[float], exact["absolute_forward_yield_effects"]), dtype=np.float64)
            / exact_reference
        )
        predicted_reference = float(_interpolate(grid, references, log_forward, log_back))
        predicted_effects = _interpolate(grid, effects, log_forward, log_back)
        predicted_fractional = predicted_effects / predicted_reference
        errors = np.abs(predicted_fractional - exact_fractional)
        row_maximum = float(np.max(errors))
        maximum_error = max(maximum_error, row_maximum)
        validation_rows.append(
            {
                "log10_forward_rate_per_second": log_forward,
                "log10_back_recombination_rate_per_second": log_back,
                "maximum_absolute_fractional_response_error": row_maximum,
                "errors_by_field": errors.tolist(),
            }
        )
    certified = maximum_error <= specification.maximum_absolute_fractional_response_error
    payload = {
        **plan,
        "plan_sha256": plan_sha256,
        "claim_boundary": _CLAIM_BOUNDARY,
        "source_rights_status": series.artifact.rights_status.value,
        "grid_point_count": len(points),
        "grid_points": points,
        "validation_rows": validation_rows,
        "maximum_validation_error": maximum_error,
        "certification_threshold": specification.maximum_absolute_fractional_response_error,
        "certified_for_recovery": certified,
        "verdict": "certified" if certified else "refused_interpolation_error_exceeds_threshold",
    }
    result_sha256 = canonical_sha256(payload)
    report = {**payload, "result_sha256": result_sha256}
    destination = output_root / f"xu2021-surrogate-{result_sha256}.json"
    if destination.exists():
        if read_regular(destination, "Xu surrogate report") != canonical_json_bytes(report):
            raise ValueError("existing Xu surrogate report contradicts its content identity")
    else:
        publish_canonical_json_once(destination, report)
    return report


def _load_surrogate_report(path: Path) -> dict[str, object]:
    raw = read_regular(path, "Xu surrogate report")
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError("Xu surrogate report is not valid JSON") from error
    if not isinstance(value, dict):
        raise ValueError("Xu surrogate report must contain one object")
    report = cast(dict[str, object], value)
    payload = {key: item for key, item in report.items() if key != "result_sha256"}
    digest = report.get("result_sha256")
    if not isinstance(digest, str) or digest != canonical_sha256(payload):
        raise ValueError("Xu surrogate report content identity is invalid")
    if path.name != f"xu2021-surrogate-{digest}.json":
        raise ValueError("Xu surrogate report filename contradicts its content identity")
    return report


def build_xu2021_adaptive_surrogate(
    base_report_path: Path,
    output_root: Path,
    *,
    specification: Xu2021AdaptiveSurrogateSpecification = (Xu2021AdaptiveSurrogateSpecification()),
    evaluator: YieldEvaluator = _forward_yield,
) -> dict[str, object]:
    """Refine a refused exact grid and certify on untouched exact coordinates."""

    base = _load_surrogate_report(base_report_path)
    fields = tuple(cast(list[float], base["fields_tesla"]))
    base_digest = cast(str, base["result_sha256"])
    cache_root = output_root / "cache" / base_digest

    def exact_point(role: str, index: int, coordinates: tuple[float, float]) -> dict[str, object]:
        log_forward, log_back = coordinates
        expected = {
            "schema_version": _POINT_SCHEMA,
            "log10_forward_rate_per_second": log_forward,
            "log10_back_recombination_rate_per_second": log_back,
            "fields_tesla": list(fields),
            "solver_specification_sha256": Xu2021Figure4Specification().specification_sha256,
        }
        matches = tuple(cache_root.glob(f"{role}-{index}-*.json"))
        if len(matches) > 1:
            raise ValueError("Xu adaptive surrogate cache contains competing point results")
        if matches:
            return _load_point(matches[0], expected)
        point = _point_payload(log_forward, log_back, fields, evaluator)
        digest = cast(str, point["result_sha256"])
        publish_canonical_json_once(cache_root / f"{role}-{index}-{digest}.json", point)
        return point

    refinement = tuple(
        exact_point("refinement", index, coordinates)
        for index, coordinates in enumerate(specification.refinement_log10_rate_pairs)
    )
    selection = tuple(
        exact_point("selection", index, coordinates)
        for index, coordinates in enumerate(specification.selection_log10_rate_pairs)
    )
    certification = tuple(
        exact_point("certification", index, coordinates)
        for index, coordinates in enumerate(specification.certification_log10_rate_pairs)
    )
    base_points = cast(list[dict[str, object]], base["grid_points"])
    training_points = (*base_points, *refinement)
    coordinates = np.asarray(
        [
            (
                cast(float, point["log10_forward_rate_per_second"]),
                cast(float, point["log10_back_recombination_rate_per_second"]),
            )
            for point in training_points
        ],
        dtype=np.float64,
    )
    values = np.asarray(
        [
            (
                cast(float, point["zero_field_forward_yield"]),
                *cast(list[float], point["absolute_forward_yield_effects"]),
            )
            for point in training_points
        ],
        dtype=np.float64,
    )
    candidates: tuple[
        tuple[str, Literal["thin_plate_spline", "cubic", "quintic"], int, int | None], ...
    ] = (
        ("thin_plate_spline_global", "thin_plate_spline", 1, None),
        ("cubic_global", "cubic", 1, None),
        ("quintic_global", "quintic", 2, None),
        ("thin_plate_spline_local40", "thin_plate_spline", 1, 40),
        ("cubic_local40", "cubic", 1, 40),
    )

    def errors(
        interpolator: RBFInterpolator,
        exact_points: tuple[dict[str, object], ...],
    ) -> tuple[float, list[dict[str, object]]]:
        rows: list[dict[str, object]] = []
        maximum = 0.0
        for point in exact_points:
            coordinate = np.asarray(
                [
                    [
                        point["log10_forward_rate_per_second"],
                        point["log10_back_recombination_rate_per_second"],
                    ]
                ],
                dtype=np.float64,
            )
            predicted = np.asarray(interpolator(coordinate)[0], dtype=np.float64)
            exact_reference = cast(float, point["zero_field_forward_yield"])
            exact_fractional = (
                np.asarray(
                    cast(list[float], point["absolute_forward_yield_effects"]), dtype=np.float64
                )
                / exact_reference
            )
            if predicted[0] <= 0:
                field_errors = np.full(len(fields), np.inf)
            else:
                field_errors = np.abs(predicted[1:] / predicted[0] - exact_fractional)
            row_maximum = float(np.max(field_errors))
            maximum = max(maximum, row_maximum)
            rows.append(
                {
                    "log10_forward_rate_per_second": point["log10_forward_rate_per_second"],
                    "log10_back_recombination_rate_per_second": point[
                        "log10_back_recombination_rate_per_second"
                    ],
                    "maximum_absolute_fractional_response_error": row_maximum,
                    "errors_by_field": field_errors.tolist(),
                }
            )
        return maximum, rows

    selection_results: list[dict[str, object]] = []
    interpolators: dict[str, RBFInterpolator] = {}
    for identity, kernel, degree, neighbors in candidates:
        interpolator = RBFInterpolator(
            coordinates,
            values,
            kernel=kernel,
            degree=degree,
            neighbors=neighbors,
            smoothing=0.0,
        )
        interpolators[identity] = interpolator
        maximum, rows = errors(interpolator, selection)
        selection_results.append(
            {
                "identity": identity,
                "kernel": kernel,
                "degree": degree,
                "neighbors": neighbors,
                "maximum_selection_error": maximum,
                "selection_rows": rows,
            }
        )
    chosen = min(
        selection_results,
        key=lambda item: cast(float, item["maximum_selection_error"]),
    )
    chosen_identity = cast(str, chosen["identity"])
    certification_maximum, certification_rows = errors(
        interpolators[chosen_identity], certification
    )
    threshold = cast(float, base["certification_threshold"])
    certified = certification_maximum <= threshold
    payload: dict[str, object] = {
        "schema_version": "paircraft-xu2021-adaptive-surrogate-v1",
        "claim_boundary": _CLAIM_BOUNDARY,
        "base_surrogate_result_sha256": base_digest,
        "base_surrogate_verdict": base["verdict"],
        "fields_tesla": list(fields),
        "specification": asdict(specification),
        "refinement_points": list(refinement),
        "selection_results": selection_results,
        "chosen_interpolator": chosen,
        "certification_rows": certification_rows,
        "maximum_certification_error": certification_maximum,
        "certification_threshold": threshold,
        "certified_for_recovery": certified,
        "verdict": "certified" if certified else "refused_interpolation_error_exceeds_threshold",
    }
    digest = canonical_sha256(payload)
    report = {**payload, "result_sha256": digest}
    destination = output_root / f"xu2021-adaptive-surrogate-{digest}.json"
    if destination.exists():
        if read_regular(destination, "Xu adaptive surrogate report") != canonical_json_bytes(
            report
        ):
            raise ValueError("existing adaptive surrogate report contradicts its content identity")
    else:
        publish_canonical_json_once(destination, report)
    return report
