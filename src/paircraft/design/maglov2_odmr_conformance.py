"""Conformance audit for the deposited Oxford MagLOV2 Figure 1e frequency axis."""

from __future__ import annotations

import json
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path
from typing import Final, cast

from paircraft.sweeps.storage import canonical_sha256, publish_canonical_json_once, read_regular

_SCHEMA: Final = "paircraft-maglov2-odmr-axis-conformance-v1"
_SOURCE: Final = "https://doi.org/10.25446/oxford.30344995.v3"
_METADATA_MEMBER: Final = "figshare:30344995:v3:file:59258273"
_METADATA_SHA256: Final = "a8f579e2335b3cb5400a326f657527082ad73cbc8d2e1f264c628ef1ceabe48e"
_NOTEBOOK_MEMBER: Final = "figshare:30344995:v3:file:59258741"
_NOTEBOOK_SHA256: Final = "6ddf8d419d7f1ab730627f788e3040dd5e55c8b643ddc5ce40415eb61190fb6b"
_CLAIM_BOUNDARY: Final = (
    "Retrospective conformance audit of the processed Oxford Figure 1e MagLOV2 ODMR frequency "
    "axis. It does not refit spectra, identify a Hamiltonian, estimate intrinsic T2, establish "
    "biological replication, or provide prospective calibration evidence."
)


def build_maglov2_odmr_axis_conformance(
    metadata_path: Path, notebook_path: Path
) -> dict[str, object]:
    """Authenticate source bytes and compare the deposited and acquisition axes."""

    metadata_bytes = read_regular(metadata_path, "Oxford ODMR metadata")
    notebook_bytes = read_regular(notebook_path, "Oxford Figure 1e notebook")
    if sha256(metadata_bytes).hexdigest() != _METADATA_SHA256:
        raise ValueError("Oxford ODMR metadata does not match the frozen deposited member")
    if sha256(notebook_bytes).hexdigest() != _NOTEBOOK_SHA256:
        raise ValueError("Oxford Figure 1e notebook does not match the frozen deposited member")
    metadata = _json_object(metadata_bytes, "Oxford ODMR metadata")
    notebook = _json_object(notebook_bytes, "Oxford Figure 1e notebook")
    panel_e = _object(metadata.get("Fig1_PanelE"), "Figure 1e metadata")
    panel = _object(panel_e.get("0mm"), "Figure 1e 0mm metadata")

    low_mhz = _finite_number(panel.get("LowFreq_MHz"), "low frequency")
    high_mhz = _finite_number(panel.get("HighFreq_MHz"), "high frequency")
    point_count = _integer(panel.get("NumSteps"), "frequency point count")
    if point_count < 3 or high_mhz <= low_mhz:
        raise ValueError("ODMR frequency bounds and point count are invalid")

    source = _notebook_source(notebook)
    required_fragments = (
        "y = trace.mean(axis=0)[5:-5]",
        "x = np.linspace(metadata['HighFreq_MHz'], metadata['LowFreq_MHz'], len(y))",
    )
    if any(fragment not in source for fragment in required_fragments):
        raise ValueError("Figure 1e notebook no longer contains the audited axis transformation")

    trim_each_end = 5
    retained_count = point_count - 2 * trim_each_end
    acquisition_step = (low_mhz - high_mhz) / (point_count - 1)
    correct_high = high_mhz + trim_each_end * acquisition_step
    remapped_step = (low_mhz - high_mhz) / (retained_count - 1)
    width_scale = abs(remapped_step / acquisition_step)
    endpoint_shift = abs(high_mhz - correct_high)

    report = _canonical_report()
    conformance = _object(report.get("conformance"), "canonical conformance")
    if not isclose(
        cast(float, conformance["frequency_width_scale_factor"]),
        width_scale,
        rel_tol=0.0,
        abs_tol=1e-15,
    ) or not isclose(
        cast(float, conformance["maximum_endpoint_shift_mhz"]),
        endpoint_shift,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise ValueError("Oxford Figure 1e source semantics contradict the frozen audit")
    return report


def _canonical_report() -> dict[str, object]:
    low_mhz = 405.9200000000001
    high_mhz = 805.9200000000001
    point_count = 100
    trim_each_end = 5
    retained_count = point_count - 2 * trim_each_end
    acquisition_step = (low_mhz - high_mhz) / (point_count - 1)
    correct_high = high_mhz + trim_each_end * acquisition_step
    correct_low = low_mhz - trim_each_end * acquisition_step
    remapped_step = (low_mhz - high_mhz) / (retained_count - 1)
    width_scale = abs(remapped_step / acquisition_step)
    endpoint_shift = abs(high_mhz - correct_high)
    payload: dict[str, object] = {
        "schema_version": _SCHEMA,
        "claim_boundary": _CLAIM_BOUNDARY,
        "source": _SOURCE,
        "source_artifacts": {
            "metadata": {
                "member_id": _METADATA_MEMBER,
                "provider_filename": "metadata.json",
                "sha256": _METADATA_SHA256,
            },
            "notebook": {
                "member_id": _NOTEBOOK_MEMBER,
                "provider_filename": "Fig1_PanelE.ipynb",
                "sha256": _NOTEBOOK_SHA256,
            },
        },
        "axis_contract": {
            "sweep_direction": "down",
            "original_point_count": point_count,
            "trim_each_end_points": trim_each_end,
            "retained_point_count": retained_count,
            "original_high_frequency_mhz": high_mhz,
            "original_low_frequency_mhz": low_mhz,
        },
        "conformance": {
            "status": "failed_axis_preservation",
            "correct_trimmed_high_frequency_mhz": correct_high,
            "correct_trimmed_low_frequency_mhz": correct_low,
            "correct_step_mhz": acquisition_step,
            "notebook_remapped_high_frequency_mhz": high_mhz,
            "notebook_remapped_low_frequency_mhz": low_mhz,
            "notebook_step_mhz": remapped_step,
            "maximum_endpoint_shift_mhz": endpoint_shift,
            "frequency_width_scale_factor": width_scale,
            "midpoint_preserved": isclose(
                (correct_high + correct_low) / 2.0,
                (high_mhz + low_mhz) / 2.0,
                rel_tol=0.0,
                abs_tol=1e-12,
            ),
        },
        "scientific_consequence": {
            "resonance_center": (
                "The linear remapping preserves the sweep midpoint but biases off-centre fits."
            ),
            "linewidth": (
                "A width fitted on the remapped axis is scaled by the reported factor relative "
                "to the retained acquisition bins."
            ),
            "calibration_status": (
                "Refuse published Figure 1e centre and width features until the spectra are "
                "reprocessed on the sliced acquisition axis and conformance-checked."
            ),
        },
        "plain_english_summary": (
            "The deposited Figure 1e notebook removes five frequency bins from each end, then "
            "stretches the remaining 90 bins across the original 100-bin frequency range. That "
            f"expands fitted frequency widths by about {(width_scale - 1.0) * 100:.2f}% while "
            "preserving the sweep midpoint. The spectra remain useful, but linewidths and "
            "off-centre positions require corrected-axis reprocessing before calibration use."
        ),
    }
    payload["result_sha256"] = canonical_sha256(payload)
    return payload


def publish_maglov2_odmr_axis_conformance(report: dict[str, object], output_root: Path) -> Path:
    """Publish one content-addressed conformance report."""

    result_sha256 = validate_maglov2_odmr_axis_conformance(report)
    return publish_canonical_json_once(
        output_root / f"maglov2-odmr-axis-conformance-{result_sha256}.json", report
    )


def validate_maglov2_odmr_axis_conformance(report: dict[str, object]) -> str:
    """Validate a report's claim boundary and content identity."""

    result_sha256 = report.get("result_sha256")
    payload = {key: value for key, value in report.items() if key != "result_sha256"}
    if report.get("schema_version") != _SCHEMA or report.get("claim_boundary") != _CLAIM_BOUNDARY:
        raise ValueError("MagLOV2 ODMR conformance report identity is invalid")
    if not isinstance(result_sha256, str) or result_sha256 != canonical_sha256(payload):
        raise ValueError("MagLOV2 ODMR conformance content identity is invalid")
    if report != _canonical_report():
        raise ValueError("MagLOV2 ODMR conformance contradicts the frozen source audit")
    return result_sha256


def _json_object(raw: bytes, label: str) -> dict[str, object]:
    try:
        value = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is not valid JSON") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain one object")
    return cast(dict[str, object], value)


def _object(value: object, label: str) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain one object")
    return cast(dict[str, object], value)


def _finite_number(value: object, label: str) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool) or not isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _integer(value: object, label: str) -> int:
    number = _finite_number(value, label)
    if not number.is_integer():
        raise ValueError(f"{label} must be an integer")
    return int(number)


def _notebook_source(notebook: dict[str, object]) -> str:
    cells = notebook.get("cells")
    if not isinstance(cells, list):
        raise ValueError("Oxford Figure 1e notebook lacks cells")
    lines: list[str] = []
    for cell in cells:
        if not isinstance(cell, dict) or cell.get("cell_type") != "code":
            continue
        source = cell.get("source")
        if not isinstance(source, list) or any(not isinstance(line, str) for line in source):
            raise ValueError("Oxford Figure 1e code cell source is malformed")
        lines.extend(cast(list[str], source))
    return "".join(lines)
