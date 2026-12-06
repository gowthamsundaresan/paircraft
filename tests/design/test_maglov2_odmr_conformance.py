from __future__ import annotations

import json
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from typing import cast

import pytest

import paircraft.design.maglov2_odmr_conformance as conformance_module
from paircraft.design.maglov2_odmr_conformance import (
    build_maglov2_odmr_axis_conformance,
    publish_maglov2_odmr_axis_conformance,
    validate_maglov2_odmr_axis_conformance,
)
from paircraft.sweeps.storage import canonical_sha256


def _sources(root: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    metadata = root / "metadata.json"
    notebook = root / "Fig1_PanelE.ipynb"
    metadata.write_text(
        json.dumps(
            {
                "Fig1_PanelE": {
                    "0mm": {
                        "LowFreq_MHz": 405.92,
                        "HighFreq_MHz": 805.92,
                        "NumSteps": 100,
                    }
                }
            }
        )
    )
    notebook.write_text(
        json.dumps(
            {
                "cells": [
                    {
                        "cell_type": "code",
                        "source": [
                            "y = trace.mean(axis=0)[5:-5]\n",
                            "x = np.linspace(metadata['HighFreq_MHz'], "
                            "metadata['LowFreq_MHz'], len(y))\n",
                        ],
                    }
                ]
            }
        )
    )
    monkeypatch.setattr(
        conformance_module, "_METADATA_SHA256", sha256(metadata.read_bytes()).hexdigest()
    )
    monkeypatch.setattr(
        conformance_module, "_NOTEBOOK_SHA256", sha256(notebook.read_bytes()).hexdigest()
    )
    return metadata, notebook


def test_axis_audit_quantifies_deposited_remapping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    metadata, notebook = _sources(tmp_path, monkeypatch)
    report = build_maglov2_odmr_axis_conformance(metadata, notebook)
    conformance = cast(dict[str, object], report["conformance"])
    contract = cast(dict[str, object], report["axis_contract"])

    assert conformance["status"] == "failed_axis_preservation"
    assert contract["retained_point_count"] == 90
    assert cast(float, conformance["maximum_endpoint_shift_mhz"]) == pytest.approx(20.2020202020202)
    assert cast(float, conformance["frequency_width_scale_factor"]) == pytest.approx(99 / 89)
    assert conformance["midpoint_preserved"] is True


def test_axis_audit_refuses_changed_transformation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    metadata, notebook = _sources(tmp_path, monkeypatch)
    notebook.write_text(json.dumps({"cells": []}))
    monkeypatch.setattr(
        conformance_module, "_NOTEBOOK_SHA256", sha256(notebook.read_bytes()).hexdigest()
    )

    with pytest.raises(ValueError, match="no longer contains"):
        build_maglov2_odmr_axis_conformance(metadata, notebook)


def test_axis_audit_rejects_lookalike_source_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    metadata, notebook = _sources(tmp_path, monkeypatch)
    monkeypatch.setattr(conformance_module, "_METADATA_SHA256", "0" * 64)

    with pytest.raises(ValueError, match="frozen deposited member"):
        build_maglov2_odmr_axis_conformance(metadata, notebook)


def test_axis_report_is_content_addressed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    metadata, notebook = _sources(tmp_path, monkeypatch)
    report = build_maglov2_odmr_axis_conformance(metadata, notebook)
    path = publish_maglov2_odmr_axis_conformance(report, tmp_path / "outputs")

    assert path.name == f"maglov2-odmr-axis-conformance-{report['result_sha256']}.json"
    changed = deepcopy(report)
    cast(dict[str, object], changed["conformance"])["status"] = "passed"
    payload = {key: value for key, value in changed.items() if key != "result_sha256"}
    changed["result_sha256"] = canonical_sha256(payload)
    with pytest.raises(ValueError, match="frozen source audit"):
        validate_maglov2_odmr_axis_conformance(changed)
