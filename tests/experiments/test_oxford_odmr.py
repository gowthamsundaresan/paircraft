from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from paircraft.experiments import oxford_odmr
from paircraft.experiments.oxford_odmr import (
    OxfordOdmrSpec,
    load_oxford_odmr_acquisition,
    oxford_maglov2_odmr_specs,
)


def _spec(path: Path, *, rows: int = 2) -> OxfordOdmrSpec:
    return OxfordOdmrSpec(
        "figure_1e",
        0,
        0,
        1,
        "upload/Fig1_PanelE/0mm/ODMR_single_cell_data_0.npz",
        path.name,
        rows,
        sha256(path.read_bytes()).hexdigest(),
        0.0213,
    )


def _write_npz(
    path: Path,
    *,
    extra: bool = False,
    object_trace: bool = False,
    nonfinite_trace: bool = False,
    empty_mask: bool = False,
) -> None:
    trace = (
        np.asarray([[object()] * 100, [object()] * 100], dtype=object)
        if object_trace
        else np.arange(200, dtype=np.float32).reshape(2, 100) + 1.0
    )
    if nonfinite_trace:
        trace[0, 0] = np.nan
    mask = np.zeros((3200, 3200), dtype=np.bool_)
    if not empty_mask:
        mask[0, 0] = True
    if extra:
        np.savez_compressed(
            path,
            background=np.asarray(1.0, dtype=np.float32),
            mask=mask,
            time_traces=trace,
            unexpected=np.asarray([1.0], dtype=np.float32),
        )
    else:
        np.savez_compressed(
            path,
            background=np.asarray(1.0, dtype=np.float32),
            mask=mask,
            time_traces=trace,
        )


def test_frozen_source_map_keeps_panel_and_sweep_nesting() -> None:
    specs = oxford_maglov2_odmr_specs()

    assert len(specs) == 21
    assert sum(spec.panel == "figure_1d" for spec in specs) == 1
    panel_e = [spec for spec in specs if spec.panel == "figure_1e"]
    assert {(spec.position_millimetres, spec.technical_sweep_index) for spec in panel_e} == {
        (position, sweep) for position in (-2, -1, 0, 1, 2) for sweep in range(4)
    }
    assert {spec.metadata_b0_tesla for spec in panel_e} == {0.02164}
    assert {spec.notebook_b0_tesla for spec in panel_e} == {
        0.01925,
        0.02028,
        0.0213,
        0.02248,
        0.02375,
    }


def test_safe_loader_accepts_only_declared_numeric_members(tmp_path: Path) -> None:
    path = tmp_path / "spectrum.npz"
    _write_npz(path)

    acquisition = load_oxford_odmr_acquisition(path, _spec(path))

    assert acquisition.time_traces.shape == (2, 100)
    assert acquisition.union_mask_true_pixels == 1


def test_safe_loader_rejects_extra_and_object_members(tmp_path: Path) -> None:
    extra = tmp_path / "extra.npz"
    _write_npz(extra, extra=True)
    with pytest.raises(ValueError, match="missing, duplicated, or unexpected"):
        load_oxford_odmr_acquisition(extra, _spec(extra))

    object_payload = tmp_path / "object.npz"
    _write_npz(object_payload, object_trace=True)
    with pytest.raises(ValueError, match="headers contradict"):
        load_oxford_odmr_acquisition(object_payload, _spec(object_payload))


def test_safe_loader_authenticates_before_parsing(tmp_path: Path) -> None:
    path = tmp_path / "spectrum.npz"
    _write_npz(path)
    spec = _spec(path)
    path.write_bytes(path.read_bytes() + b"tampered")

    with pytest.raises(ValueError, match="sha256 contradicts"):
        load_oxford_odmr_acquisition(path, spec)


def test_safe_loader_rejects_nonfinite_trace_and_empty_mask(tmp_path: Path) -> None:
    nonfinite = tmp_path / "nonfinite.npz"
    _write_npz(nonfinite, nonfinite_trace=True)
    with pytest.raises(ValueError, match="non-finite"):
        load_oxford_odmr_acquisition(nonfinite, _spec(nonfinite))

    empty_mask = tmp_path / "empty-mask.npz"
    _write_npz(empty_mask, empty_mask=True)
    with pytest.raises(ValueError, match="supporting arrays contain invalid"):
        load_oxford_odmr_acquisition(empty_mask, _spec(empty_mask))


def test_spec_enforces_panel_specific_nesting_and_control_provenance() -> None:
    digest = "0" * 64
    with pytest.raises(ValueError, match="registered magnet position"):
        OxfordOdmrSpec("figure_1e", None, 0, 1, "x", "x", 2, digest, 0.02)
    with pytest.raises(ValueError, match="selected spectrum"):
        OxfordOdmrSpec("figure_1d", 0, None, 1, "x", "x", 2, digest, None)
    with pytest.raises(ValueError, match="metadata B0"):
        OxfordOdmrSpec("figure_1d", None, None, 1, "x", "x", 2, digest, None, 0.0)


def test_provider_record_requires_exact_license_member_and_path_inventory() -> None:
    specs = oxford_maglov2_odmr_specs()
    provider: dict[str, object] = {
        "license": {"name": "CC BY 4.0"},
        "folder_structure": {
            str(spec.figshare_file_id): str(Path(spec.provider_path).parent) for spec in specs
        },
        "files": [
            {"id": spec.figshare_file_id, "name": Path(spec.provider_path).name} for spec in specs
        ],
    }
    oxford_odmr._validate_provider_record(provider)

    provider["license"] = {"name": "unknown"}
    with pytest.raises(ValueError, match=r"authenticated CC BY 4\.0"):
        oxford_odmr._validate_provider_record(provider)
    provider["license"] = {"name": "CC BY 4.0"}
    provider["files"] = []
    with pytest.raises(ValueError, match="identity is missing"):
        oxford_odmr._validate_provider_record(provider)


def test_top_level_loader_authenticates_provider_and_preserves_all_acquisitions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    specs = oxford_maglov2_odmr_specs()
    provider = {
        "license": {"name": "CC BY 4.0"},
        "folder_structure": {
            str(spec.figshare_file_id): str(Path(spec.provider_path).parent) for spec in specs
        },
        "files": [
            {"id": spec.figshare_file_id, "name": Path(spec.provider_path).name} for spec in specs
        ],
    }
    provider_path = tmp_path / "provider.json"
    provider_path.write_text(json.dumps(provider))
    monkeypatch.setattr(
        oxford_odmr, "PROVIDER_RECORD_SHA256", sha256(provider_path.read_bytes()).hexdigest()
    )

    loaded_ids: list[int] = []

    def load_stub(path: Path, spec: OxfordOdmrSpec) -> object:
        assert path == tmp_path / spec.local_filename
        loaded_ids.append(spec.figshare_file_id)
        return spec

    monkeypatch.setattr(oxford_odmr, "load_oxford_odmr_acquisition", load_stub)
    acquisitions = oxford_odmr.load_oxford_maglov2_odmr(tmp_path, provider_path)
    assert cast(tuple[object, ...], acquisitions) == specs
    assert loaded_ids == [spec.figshare_file_id for spec in specs]

    provider_path.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="does not match the frozen source map"):
        oxford_odmr.load_oxford_maglov2_odmr(tmp_path, provider_path)


def test_provider_json_boundary_refuses_malformed_shapes() -> None:
    with pytest.raises(ValueError, match="not valid JSON"):
        oxford_odmr._json_object(b"{", "provider")
    with pytest.raises(ValueError, match="must contain one object"):
        oxford_odmr._json_object(b"[]", "provider")
    with pytest.raises(ValueError, match="must contain one object"):
        oxford_odmr._object([], "provider license")
    with pytest.raises(ValueError, match="file inventory"):
        oxford_odmr._validate_provider_record(
            {"license": {"name": "CC BY 4.0"}, "folder_structure": {}, "files": {}}
        )


def test_acquisition_contract_refuses_invalid_identity_and_supporting_values(
    tmp_path: Path,
) -> None:
    digest = "0" * 64
    with pytest.raises(ValueError, match="panel identity"):
        OxfordOdmrSpec("unknown", None, None, 1, "x", "x", 1, digest, None)
    with pytest.raises(ValueError, match="source identity"):
        OxfordOdmrSpec("figure_1d", None, None, 1, "x", "x", 0, digest, None)
    with pytest.raises(ValueError, match="distinct notebook B0"):
        OxfordOdmrSpec("figure_1e", 0, 0, 1, "x", "x", 1, digest, None)
    valid = OxfordOdmrSpec("figure_1d", None, None, 1, "x", "x", 1, digest, None)
    with pytest.raises(ValueError, match="registered source shape"):
        oxford_odmr.OxfordOdmrAcquisition(valid, np.ones((2, 100)), 1.0, 1)
    with pytest.raises(ValueError, match="supporting arrays"):
        oxford_odmr.OxfordOdmrAcquisition(valid, np.ones((1, 100)), 1.0, 0)

    malformed = tmp_path / "malformed.npz"
    malformed.write_bytes(b"not-a-zip")
    malformed_spec = OxfordOdmrSpec(
        "figure_1d",
        None,
        None,
        1,
        "x",
        malformed.name,
        1,
        sha256(malformed.read_bytes()).hexdigest(),
        None,
    )
    with pytest.raises(ValueError, match="not a valid NPZ archive"):
        load_oxford_odmr_acquisition(malformed, malformed_spec)
