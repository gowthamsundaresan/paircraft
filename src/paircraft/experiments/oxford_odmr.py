"""Authenticated, safe ingestion of Oxford v3 processed MagLOV2 ODMR spectra."""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from math import isfinite
from pathlib import Path
from typing import Final, cast
from zipfile import BadZipFile, ZipFile

import numpy as np
from numpy.lib import format as npy_format
from numpy.typing import NDArray

from paircraft.sweeps.storage import read_regular

FloatArray = NDArray[np.float64]
type NpyHeader = tuple[np.dtype[np.generic], tuple[int, ...], bool]

PROVIDER_RECORD_SHA256: Final = "6be769ae4c1e7455a1d000ea1098c0645f3f49061da0ca83dceb1b942ef75c80"
_EXPECTED_MEMBERS: Final = frozenset({"background.npy", "mask.npy", "time_traces.npy"})
_MAX_COMPRESSED_BYTES: Final = 32 * 1024 * 1024
_MAX_MEMBER_BYTES: Final = 48 * 1024 * 1024
_MAX_TOTAL_UNCOMPRESSED_BYTES: Final = 64 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class OxfordOdmrSpec:
    """Exact identity and nesting metadata for one processed ODMR acquisition."""

    panel: str
    position_millimetres: int | None
    technical_sweep_index: int | None
    figshare_file_id: int
    provider_path: str
    local_filename: str
    trace_rows: int
    sha256: str
    notebook_b0_tesla: float | None
    metadata_b0_tesla: float = 0.02164

    def __post_init__(self) -> None:
        if self.panel not in {"figure_1d", "figure_1e"}:
            raise ValueError("ODMR panel identity is unsupported")
        if self.trace_rows <= 0 or len(self.sha256) != 64:
            raise ValueError("ODMR source identity is invalid")
        if not isfinite(self.metadata_b0_tesla) or self.metadata_b0_tesla <= 0.0:
            raise ValueError("metadata B0 must be finite and positive")
        if self.panel == "figure_1e":
            if self.position_millimetres not in {-2, -1, 0, 1, 2}:
                raise ValueError("Figure 1e requires a registered magnet position")
            if self.technical_sweep_index not in {0, 1, 2, 3}:
                raise ValueError("Figure 1e requires one of four technical sweep indices")
            if self.notebook_b0_tesla is None or not isfinite(self.notebook_b0_tesla):
                raise ValueError("Figure 1e requires its distinct notebook B0 scalar")
        elif any(
            value is not None
            for value in (
                self.position_millimetres,
                self.technical_sweep_index,
                self.notebook_b0_tesla,
            )
        ):
            raise ValueError("Figure 1d is one selected spectrum without position/sweep identity")


@dataclass(frozen=True, slots=True)
class OxfordOdmrAcquisition:
    """One authenticated ROI-derived processed spectrum acquisition."""

    spec: OxfordOdmrSpec
    time_traces: FloatArray
    background_camera_count: float
    union_mask_true_pixels: int
    processing_level: str = "roi_derived_processed_spectra"
    independence_status: str = "cells_nested_technical_sweeps_not_biological_replicates"

    def __post_init__(self) -> None:
        if self.time_traces.shape != (self.spec.trace_rows, 100):
            raise ValueError("ODMR traces contradict the registered source shape")
        if not np.isfinite(self.time_traces).all():
            raise ValueError("ODMR traces must be finite")
        if not isfinite(self.background_camera_count) or self.union_mask_true_pixels <= 0:
            raise ValueError("ODMR supporting arrays contain invalid values")


_PANEL_E_ROWS: Final = (
    (-2, 0, 59258846, 199, "074bb67e39df633bff563f308c074734ea80087a430dc3723b107d3ca4d9c700"),
    (-2, 1, 59258795, 204, "ba8c1cfa3fe287f24c81908f949c4e3d2ed0c3218c5a591273e9583ebd0abc98"),
    (-2, 2, 59258828, 207, "3f308625ee82084bb58774903a789a0a7706d6f50a31f45c59fe34f139abc297"),
    (-2, 3, 59258849, 223, "85546b2d3aac0cd3516021c26805f24474064122581aaa8279cba266208eda34"),
    (-1, 0, 59258801, 216, "ad10dfb8adb4268cbd71ad8b97e85d92d83bb3748590443238b152fbd5dc6e90"),
    (-1, 1, 59258864, 188, "7bbafed9316731b423c946a8480bdf4c3948aaef3485a5e20ba639f89e1ed5ed"),
    (-1, 2, 59258834, 206, "06f1c3b06f7bf07aa25bc3576594f7170b537d373d5aa0e10a3cc1075e17c870"),
    (-1, 3, 59258843, 225, "72cfaf5b536fa1ef400ba0a0ef4c83f0cb0b28ffba72667221305b636675f8ed"),
    (0, 0, 59258825, 295, "74ebecabe06dbac9f29222f0312f58b6b1e9638761ed2166d4a566cfa4f3b6b5"),
    (0, 1, 59258861, 258, "e37d8e6304c46bc78033f6e5f1c705459c2aaf35266b3188ccba709e74ce628c"),
    (0, 2, 59258804, 238, "5b3bfade5e037702f17f7a266d81d689665491c72fe0127c6fd020fabfbad10e"),
    (0, 3, 59258831, 304, "76814428e543d0020a5b29c1804b1bd1cfc301723db4b0a502885d33a1f9e3b8"),
    (1, 0, 59258858, 298, "59c14fd5183f2fb544a70ee075f67c9a1582799d66071cef6565e44b3ec2081d"),
    (1, 1, 59258816, 305, "bac54feefc746b5fb41df1db46f96ad009fd4a16fbfa2d25294f86359180f5ae"),
    (1, 2, 59258852, 310, "e5078f539fa23f31867a69531b53f283aa28017afa87d63ee92edd2d23cb1997"),
    (1, 3, 59258879, 337, "4e64d515d4ff657105c316b56faea20e34373605fe41975b86f64363a79ae286"),
    (2, 0, 59258798, 340, "c2fdbcc92be1a45472f944d0a14d7af7a608cea64831e5590c3e20615e8b5bdb"),
    (2, 1, 59258807, 363, "ed09eff1870965b0d0740f5f02afd36a8750c91d0eb942dd8f9c618aabc65fda"),
    (2, 2, 59258819, 346, "f38553fec8f148dcd321c0d96f2ed741bb9ac22b4bbc280dba39a4ceaec17f43"),
    (2, 3, 59258810, 323, "1be0c2fc5368404ba93caca58b3f8c3d9457807079f8abc22099ad718d6fb151"),
)
_NOTEBOOK_B0_TESLA: Final = {-2: 0.01925, -1: 0.02028, 0: 0.02130, 1: 0.02248, 2: 0.02375}


def oxford_maglov2_odmr_specs() -> tuple[OxfordOdmrSpec, ...]:
    """Return the frozen Figure 1d/1e source map in deterministic order."""

    panel_d = OxfordOdmrSpec(
        "figure_1d",
        None,
        None,
        59258840,
        "upload/Fig1_PanelD/ODMR_single_cell_data_1.npz",
        "59258840_ODMR_single_cell_data_1.npz",
        284,
        "175e1ec20e4de1362e96acb227e076b07aa99036859f033d13f7058ee2a7abb4",
        None,
    )
    panel_e = tuple(
        OxfordOdmrSpec(
            "figure_1e",
            position,
            sweep,
            file_id,
            f"upload/Fig1_PanelE/{position}mm/ODMR_single_cell_data_{sweep}.npz",
            f"{file_id}_ODMR_single_cell_data_{sweep}.npz",
            rows,
            digest,
            _NOTEBOOK_B0_TESLA[position],
        )
        for position, sweep, file_id, rows, digest in _PANEL_E_ROWS
    )
    return (panel_d, *panel_e)


def load_oxford_maglov2_odmr(
    input_root: Path, provider_record_path: Path
) -> tuple[OxfordOdmrAcquisition, ...]:
    """Authenticate the provider map and safely load the 21 processed acquisitions."""

    provider_bytes = read_regular(provider_record_path, "Oxford v3 provider record")
    if sha256(provider_bytes).hexdigest() != PROVIDER_RECORD_SHA256:
        raise ValueError("Oxford v3 provider record does not match the frozen source map")
    provider = _json_object(provider_bytes, "Oxford v3 provider record")
    _validate_provider_record(provider)
    return tuple(
        load_oxford_odmr_acquisition(input_root / spec.local_filename, spec)
        for spec in oxford_maglov2_odmr_specs()
    )


def _validate_provider_record(provider: dict[str, object]) -> None:
    if _object(provider.get("license"), "provider license").get("name") != "CC BY 4.0":
        raise ValueError("Oxford v3 provider record lacks the authenticated CC BY 4.0 license")
    folders = _object(provider.get("folder_structure"), "provider folder structure")
    files = provider.get("files")
    if not isinstance(files, list):
        raise ValueError("Oxford v3 provider record lacks its file inventory")
    by_id = {
        cast(int, item["id"]): cast(dict[str, object], item)
        for item in files
        if isinstance(item, dict) and isinstance(item.get("id"), int)
    }
    for spec in oxford_maglov2_odmr_specs():
        item = by_id.get(spec.figshare_file_id)
        if item is None or item.get("name") != Path(spec.provider_path).name:
            raise ValueError("Oxford ODMR provider member identity is missing or contradictory")
        if folders.get(str(spec.figshare_file_id)) != str(Path(spec.provider_path).parent):
            raise ValueError("Oxford ODMR provider path contradicts the frozen source map")


def load_oxford_odmr_acquisition(path: Path, spec: OxfordOdmrSpec) -> OxfordOdmrAcquisition:
    """Preflight and load one exact numeric NPZ without deserializing objects."""

    raw = read_regular(path, f"Oxford ODMR acquisition {spec.figshare_file_id}")
    if sha256(raw).hexdigest() != spec.sha256:
        raise ValueError("Oxford ODMR acquisition sha256 contradicts the frozen source map")
    try:
        with ZipFile(BytesIO(raw)) as archive:
            members = archive.infolist()
            names = [item.filename for item in members]
            if len(names) != len(set(names)) or set(names) != _EXPECTED_MEMBERS:
                raise ValueError("Oxford ODMR NPZ members are missing, duplicated, or unexpected")
            if any(item.compress_size > _MAX_COMPRESSED_BYTES for item in members):
                raise ValueError("Oxford ODMR NPZ compressed member exceeds the safety ceiling")
            if (
                any(item.file_size > _MAX_MEMBER_BYTES for item in members)
                or sum(item.file_size for item in members) > _MAX_TOTAL_UNCOMPRESSED_BYTES
            ):
                raise ValueError("Oxford ODMR NPZ uncompressed size exceeds the safety ceiling")
            headers = {name: _npy_header(archive, name) for name in _EXPECTED_MEMBERS}
            _validate_headers(headers, spec)
            with archive.open("time_traces.npy") as member:
                traces = np.asarray(
                    npy_format.read_array(member, allow_pickle=False), dtype=np.float64
                )
            with archive.open("background.npy") as member:
                background = float(npy_format.read_array(member, allow_pickle=False))
            with archive.open("mask.npy") as member:
                mask = npy_format.read_array(member, allow_pickle=False)
    except BadZipFile as error:
        raise ValueError("Oxford ODMR acquisition is not a valid NPZ archive") from error
    if not np.isfinite(traces).all() or not np.isfinite(background):
        raise ValueError("Oxford ODMR acquisition contains non-finite values")
    return OxfordOdmrAcquisition(spec, traces, background, int(np.count_nonzero(mask)))


def _npy_header(archive: ZipFile, name: str) -> NpyHeader:
    with archive.open(name) as member:
        version = npy_format.read_magic(member)
        if version == (1, 0):
            shape, fortran, dtype = npy_format.read_array_header_1_0(member)
        elif version == (2, 0):
            shape, fortran, dtype = npy_format.read_array_header_2_0(member)
        else:
            raise ValueError("Oxford ODMR NPY member uses an unsupported format version")
    return dtype, shape, fortran


def _validate_headers(headers: dict[str, NpyHeader], spec: OxfordOdmrSpec) -> None:
    expected = {
        "background.npy": (np.dtype("<f4"), (), False),
        "mask.npy": (np.dtype("|b1"), (3200, 3200), False),
        "time_traces.npy": (np.dtype("<f4"), (spec.trace_rows, 100), False),
    }
    if headers != expected:
        raise ValueError("Oxford ODMR NPZ headers contradict the declared numeric schema")
    if any(dtype.hasobject or dtype.fields is not None for dtype, _, _ in headers.values()):
        raise ValueError("Oxford ODMR NPZ object or structured arrays are forbidden")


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
