"""Authenticated ingestion of the Xu et al. 2021 Figure 2 source workbook."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile

from paircraft.experiments.published import (
    PublishedArtifact,
    PublishedObservable,
    PublishedSeries,
    ReuseRightsStatus,
)

_MAIN_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PACKAGE_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"
_EXPECTED_FIGURE_2_SHA256 = "61fd63ece3fab0034b08b8b125fa0164f76ed7106c08b91beb158980ce2850f3"
_EXPECTED_FIGURE_4_SHA256 = "02218c0c3ec9cdcfc6de4cd395bfb5a44f1fd23cd64901752670f109ac616788"
_EXPECTED_SUPPLEMENT_SHA256 = "d03035856d4e036bebe693232936bdc83d4bb218e475f414156ca9678734257f"
_EXPECTED_AUTHOR_MANUSCRIPT_SHA256 = (
    "2e87473db0ef314ae4382e14da03e767a3f6cd2b21bb26a328d847bcc7793d4e"
)
_MAX_ARCHIVE_BYTES = 16 * 1024 * 1024
_MAX_MEMBER_BYTES = 16 * 1024 * 1024
_MAX_TOTAL_UNCOMPRESSED_BYTES = 64 * 1024 * 1024

XU2021_FIGURE_2_ARTIFACT = PublishedArtifact(
    source_id="xu-2021-nature-figure-2-source-data",
    source_url="https://www.nature.com/articles/s41586-021-03618-9",
    exact_location="41586_2021_3618_MOESM4_ESM.xlsx",
    sha256=_EXPECTED_FIGURE_2_SHA256,
    citation="Xu et al., Nature 594, 535-540 (2021), doi:10.1038/s41586-021-03618-9",
    rights_status=ReuseRightsStatus.UNRESOLVED,
)

XU2021_FIGURE_4_ARTIFACT = PublishedArtifact(
    source_id="xu-2021-nature-figure-4-source-data",
    source_url="https://www.nature.com/articles/s41586-021-03618-9",
    exact_location="41586_2021_3618_MOESM6_ESM.xlsx",
    sha256=_EXPECTED_FIGURE_4_SHA256,
    citation="Xu et al., Nature 594, 535-540 (2021), doi:10.1038/s41586-021-03618-9",
    rights_status=ReuseRightsStatus.UNRESOLVED,
)

XU2021_SUPPLEMENT_ARTIFACT = PublishedArtifact(
    source_id="xu-2021-nature-supplementary-information",
    source_url="https://www.nature.com/articles/s41586-021-03618-9",
    exact_location="41586_2021_3618_MOESM1_ESM.pdf",
    sha256=_EXPECTED_SUPPLEMENT_SHA256,
    citation="Xu et al., Nature 594, 535-540 (2021), supplementary information",
    rights_status=ReuseRightsStatus.UNRESOLVED,
)

XU2021_AUTHOR_MANUSCRIPT_ARTIFACT = PublishedArtifact(
    source_id="xu-2021-author-accepted-manuscript",
    source_url="https://ora.ox.ac.uk/objects/uuid:c1bedca7-c96d-414a-94a2-c9a14aab18fa",
    exact_location="Xu_et_al_2021_author_manuscript.pdf",
    sha256=_EXPECTED_AUTHOR_MANUSCRIPT_SHA256,
    citation="Xu et al., Nature 594, 535-540 (2021), author accepted manuscript",
    rights_status=ReuseRightsStatus.UNRESOLVED,
)


@dataclass(frozen=True, slots=True)
class Xu2021Figure4Point:
    """One deposited log-rate coordinate and absolute forward-yield field effect."""

    log10_forward_rate_per_second: float
    log10_back_recombination_rate_per_second: float
    absolute_forward_yield_effect: float


@dataclass(frozen=True, slots=True)
class Xu2021Figure4Surface:
    """One complete deposited 51 by 51 Figure 4 simulation surface."""

    surface_id: str
    field_tesla: float
    source_sheet: str
    points: tuple[Xu2021Figure4Point, ...]
    artifact: PublishedArtifact
    claim_boundary: str = (
        "Deposited simulation source data, not measurement, experimental calibration, parameter "
        "uncertainty, or evidence that the supplied author code reproduces every value."
    )

    def __post_init__(self) -> None:
        if self.surface_id not in {"xu2021-figure4b-30mT", "xu2021-figure4c-50uT"}:
            raise ValueError("Xu Figure 4 surface ID is unsupported")
        if self.field_tesla not in {0.03, 50e-6}:
            raise ValueError("Xu Figure 4 surface field is unsupported")
        if len(self.points) != 2601:
            raise ValueError("Xu Figure 4 surface requires the complete 51 by 51 grid")
        coordinates = {
            (
                point.log10_forward_rate_per_second,
                point.log10_back_recombination_rate_per_second,
            )
            for point in self.points
        }
        expected_axis = tuple(round(4.0 + 0.1 * index, 10) for index in range(51))
        expected = {(forward, back) for forward in expected_axis for back in expected_axis}
        if coordinates != expected:
            raise ValueError("Xu Figure 4 surface does not contain the exact declared rate grid")
        if any(not isfinite(point.absolute_forward_yield_effect) for point in self.points):
            raise ValueError("Xu Figure 4 effects must be finite")

    @property
    def datum_sha256(self) -> str:
        """Return the canonical identity of the complete deposited surface."""

        payload = json.dumps(
            asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        return sha256(payload).hexdigest()

    def point(self, log10_forward: float, log10_back: float) -> Xu2021Figure4Point:
        """Return the unique exact grid point at a declared log-rate coordinate."""

        matches = tuple(
            point
            for point in self.points
            if point.log10_forward_rate_per_second == log10_forward
            and point.log10_back_recombination_rate_per_second == log10_back
        )
        if len(matches) != 1:
            raise ValueError("requested Xu Figure 4 coordinate is not one exact grid point")
        return matches[0]


@dataclass(frozen=True, slots=True)
class _Cell:
    reference: str
    value: str


def _column(reference: str) -> str:
    return "".join(character for character in reference if character.isalpha())


def _safe_xml(payload: bytes, label: str) -> ElementTree.Element:
    if b"<!DOCTYPE" in payload.upper() or b"<!ENTITY" in payload.upper():
        raise ValueError(f"{label} contains a forbidden XML declaration")
    try:
        return ElementTree.fromstring(payload)
    except ElementTree.ParseError as error:
        raise ValueError(f"{label} is not valid XML") from error


def _archive_members(path: Path, expected_sha256: str) -> dict[str, bytes]:
    raw = path.read_bytes()
    if len(raw) > _MAX_ARCHIVE_BYTES:
        raise ValueError("Xu Figure 2 workbook exceeds the declared archive-size limit")
    if sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Xu Figure 2 workbook hash does not match the authenticated artifact")
    try:
        with ZipFile(path) as archive:
            infos = archive.infolist()
            if len(infos) > 128:
                raise ValueError("Xu Figure 2 workbook contains too many archive members")
            total = 0
            members: dict[str, bytes] = {}
            for info in infos:
                member = PurePosixPath(info.filename)
                if member.is_absolute() or ".." in member.parts:
                    raise ValueError("Xu Figure 2 workbook contains an unsafe member path")
                if info.file_size > _MAX_MEMBER_BYTES:
                    raise ValueError("Xu Figure 2 workbook member exceeds the size limit")
                total += info.file_size
                if total > _MAX_TOTAL_UNCOMPRESSED_BYTES:
                    raise ValueError("Xu Figure 2 workbook exceeds the uncompressed-size limit")
                members[info.filename] = archive.read(info)
    except BadZipFile as error:
        raise ValueError("Xu Figure 2 workbook is not a valid XLSX archive") from error
    return members


def _workbook_rows(path: Path, expected_sha256: str) -> dict[str, tuple[tuple[_Cell, ...], ...]]:
    members = _archive_members(path, expected_sha256)
    workbook = _safe_xml(members["xl/workbook.xml"], "workbook metadata")
    relationships = _safe_xml(members["xl/_rels/workbook.xml.rels"], "workbook relationships")
    targets = {
        relationship.attrib["Id"]: relationship.attrib["Target"].lstrip("/")
        for relationship in relationships.findall(f"{{{_PACKAGE_REL_NS}}}Relationship")
    }
    shared: list[str] = []
    if "xl/sharedStrings.xml" in members:
        strings = _safe_xml(members["xl/sharedStrings.xml"], "shared strings")
        shared = [
            "".join(node.text or "" for node in item.iter(f"{{{_MAIN_NS}}}t")) for item in strings
        ]
    result: dict[str, tuple[tuple[_Cell, ...], ...]] = {}
    sheets = workbook.find(f"{{{_MAIN_NS}}}sheets")
    if sheets is None:
        raise ValueError("Xu Figure 2 workbook has no sheets")
    for sheet in sheets:
        name = sheet.attrib["name"]
        target = targets[sheet.attrib[f"{{{_REL_NS}}}id"]]
        member_name = target if target.startswith("xl/") else f"xl/{target}"
        if not member_name.startswith("xl/worksheets/") or member_name not in members:
            raise ValueError("Xu Figure 2 workbook has an unexpected sheet relationship")
        root = _safe_xml(members[member_name], f"worksheet {name}")
        rows: list[tuple[_Cell, ...]] = []
        for row in root.findall(f".//{{{_MAIN_NS}}}sheetData/{{{_MAIN_NS}}}row"):
            cells: list[_Cell] = []
            for cell in row.findall(f"{{{_MAIN_NS}}}c"):
                value = cell.find(f"{{{_MAIN_NS}}}v")
                if cell.find(f"{{{_MAIN_NS}}}f") is not None and value is None:
                    raise ValueError("Xu Figure 2 formula cell lacks a deposited cached value")
                text = "" if value is None or value.text is None else value.text
                if cell.attrib.get("t") == "s":
                    text = shared[int(text)]
                cells.append(_Cell(cell.attrib["r"], text))
            rows.append(tuple(cells))
        result[name] = tuple(rows)
    return result


def _pair_series(
    rows: tuple[tuple[_Cell, ...], ...],
    x_column: str,
    y_column: str,
) -> tuple[str, tuple[float, ...], tuple[float, ...]]:
    header_by_column = {_column(cell.reference): cell.value for cell in rows[0]}
    header = header_by_column.get(x_column, "").strip()
    if not header:
        raise ValueError(f"Xu Figure 2 source lacks header for column {x_column}")
    x_values: list[float] = []
    y_values: list[float] = []
    for row in rows[1:]:
        by_column = {_column(cell.reference): cell.value for cell in row}
        if x_column not in by_column or y_column not in by_column:
            continue
        x_values.append(float(by_column[x_column]))
        y_values.append(float(by_column[y_column]))
    return header, tuple(x_values), tuple(y_values)


def load_xu2021_figure_2(
    path: Path,
    artifact: PublishedArtifact = XU2021_FIGURE_2_ARTIFACT,
    supporting_artifacts: tuple[PublishedArtifact, ...] = (
        XU2021_SUPPLEMENT_ARTIFACT,
        XU2021_AUTHOR_MANUSCRIPT_ARTIFACT,
    ),
) -> tuple[PublishedSeries, ...]:
    """Load every paired series in the authenticated Figure 2 source workbook.

    The workbook supplies values but does not encode ordinate units, replicate hierarchy, or raw
    acquisition records. Those facts remain absent rather than being inferred from the article.
    """

    sheets = _workbook_rows(path, artifact.sha256)
    expected = {"Fig2ab", "Fig2c", "Fig2d"}
    if set(sheets) != expected:
        raise ValueError("Xu Figure 2 workbook sheet set does not match the authenticated layout")
    series: list[PublishedSeries] = []
    for sheet_name, pairs, observable, x_name, x_scale, signal_scale in (
        (
            "Fig2ab",
            (("A", "B"), ("D", "E"), ("G", "H"), ("J", "K")),
            PublishedObservable.FIELD_RESPONSE,
            "magnetic_flux_density",
            1e-3,
            1.0,
        ),
        (
            "Fig2c",
            (("A", "B"), ("D", "E"), ("G", "H"), ("J", "K")),
            PublishedObservable.TRANSIENT_SPECTRUM,
            "wavelength",
            1e-9,
            1.0,
        ),
        (
            "Fig2d",
            (("A", "B"), ("D", "E"), ("G", "H")),
            PublishedObservable.TIME_RESOLVED_FIELD_RESPONSE,
            "pump_probe_delay",
            1e-6,
            1e-5,
        ),
    ):
        for x_column, y_column in pairs:
            header, x_values, signal = _pair_series(sheets[sheet_name], x_column, y_column)
            system = header.split()[0]
            construct = "WDF" if "WDF" in header else "WT" if "WT" in header else "unspecified"
            if sheet_name == "Fig2d":
                construct = "publication-labelled WT"
            conditions: tuple[tuple[str, str], ...] = tuple(
                item
                for item in (
                    ("source_header", header),
                    ("pH", "7" if "pH7" in header else "8" if "pH8" in header else "unreported"),
                )
                if item[1] != "unreported"
            )
            if sheet_name == "Fig2ab":
                conditions += (
                    ("measurement_method", "cavity ring-down spectroscopy"),
                    (
                        "observable_definition",
                        "[photo-induced absorbance at B minus photo-induced absorbance at 0 T] "
                        "divided by photo-induced absorbance at 0 T",
                    ),
                    ("probe_wavelength", "530 nm"),
                    ("pump_wavelength", "450 nm"),
                    ("pump_pulse_energy", "0.3 mJ"),
                    ("pump_repetition_rate", "1 Hz"),
                    ("pump_probe_delay", "2 microseconds"),
                    ("sample_volume", "200 microlitres"),
                    ("protein_concentration", "60-70 micromolar"),
                    ("buffer", "10 mM Tris; 250 mM NaCl; 20% v/v glycerol"),
                    (
                        "oxidant",
                        "5 mM potassium ferricyanide; source formula is internally inconsistent",
                    ),
                    ("temperature", "278 K"),
                    ("sample_flow", "not flowed"),
                    ("field_status", "reported applied magnetic flux density; uncertainty absent"),
                )
                if system == "ErCry4" and dict(conditions).get("pH") == "8":
                    conditions += (
                        ("within_sample_measurements", "20"),
                        (
                            "independent_preparation_check",
                            "one additional preparation described as comparable; numeric curve "
                            "and preparation identity not deposited",
                        ),
                    )
                if system == "ErCry4":
                    conditions += (
                        (
                            "construct_sequence_status",
                            "Source-labelled ErCry4 construct; exact erroneous terminal sequence "
                            "is unresolved between AARTTD and AARTTE; not corrected-sequence data.",
                        ),
                    )
            elif sheet_name == "Fig2c":
                conditions += (
                    ("measurement_method", "broadband cavity-enhanced absorption spectroscopy"),
                    ("applied_magnetic_flux_density", "30 mT"),
                    ("illumination", "continuous"),
                )
            else:
                conditions += (
                    ("measurement_method", "cavity ring-down spectroscopy"),
                    (
                        "observable_definition",
                        "photo-induced per-pass absorbance at 30 mT minus photo-induced per-pass "
                        "absorbance at 0 T",
                    ),
                    ("applied_magnetic_flux_density", "30 mT"),
                    ("reference_magnetic_flux_density", "0 T reported"),
                    ("probe_wavelength", "530 nm"),
                    ("pump_wavelength", "450 nm"),
                    ("pump_pulse_energy", "0.3 mJ"),
                    ("pump_repetition_rate", "1 Hz"),
                    ("pH", "8"),
                    ("sample_volume", "200 microlitres"),
                    ("protein_concentration", "60-70 micromolar"),
                    ("buffer", "10 mM Tris; 250 mM NaCl; 20% v/v glycerol"),
                    (
                        "oxidant",
                        "5 mM potassium ferricyanide; source formula is internally inconsistent",
                    ),
                    ("temperature", "278 K"),
                    (
                        "quantitative_admissibility",
                        "outcome-exposed processed mean only; likelihood unavailable from deposit",
                    ),
                    (
                        "construct_sequence_status",
                        "publication-labelled wild type; exact series-level sequence unresolved",
                    ),
                )
                measurement_counts = {
                    "ErCry4": "176 +/- 12",
                    "GgCry4": "48 +/- 13",
                    "ClCry4": "146 +/- 2",
                }
                conditions += (
                    ("within_sample_measurements_per_point", measurement_counts[system]),
                )
                if system == "ErCry4":
                    conditions += (
                        (
                            "independent_preparation_check",
                            "four independently produced samples described as comparable; "
                            "separate results and identities not deposited",
                        ),
                    )
            limitations = [
                "Processed figure-input values, not raw instrument acquisitions.",
                "Independent preparation and replicate identities are not encoded per row.",
                "The workbook contains no uncertainty columns despite the article describing "
                "means and standard errors.",
                "Deposited cached cell values are read; spreadsheet formulas are not evaluated.",
                "Commercial computational reuse rights have not been authenticated.",
            ]
            if sheet_name == "Fig2c":
                limitations.insert(
                    1,
                    "The source-figure ordinate meaning and unit are not encoded in the workbook "
                    "and remain unset.",
                )
            if sheet_name == "Fig2d":
                limitations.extend(
                    (
                        "Workbook values are displayed 10^5 absorbance units and are converted "
                        "to dimensionless per-pass absorbance using the source-panel scale.",
                        "The article prose and caption conflict over one early non-robin point; "
                        "Paircraft preserves workbook labels and does not reinterpret that point.",
                    )
                )
            series.append(
                PublishedSeries(
                    series_id=f"xu2021-{sheet_name.lower()}-{x_column.lower()}{y_column.lower()}",
                    system=system,
                    construct=construct,
                    observable=observable,
                    x_name=x_name,
                    x_unit=(
                        "tesla"
                        if observable is PublishedObservable.FIELD_RESPONSE
                        else "second"
                        if observable is PublishedObservable.TIME_RESOLVED_FIELD_RESPONSE
                        else "metre"
                    ),
                    x_values_si=tuple(value * x_scale for value in x_values),
                    signal_name=(
                        "fractional_magnetic_field_effect_on_530_nm_radical_absorbance"
                        if sheet_name == "Fig2ab"
                        else "field_induced_per_pass_absorbance_difference"
                        if sheet_name == "Fig2d"
                        else "source_figure_ordinate"
                    ),
                    signal_unit="1" if sheet_name in {"Fig2ab", "Fig2d"} else None,
                    signal_values=tuple(value * signal_scale for value in signal),
                    source_sheet=sheet_name,
                    source_columns=f"{x_column}:{y_column}",
                    artifact=artifact,
                    supporting_artifacts=supporting_artifacts,
                    conditions=conditions,
                    limitations=tuple(limitations),
                )
            )
    return tuple(series)


def load_xu2021_figure_4(
    path: Path,
    artifact: PublishedArtifact = XU2021_FIGURE_4_ARTIFACT,
) -> tuple[Xu2021Figure4Surface, Xu2021Figure4Surface]:
    """Load both complete authenticated Figure 4 simulation surfaces."""

    sheets = _workbook_rows(path, artifact.sha256)
    if set(sheets) != {"Fig4b", "Fig4c"}:
        raise ValueError("Xu Figure 4 workbook sheet set does not match the authenticated layout")
    surfaces: list[Xu2021Figure4Surface] = []
    for sheet, surface_id, field in (
        ("Fig4b", "xu2021-figure4b-30mT", 0.03),
        ("Fig4c", "xu2021-figure4c-50uT", 50e-6),
    ):
        points: list[Xu2021Figure4Point] = []
        for row in sheets[sheet]:
            values = {_column(cell.reference): cell.value for cell in row}
            if set(values) != {"A", "B", "C"}:
                raise ValueError("Xu Figure 4 row must contain exactly columns A, B, and C")
            points.append(
                Xu2021Figure4Point(
                    log10_forward_rate_per_second=round(float(values["A"]), 10),
                    log10_back_recombination_rate_per_second=round(float(values["B"]), 10),
                    absolute_forward_yield_effect=float(values["C"]),
                )
            )
        surfaces.append(
            Xu2021Figure4Surface(
                surface_id=surface_id,
                field_tesla=field,
                source_sheet=sheet,
                points=tuple(points),
                artifact=artifact,
            )
        )
    return surfaces[0], surfaces[1]
