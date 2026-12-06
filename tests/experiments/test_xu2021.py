"""Tests for authenticated processed-source workbook ingestion."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

from paircraft.experiments.published import PublishedArtifact, ReuseRightsStatus
from paircraft.experiments.xu2021 import load_xu2021_figure_2, load_xu2021_figure_4


def _sheet(headers: tuple[str, ...], string_indices: dict[str, int]) -> str:
    column_pairs = (("A", "B"), ("D", "E"), ("G", "H"), ("J", "K"))[: len(headers)]
    header_cells = "".join(
        f'<c r="{x}1" t="s"><v>{string_indices[header]}</v></c>'
        for (x, _), header in zip(column_pairs, headers, strict=True)
    )
    rows = [f'<row r="1">{header_cells}</row>']
    for row_number, x_value in ((2, 0.0), (3, 1.0)):
        cells = "".join(
            f'<c r="{x}{row_number}"><v>{x_value}</v></c>'
            f'<c r="{y}{row_number}"><v>{index + row_number / 10}</v></c>'
            for index, (x, y) in enumerate(column_pairs)
        )
        rows.append(f'<row r="{row_number}">{cells}</row>')
    return (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"<sheetData>{''.join(rows)}</sheetData></worksheet>"
    )


def xu_workbook(tmp_path: Path) -> tuple[Path, PublishedArtifact]:
    """Create a minimal deterministic workbook having the authenticated layout."""

    path = tmp_path / "figure2.xlsx"
    headers_by_sheet = {
        "Fig2ab": ("ErCry4 WT pH7", "ErCry4 WT pH8", "ErCry4 WDF pH7", "AtCry1 WT pH7"),
        "Fig2c": ("ErCry4 10.4 s", "ErCry4 0.78 s", "GgCry4", "ClCry4"),
        "Fig2d": ("ErCry4", "GgCry4", "ClCry4"),
    }
    strings = tuple(
        dict.fromkeys(value for values in headers_by_sheet.values() for value in values)
    )
    indices = {value: index for index, value in enumerate(strings)}
    workbook_sheets = "".join(
        f'<sheet name="{name}" sheetId="{index}" r:id="rId{index}"/>'
        for index, name in enumerate(headers_by_sheet, start=1)
    )
    relationships = "".join(
        "<Relationship "
        f'Id="rId{index}" Target="worksheets/sheet{index}.xml" '
        'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet"/>'
        for index in range(1, 4)
    )
    shared = "".join(f"<si><t>{value}</t></si>" for value in strings)
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            f"<sheets>{workbook_sheets}</sheets></workbook>",
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            f"{relationships}</Relationships>",
        )
        archive.writestr(
            "xl/sharedStrings.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            f"{shared}</sst>",
        )
        for index, (_name, headers) in enumerate(headers_by_sheet.items(), start=1):
            archive.writestr(f"xl/worksheets/sheet{index}.xml", _sheet(headers, indices))
    digest = sha256(path.read_bytes()).hexdigest()
    artifact = PublishedArtifact(
        source_id="test-source",
        source_url="https://example.test/source",
        exact_location="figure2.xlsx",
        sha256=digest,
        citation="Test fixture",
        rights_status=ReuseRightsStatus.UNRESOLVED,
    )
    return path, artifact


def test_load_xu_figure_2_preserves_series_and_unknown_ordinate_unit(tmp_path: Path) -> None:
    path, artifact = xu_workbook(tmp_path)
    series = load_xu2021_figure_2(path, artifact, ())
    assert len(series) == 11
    assert {item.source_sheet for item in series} == {"Fig2ab", "Fig2c", "Fig2d"}
    assert all(
        item.signal_unit == ("1" if item.source_sheet in {"Fig2ab", "Fig2d"} else None)
        for item in series
    )
    field = next(item for item in series if item.series_id == "xu2021-fig2ab-ab")
    assert field.x_values_si == (0.0, 0.001)
    assert dict(field.conditions) == {
        "source_header": "ErCry4 WT pH7",
        "pH": "7",
        "measurement_method": "cavity ring-down spectroscopy",
        "probe_wavelength": "530 nm",
        "pump_probe_delay": "2 microseconds",
        "construct_sequence_status": (
            "Source-labelled ErCry4 construct; exact erroneous terminal sequence is unresolved "
            "between AARTTD and AARTTE; not corrected-sequence data."
        ),
        "observable_definition": (
            "[photo-induced absorbance at B minus photo-induced absorbance at 0 T] divided by "
            "photo-induced absorbance at 0 T"
        ),
        "pump_wavelength": "450 nm",
        "pump_pulse_energy": "0.3 mJ",
        "pump_repetition_rate": "1 Hz",
        "sample_volume": "200 microlitres",
        "protein_concentration": "60-70 micromolar",
        "buffer": "10 mM Tris; 250 mM NaCl; 20% v/v glycerol",
        "oxidant": "5 mM potassium ferricyanide; source formula is internally inconsistent",
        "temperature": "278 K",
        "sample_flow": "not flowed",
        "field_status": "reported applied magnetic flux density; uncertainty absent",
    }
    assert field.signal_name == "fractional_magnetic_field_effect_on_530_nm_radical_absorbance"
    assert field.supporting_artifacts == ()
    assert len(field.datum_sha256) == 64
    delay = next(item for item in series if item.series_id == "xu2021-fig2d-ab")
    assert delay.observable.value == "time_resolved_field_response"
    assert delay.x_name == "pump_probe_delay"
    assert delay.x_unit == "second"
    assert delay.x_values_si == (0.0, 1e-6)
    assert delay.signal_name == "field_induced_per_pass_absorbance_difference"
    assert delay.signal_values == pytest.approx((2e-6, 3e-6))
    assert dict(delay.conditions)["pH"] == "8"
    assert dict(delay.conditions)["quantitative_admissibility"].startswith("outcome-exposed")


def test_load_xu_figure_2_rejects_wrong_artifact_hash(tmp_path: Path) -> None:
    path, artifact = xu_workbook(tmp_path)
    wrong = PublishedArtifact(
        source_id=artifact.source_id,
        source_url=artifact.source_url,
        exact_location=artifact.exact_location,
        sha256="0" * 64,
        citation=artifact.citation,
        rights_status=ReuseRightsStatus.UNRESOLVED,
    )
    with pytest.raises(ValueError, match="hash"):
        load_xu2021_figure_2(path, wrong, ())


def test_load_xu_figure_4_authenticates_complete_log_rate_surfaces(tmp_path: Path) -> None:
    path = tmp_path / "figure4.xlsx"
    rows = []
    row_number = 1
    for log_back_index in range(51):
        log_back = 4.0 + 0.1 * log_back_index
        for log_forward_index in range(51):
            log_forward = 4.0 + 0.1 * log_forward_index
            rows.append(
                f'<row r="{row_number}"><c r="A{row_number}"><v>{log_forward}</v></c>'
                f'<c r="B{row_number}"><v>{log_back}</v></c>'
                f'<c r="C{row_number}"><v>{-log_forward / 1000}</v></c></row>'
            )
            row_number += 1
    sheet = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        f"<sheetData>{''.join(rows)}</sheetData></worksheet>"
    )
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        archive.writestr(
            "xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<sheets><sheet name="Fig4b" sheetId="1" r:id="rId1"/>'
            '<sheet name="Fig4c" sheetId="2" r:id="rId2"/></sheets></workbook>',
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Target="worksheets/sheet1.xml" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet"/>'
            '<Relationship Id="rId2" Target="worksheets/sheet2.xml" '
            'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet"/>'
            "</Relationships>",
        )
        archive.writestr("xl/worksheets/sheet1.xml", sheet)
        archive.writestr("xl/worksheets/sheet2.xml", sheet)
    artifact = PublishedArtifact(
        source_id="test-figure4",
        source_url="https://example.test/figure4",
        exact_location="figure4.xlsx",
        sha256=sha256(path.read_bytes()).hexdigest(),
        citation="Test Figure 4 fixture",
        rights_status=ReuseRightsStatus.UNRESOLVED,
    )
    high, low = load_xu2021_figure_4(path, artifact)
    assert high.field_tesla == 0.03
    assert low.field_tesla == 50e-6
    assert high.point(7.0, 6.0).absolute_forward_yield_effect == -0.007
    assert len(high.datum_sha256) == 64
