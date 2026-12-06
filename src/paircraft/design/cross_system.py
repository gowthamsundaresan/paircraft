"""Cross-system evidence coverage without pretending every system has a fitted model."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

from paircraft.experiments.published import PublishedSeries
from paircraft.experiments.xu2021 import load_xu2021_figure_2
from paircraft.sweeps.storage import canonical_sha256, publish_canonical_json_once

_SCHEMA: Final = "paircraft-cross-system-evidence-audit-v1"
_CLAIM_BOUNDARY: Final = (
    "This is a source-coverage and model-readiness audit, not a pooled dataset, parameter fit, "
    "sample-size result, protein comparison, or evidence of predictive accuracy. Only AtCry1 "
    "and EcPL currently have authenticated Paircraft parameter sensitivities. Xu 2021 values "
    "are processed figure inputs with unresolved computational reuse rights and cannot supply a "
    "mutation-to-parameter Jacobian or independent-replicate likelihood."
)


@dataclass(frozen=True, slots=True)
class CandidateSystem:
    """Published system considered for the next calibrated-model reconstruction."""

    system: str
    source: str
    publication_url: str
    useful_observables: tuple[str, ...]
    paircraft_local_evidence: str
    recovery_readiness: str
    next_requirement: str


_CANDIDATES: Final = (
    CandidateSystem(
        system="ErCry4/GgCry4/ClCry4",
        source="Xu et al. 2021",
        publication_url="https://www.nature.com/articles/s41586-021-03618-9",
        useful_observables=(
            "magnetic-field response",
            "transient spectra",
            "time-resolved optical response",
            "EPR/ESEEM",
            "published simulation surfaces",
        ),
        paircraft_local_evidence=(
            "Authenticated Figure 2 workbook ingestion and source-conformant Figure 4 spin "
            "calculation implemented."
        ),
        recovery_readiness="spin-engine-ready; observation-and-kinetics-not-ready",
        next_requirement=(
            "Validate the yield-to-optical observation operator, add the time-domain reaction "
            "network, then calculate sensitivities for each observable under one shared "
            "parameterization and replicate-aware likelihood."
        ),
    ),
    CandidateSystem(
        system="DmCRY",
        source="Structure 2025 and prior transient-absorption work",
        publication_url="https://www.cell.com/structure/fulltext/S0969-2126(25)00307-7",
        useful_observables=(
            "magnetic-field response",
            "electron-transfer-chain mutants",
            "time-resolved spectroscopy",
            "HDX-MS conformational response",
            "molecular dynamics",
        ),
        paircraft_local_evidence="No authenticated numerical magnetic-response source ingested.",
        recovery_readiness="candidate; source acquisition required",
        next_requirement=(
            "Acquire an exact numerical field-response artifact or author data and authenticate "
            "its license, replicate structure, conditions, and processing level."
        ),
    ),
    CandidateSystem(
        system="GgCry4a variants",
        source="JACS 2025",
        publication_url="https://doi.org/10.1021/jacs.4c14037",
        useful_observables=(
            "radical-pair distance",
            "transient EPR",
            "transient absorption",
            "field-on/off optical response",
            "oxygen and temperature response",
        ),
        paircraft_local_evidence="No authenticated machine-readable numerical source ingested.",
        recovery_readiness="constraint-rich; extraction required",
        next_requirement=(
            "Obtain numerical source values with uncertainties and map distance and lifetime "
            "observables to the same model parameters as the field response."
        ),
    ),
    CandidateSystem(
        system="FMN-ascorbate",
        source="Kattnig et al. 2016",
        publication_url="https://ora.ox.ac.uk/objects/uuid:4db12c22-9ef0-49fa-9522-f725f5d10787",
        useful_observables=(
            "dense sub-millitesla field response",
            "concentration dependence",
            "pH dependence",
            "transient absorption",
        ),
        paircraft_local_evidence="Primary article and supplement retained only in workbench.",
        recovery_readiness="physics benchmark; solver-not-ready",
        next_requirement=(
            "Implement and validate a stochastic-diffusive/SLE model; the static Maeda model "
            "cannot represent diffusional encounter dynamics."
        ),
    ),
)


def _series_summary(series: tuple[PublishedSeries, ...]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[PublishedSeries]] = defaultdict(list)
    for item in series:
        grouped[(item.system, item.observable.value)].append(item)
    summaries: list[dict[str, object]] = []
    for (system, observable), items in sorted(grouped.items()):
        values = [value for item in items for value in item.x_values_si]
        summaries.append(
            {
                "system": system,
                "observable": observable,
                "series_count": len(items),
                "point_count": sum(len(item.x_values_si) for item in items),
                "x_unit": items[0].x_unit,
                "minimum_x_si": min(values),
                "maximum_x_si": max(values),
                "series_sha256": [item.datum_sha256 for item in items],
            }
        )
    return summaries


def build_cross_system_evidence_audit(xu_figure_2_workbook: Path) -> dict[str, object]:
    """Build a content-addressed audit of executable observations and missing model links."""

    series = load_xu2021_figure_2(xu_figure_2_workbook)
    payload: dict[str, object] = {
        "schema_version": _SCHEMA,
        "claim_boundary": _CLAIM_BOUNDARY,
        "authenticated_local_observations": _series_summary(series),
        "candidate_systems": [asdict(candidate) for candidate in _CANDIDATES],
        "current_answer": {
            "can_repeat_maeda_recovery_across_these_systems_now": False,
            "reason": (
                "Processed observations alone do not provide derivatives from shared physical "
                "parameters to each observable. A Bayesian posterior would be numerically "
                "computable but scientifically unidentified without that forward model and a "
                "replicate-aware likelihood."
            ),
            "next_executable_build": (
                "Use the source-conformant spin calculation as the physics layer; validate the "
                "yield-to-optical observation operator, reconstruct Cry4 time-domain kinetics, "
                "calculate cross-observable sensitivities, and only then rerun synthetic recovery "
                "while adding observables one at a time."
            ),
        },
        "qbi_discovery_guidance": (
            "Ask for raw per-acquisition field curves with preparation IDs plus at least one "
            "independent lifetime or distance observable on the same constructs and conditions. "
            "The public Cry4 corpus shows that field curves, time-resolved spectroscopy, EPR "
            "distance constraints, and electron-transfer-chain mutants are complementary, but "
            "it does not yet quantify which one resolves MagLOV parameters."
        ),
    }
    return {**payload, "result_sha256": canonical_sha256(payload)}


def publish_cross_system_evidence_audit(audit: dict[str, object], output_root: Path) -> Path:
    """Publish one immutable audit under a caller-selected ignored output root."""

    expected = canonical_sha256(
        {key: value for key, value in audit.items() if key != "result_sha256"}
    )
    if audit.get("result_sha256") != expected:
        raise ValueError("cross-system audit result hash is invalid")
    destination = output_root / f"cross-system-evidence-{expected}.json"
    return publish_canonical_json_once(destination, audit)
