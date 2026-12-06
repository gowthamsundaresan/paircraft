"""Typed processed publication series with exact artifact provenance."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from hashlib import sha256
from math import isfinite
from string import hexdigits

_SCHEMA_VERSION = "paircraft-published-series-v1"


class PublishedObservable(StrEnum):
    """Observable families retained from processed publication source data."""

    FIELD_RESPONSE = "field_response"
    TRANSIENT_SPECTRUM = "transient_spectrum"
    TIME_RESOLVED_FIELD_RESPONSE = "time_resolved_field_response"


class PublishedTraceClass(StrEnum):
    """Processing level known from the deposited artifact."""

    DEPOSITED_FIGURE_INPUT = "deposited_figure_input"


class ReuseRightsStatus(StrEnum):
    """Whether commercial computational reuse has been documented."""

    UNRESOLVED = "unresolved"


@dataclass(frozen=True, slots=True)
class PublishedArtifact:
    """One exact publication artifact; a hash authenticates bytes, not scientific meaning."""

    source_id: str
    source_url: str
    exact_location: str
    sha256: str
    citation: str
    rights_status: ReuseRightsStatus

    def __post_init__(self) -> None:
        for value, label in (
            (self.source_id, "source ID"),
            (self.source_url, "source URL"),
            (self.exact_location, "exact location"),
            (self.citation, "citation"),
        ):
            if not value.strip():
                raise ValueError(f"{label} must be explicit")
        digest = self.sha256.lower()
        if len(digest) != 64 or any(character not in hexdigits for character in digest):
            raise ValueError("artifact sha256 must be a 64-character hexadecimal digest")
        object.__setattr__(self, "sha256", digest)
        if self.rights_status is not ReuseRightsStatus.UNRESOLVED:
            raise ValueError("published-artifact commercial reuse remains unresolved")


@dataclass(frozen=True, slots=True)
class PublishedSeries:
    """One x/y series exactly transcribed from a processed figure-input workbook."""

    series_id: str
    system: str
    construct: str
    observable: PublishedObservable
    x_name: str
    x_unit: str
    x_values_si: tuple[float, ...]
    signal_name: str
    signal_unit: str | None
    signal_values: tuple[float, ...]
    source_sheet: str
    source_columns: str
    artifact: PublishedArtifact
    supporting_artifacts: tuple[PublishedArtifact, ...]
    conditions: tuple[tuple[str, str], ...]
    limitations: tuple[str, ...]
    trace_class: PublishedTraceClass = PublishedTraceClass.DEPOSITED_FIGURE_INPUT
    schema_version: str = _SCHEMA_VERSION

    def __post_init__(self) -> None:
        for value, label in (
            (self.series_id, "series ID"),
            (self.system, "system"),
            (self.construct, "construct"),
            (self.x_name, "x-axis name"),
            (self.x_unit, "x-axis unit"),
            (self.signal_name, "signal name"),
            (self.source_sheet, "source sheet"),
            (self.source_columns, "source columns"),
        ):
            if not value.strip():
                raise ValueError(f"{label} must be explicit")
        if self.schema_version != _SCHEMA_VERSION:
            raise ValueError("published-series schema version is fixed")
        if len(self.x_values_si) < 2 or len(self.x_values_si) != len(self.signal_values):
            raise ValueError("published series requires at least two aligned observations")
        if any(not isfinite(value) for value in (*self.x_values_si, *self.signal_values)):
            raise ValueError("published series values must be finite")
        if any(
            right <= left
            for left, right in zip(self.x_values_si, self.x_values_si[1:], strict=False)
        ):
            raise ValueError("published x-axis values must be strictly increasing")
        if not self.limitations or any(not item.strip() for item in self.limitations):
            raise ValueError("published series requires explicit limitations")
        if any(not isinstance(item, PublishedArtifact) for item in self.supporting_artifacts):
            raise ValueError("supporting artifacts must be PublishedArtifact values")
        supporting_hashes = [item.sha256 for item in self.supporting_artifacts]
        if len(supporting_hashes) != len(set(supporting_hashes)):
            raise ValueError("supporting artifacts must be unique")
        keys = [key for key, _ in self.conditions]
        if any(not key.strip() or not value.strip() for key, value in self.conditions):
            raise ValueError("published conditions must be explicit key/value text")
        if len(keys) != len(set(keys)):
            raise ValueError("published condition keys must be unique")

    @property
    def datum_sha256(self) -> str:
        """Return the canonical identity of this complete processed series."""

        payload = json.dumps(
            asdict(self), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        return sha256(payload).hexdigest()
