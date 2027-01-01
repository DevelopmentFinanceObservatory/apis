"""The facts a `/v2` version keeps for the descriptions of the cards drawn from it.

The document includes a short record of each base dataset, so a calculation can still be described
after the versions it read have expired. A document this release cannot read counts as none.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from pydantic import ValidationError

from dfo_data_tools.description.records.facts import (
    DescriptionRecord,
    SeriesFacts,
    StatusCounts,
)
from dfo_data_tools.description.text.blocks import PLACE_PROPERTY

logger = logging.getLogger(__name__)

FORMAT = 1
"""The one format this release reads and writes. A member that a reader of this format would misread
takes a new number.
"""

MAX_BYTES = 256 * 1024
"""The most UTF-8 bytes of compact JSON in one stored document."""

NO_SERIES = SeriesFacts(
    series=None,
    rows=None,
    periods=None,
    span=None,
    grain=None,
    latest_period=None,
    series_reaching_latest=None,
    entities_by_role=None,
    by_source_unit=None,
    status=StatusCounts(estimated=None, provisional=None),
)
"""The counts of a version whose rows are not read."""


@dataclass(frozen=True, slots=True)
class StoredDescription:
    record: DescriptionRecord
    inputs: tuple[DescriptionRecord, ...] = ()

    def document(self) -> dict[str, Any] | None:
        """`None` for a description over `MAX_BYTES`."""
        document = {
            "format": FORMAT,
            "record": self.record.model_dump(mode="json"),
            "inputs": [held.model_dump(mode="json") for held in self.inputs],
        }
        size = len(json.dumps(document, ensure_ascii=False, separators=(",", ":")).encode())
        if size > MAX_BYTES:
            logger.warning(
                "the description of %s takes %d bytes, over %d, and is not stored",
                self.record.content_version,
                size,
                MAX_BYTES,
            )
            return None
        return document

    @classmethod
    def read(cls, document: Mapping[str, Any] | None) -> StoredDescription | None:
        """`None` where there is no document or this release cannot read it."""
        if document is None:
            return None
        try:
            if (found := document["format"]) != FORMAT:
                raise ValueError(f"format {found}")
            return cls(
                record=DescriptionRecord.model_validate(document["record"]),
                inputs=tuple(map(DescriptionRecord.model_validate, document["inputs"])),
            )
        except (KeyError, TypeError, ValueError) as exc:
            why = exc.error_count() if isinstance(exc, ValidationError) else exc
            logger.warning("a stored description is not read: %s: %s", type(exc).__name__, why)
            return None

    @property
    def bases(self) -> tuple[DescriptionRecord, ...]:
        return self.inputs if self.record.computed is not None else (input_record(self.record),)


def input_record(record: DescriptionRecord) -> DescriptionRecord:
    """What a calculation keeps of a base dataset's `record`: no series counts beyond parties per
    role, no open-dimension values, steps or caveats.
    """
    variables = record.variables
    if variables is None:
        raise ValueError(f"{record.id} {record.content_version} is a calculation")
    dimensions = variables.dimensions
    if dimensions is not None:
        dimensions = [
            held if held.property == PLACE_PROPERTY else held.model_copy(update={"values": None})
            for held in dimensions
        ]
    named = {held for fixed in variables.fixed for held in (fixed.property, fixed.value)}
    named |= {held for part in variables.shape for held in (part.property, part.value)}
    named |= {code for held in dimensions or () for code in (held.property, *held.narrowed_to)}
    if variables.variable is not None:
        named.add(variables.variable)
    evidence = record.evidence
    return record.model_copy(
        update={
            "variables": variables.model_copy(update={"dimensions": dimensions}),
            "series": NO_SERIES.model_copy(
                update={"entities_by_role": record.series.entities_by_role}
            ),
            "steps": [],
            "caveats": [],
            "late_fields": [],
            "evidence": evidence.model_copy(
                update={
                    "labels": [held for held in evidence.labels or () if held.ref in named],
                    "sources": [
                        source.model_copy(update={"pipeline_steps": None})
                        for source in evidence.sources
                    ],
                }
            ),
        }
    )


__all__ = ["FORMAT", "MAX_BYTES", "NO_SERIES", "StoredDescription", "input_record"]
