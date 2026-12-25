"""The facts a `/v2` version keeps for the descriptions of the cards drawn from it.

A `StoredDescription` is one JSON document: the version's own `DescriptionRecord` and, for a
calculation, one short record of each base dataset it was computed from (`input_record`). A
description is composed from the document alone, so a calculation is described after the
versions it read have expired.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from dfo_data_tools.description.records.facts import (
    DescriptionRecord,
    SeriesFacts,
    StatusCounts,
)

_NO_SERIES = SeriesFacts(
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


@dataclass(frozen=True, slots=True)
class StoredDescription:
    """The record of a version, and the short records of the base datasets under it, none for a
    base dataset."""

    record: DescriptionRecord
    inputs: tuple[DescriptionRecord, ...] = ()

    def document(self) -> dict[str, Any]:
        """The description as stored."""
        return {
            "record": self.record.model_dump(mode="json"),
            "inputs": [held.model_dump(mode="json") for held in self.inputs],
        }

    @classmethod
    def of(cls, document: Mapping[str, Any]) -> StoredDescription:
        """The description `document` stores.

        Raises:
            pydantic.ValidationError: a record in it is not one this release reads.
        """
        return cls(
            record=DescriptionRecord.model_validate(document["record"]),
            inputs=tuple(map(DescriptionRecord.model_validate, document["inputs"])),
        )

    @property
    def bases(self) -> tuple[DescriptionRecord, ...]:
        """The short records of the base datasets that a calculation over this version reads: its
        own for a base dataset."""
        return self.inputs if self.record.computed is not None else (input_record(self.record),)


def input_record(record: DescriptionRecord) -> DescriptionRecord:
    """What a calculation keeps of the `record` of a base dataset: its title, its measure and the
    codes that fix or narrow it, with their labels, and its sources. It has none of the counts of
    its series, the values of its open dimensions, its steps or its caveats."""
    variables = record.variables
    if variables is None:
        raise ValueError(f"{record.id} {record.content_version} is a calculation")
    dimensions = variables.dimensions
    if dimensions is not None:
        dimensions = [held.model_copy(update={"values": None}) for held in dimensions]
    named = {held for fixed in variables.fixed for held in (fixed.property, fixed.value)}
    named |= {held for part in variables.shape for held in (part.property, part.value)}
    named |= {code for held in dimensions or () for code in (held.property, *held.narrowed_to)}
    if variables.variable is not None:
        named.add(variables.variable)
    evidence = record.evidence
    return record.model_copy(
        update={
            "variables": variables.model_copy(update={"dimensions": dimensions}),
            "series": _NO_SERIES,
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


__all__ = ["StoredDescription", "input_record"]
