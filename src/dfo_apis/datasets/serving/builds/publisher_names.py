"""The names `/v2` gives, from `series_prices.toml`, to series whose graph name states the wrong
base year or omits what they are measured against. Search gives the graph's name.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import publisher_name


class LabelLookup(Protocol):
    def lookup(
        self, refs: Sequence[str], *, deadline: float | None = None
    ) -> Mapping[str, Mapping[str, str]]: ...


def with_publisher_names(
    fields: Mapping[str, Mapping[str, str]],
) -> Mapping[str, Mapping[str, str]]:
    names = {ref: name for ref in fields if (name := publisher_name(ref))}
    if not names:
        return fields
    return {**fields, **{ref: {**fields[ref], "label": name} for ref, name in names.items()}}


@dataclass(frozen=True)
class PublisherNames:
    enrichment: LabelLookup

    def lookup(
        self, refs: Sequence[str], *, deadline: float | None = None
    ) -> Mapping[str, Mapping[str, str]]:
        return with_publisher_names(self.enrichment.lookup(refs, deadline=deadline))


__all__ = ["LabelLookup", "PublisherNames", "with_publisher_names"]
