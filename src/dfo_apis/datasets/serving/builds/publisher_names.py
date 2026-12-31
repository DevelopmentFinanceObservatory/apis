"""The names that `/v2` gives the series whose name in the graph states another base year than their
amounts are at, or leaves out what they are measured against, as the poverty line of a poverty rate.
`series_prices.toml` lists each with its publisher's own name. `/api` and Search
give the graph's."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from dfo_data_tools.indexes.origin_catalogue.tables.series_prices import publisher_name


class LabelLookup(Protocol):
    """The read of the graph's labels that `EnrichmentLookup` gives."""

    def lookup(
        self, refs: Sequence[str], *, deadline: float | None = None
    ) -> Mapping[str, Mapping[str, str]]: ...


def with_publisher_names(
    fields: Mapping[str, Mapping[str, str]],
) -> Mapping[str, Mapping[str, str]]:
    """`fields`, by node id, with the publisher's name as the `label` of each such series."""
    names = {ref: name for ref in fields if (name := publisher_name(ref))}
    if not names:
        return fields
    return {**fields, **{ref: {**fields[ref], "label": name} for ref, name in names.items()}}


@dataclass(frozen=True)
class PublisherNames:
    """`enrichment`, whose lookup gives the publishers' names."""

    enrichment: LabelLookup

    def lookup(
        self, refs: Sequence[str], *, deadline: float | None = None
    ) -> Mapping[str, Mapping[str, str]]:
        return with_publisher_names(self.enrichment.lookup(refs, deadline=deadline))


__all__ = ["LabelLookup", "PublisherNames", "with_publisher_names"]
