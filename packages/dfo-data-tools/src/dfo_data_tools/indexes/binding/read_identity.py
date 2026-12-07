"""What decides the answer a routed graph read gives, for caches of such answers.

A read through `dfo_data_tools.indexes.origin_catalogue.serving.graph.OriginGraphClient` is answered by the backends the
reader reads (`source_key`), by our mixer's serving revision (the generation stamp's token), by
the tables of the origin catalogue build bound to the request, and, for a member walk's reverse
read and its page's arcs, by the build's walk table while the bound graph release comes from the
ingestion the build read (`Catalogue.walk_current`). `ReadIdentity` has all four, and a cache
whose values come from routed reads keys on it beside the release's content key, which covers
what the release's views decide. A release that serves the same views from another import keeps
the content key and can turn the walk table off, so the content key alone keys such a value too
coarsely.

The public base graph publishes no revision, so it is not part of the identity: the walk and
base tables share the ISO-week bound in the catalogue build identity (`walk_table`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from dfo_data_tools.indexes.binding.catalogue import current_catalogue

if TYPE_CHECKING:
    from dfo_data_tools.platform.generation.stamp import GenerationStamp


class StampedReader(Protocol):
    """A reader that names its backends and the generation stamp its reads belong to, as
    `dfo_data_tools.materialise.reads.graph.GraphReader` does."""

    def source_key(self) -> str: ...

    def generation_stamp(self) -> GenerationStamp: ...


@dataclass(frozen=True, slots=True)
class ReadIdentity:
    """`source` is the reader's `source_key`, `generation` the key of the generation stamp its
    reads belong to (`GenerationStamp.key`), `catalogue` the bound catalogue's build id, and
    `walk_current` whether that build's walk table answers for the bound release."""

    source: str
    generation: str
    catalogue: str
    walk_current: bool

    @property
    def key(self) -> str:
        """The four fields as one string, for a key built as a document."""
        walk = "walk" if self.walk_current else "live"
        return f"{self.generation}|{self.catalogue}|{walk}|{self.source}"


def read_identity(*, source_key: str, stamp_key: str) -> ReadIdentity:
    """The identity of reads from a reader of `source_key` under the generation stamp key
    `stamp_key`, for the bound catalogue and graph release. Raises
    `dfo_data_tools.indexes.binding.catalogue.CatalogueNotBound` with no catalogue bound, and
    `dfo_data_tools.indexes.binding.release.ReleaseNotBound` with no release bound to a build that recorded an
    ingestion."""
    catalogue = current_catalogue()
    return ReadIdentity(
        source=source_key,
        generation=stamp_key,
        catalogue=catalogue.build_id,
        walk_current=catalogue.walk_current(),
    )


def reader_identity(reader: StampedReader) -> ReadIdentity:
    """`read_identity` of `reader`'s backends under the generation stamp it reports now."""
    return read_identity(source_key=reader.source_key(), stamp_key=reader.generation_stamp().key)
