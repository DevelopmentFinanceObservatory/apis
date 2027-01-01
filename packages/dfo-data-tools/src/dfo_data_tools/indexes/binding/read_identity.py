"""What decides the answer a routed graph read gives, for caches of such answers.

Such a cache keys on `ReadIdentity` beside the release's content key. The content key alone is too
coarse: a release that serves the same views from another import keeps it and can turn the walk
table off (`Catalogue.walk_current`). The public base graph publishes no revision, so it is not part
of the identity: the walk and base tables share the ISO week in the catalogue build identity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from dfo_data_tools.indexes.binding.catalogue import current_catalogue

if TYPE_CHECKING:
    from dfo_data_tools.platform.generation.stamp import GenerationStamp


class StampedReader(Protocol):
    def source_key(self) -> str: ...

    def generation_stamp(self) -> GenerationStamp: ...


@dataclass(frozen=True, slots=True)
class ReadIdentity:
    """`source` is the reader's `source_key`, `generation` its `GenerationStamp.key`, `catalogue`
    the bound build id, and `walk_current` whether that build's walk table answers for the
    release.
    """

    source: str
    generation: str
    catalogue: str
    walk_current: bool

    @property
    def key(self) -> str:
        walk = "walk" if self.walk_current else "live"
        return f"{self.generation}|{self.catalogue}|{walk}|{self.source}"


def read_identity(*, source_key: str, stamp_key: str) -> ReadIdentity:
    """Raises `CatalogueNotBound` with no catalogue bound, and `ReleaseNotBound` with no release
    bound to a build that recorded an ingestion.
    """
    catalogue = current_catalogue()
    return ReadIdentity(
        source=source_key,
        generation=stamp_key,
        catalogue=catalogue.build_id,
        walk_current=catalogue.walk_current(),
    )


def reader_identity(reader: StampedReader) -> ReadIdentity:
    return read_identity(source_key=reader.source_key(), stamp_key=reader.generation_stamp().key)
