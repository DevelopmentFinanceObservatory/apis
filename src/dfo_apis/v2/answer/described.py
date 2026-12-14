"""The described part of a stored dataset, shared by the routes that read one.

`described_part` looks the dataset up (`known_dataset`), reads its stored definition and runs
`describe_resolution` over it, a resubmit of the stored identity that calls no model. With
`coverage` it asks the engine for option coverage (`include_option_coverage`), the probes that
give each constraint-slot option its rows and parent and each entity option its coverage.

Parts are cached per instance in `DescribedParts`, keyed by the generation stamp the request
binds, the dataset id and the coverage flag, so a visitor who opens several pickers on one
dataset costs one describe. An entry built with coverage also serves an ask without it. A part
built from a cut read (`DescribedPart.cut`) is returned and never cached.
"""

from __future__ import annotations

import asyncio
import threading
from dataclasses import dataclass

from cachetools import TLRUCache
from dfo_spec_kit.identity import IdentityError

from dfo_apis.search.models.doors.response import Part, Resolution
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.specs.reader import StoredDefinition, read_stored_definitions
from dfo_apis.v2.answer.describe import describe_resolution
from dfo_apis.v2.answer.identity_entry import NotDescribable, base_definition
from dfo_apis.v2.known import known_dataset
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.platform.generation.stamp import ttu_from_stamp_key
from search.engine.deps import SearchDeps
from search.engine.response_cache_keys import is_storable

CACHE_ENTRIES = 256
"""Entries one instance keeps. A described part with option coverage is tens of kilobytes of
models, so 256 entries hold a few megabytes: every dataset a busy minute of picker opens
touches, well under an instance's memory."""


@dataclass(frozen=True, slots=True)
class DescribedPart:
    """One dataset's described part, with the one-part `resolution` it came from, which an
    answer projects. `coverage` is true when the engine ran the option coverage probes for
    it, and `cut` when a read behind it was cut or failed, so the part may lack options or
    counts a complete read would give."""

    dataset_id: str
    resolution: Resolution
    coverage: bool
    cut: bool

    @property
    def part(self) -> Part:
        (part,) = self.resolution.parts
        return part


class DefinitionWithheld(ProblemError):
    """`not_found` for a quarantined definition, one of two definitions that hash to the
    same id."""

    def __init__(self, dataset_id: str) -> None:
        super().__init__("not_found", detail=f"The definition of {dataset_id} is withheld.")
        self.dataset_id = dataset_id


type _Key = tuple[str, str, bool]


class DescribedParts:
    """The described parts one instance keeps, at most `maxsize`, each for the lifetime its
    generation stamp gives (`ttu_from_stamp_key`)."""

    def __init__(self, *, maxsize: int = CACHE_ENTRIES) -> None:
        self._entries: TLRUCache[_Key, DescribedPart] = TLRUCache(
            maxsize=maxsize, ttu=ttu_from_stamp_key
        )
        self._lock = threading.Lock()

    def lookup(self, stamp: str, dataset_id: str, *, coverage: bool) -> DescribedPart | None:
        """The kept part for the ask, a coverage entry serving an ask without coverage."""
        with self._lock:
            found = self._entries.get((stamp, dataset_id, True))
            if found is None and not coverage:
                found = self._entries.get((stamp, dataset_id, False))
        return found

    def keep(self, stamp: str, described: DescribedPart) -> None:
        """Keep `described` under `stamp`, unless a read behind it was cut."""
        if described.cut:
            return
        with self._lock:
            self._entries[(stamp, described.dataset_id, described.coverage)] = described

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


PARTS = DescribedParts()
"""This instance's described parts, which every route reading one shares."""


async def described_part(
    dataset_id: str,
    *,
    coverage: bool,
    deps: SearchDeps,
    store: DatasetStore,
    parts: DescribedParts = PARTS,
) -> DescribedPart:
    """The described part of the stored dataset `dataset_id`, from `parts` when kept there.

    Call inside `bound_search_deps`, whose generation stamp keys the entry. The stored
    definition is read in a short transaction on `store` that closes before the engine runs,
    so the run keeps no pool connection.

    Raises:
        ProblemError: `dataset_unknown` when the registry does not record the dataset;
            `not_found` when its definition is quarantined (`DefinitionWithheld`), unread, or
            cannot be described
            (an identity version 2, derived or `party_totals` definition, or one the engine
            refuses outright).
    """
    stamp = deps.generation.stamp().key
    kept = parts.lookup(stamp, dataset_id, coverage=coverage)
    if kept is not None:
        return kept
    stored = await asyncio.to_thread(_stored_definition, store, dataset_id)
    try:
        resolution = await describe_resolution(
            base_definition(stored), context=deps, option_coverage=coverage
        )
    except (NotDescribable, IdentityError, EngineInputError) as exc:
        raise _not_describable(dataset_id) from exc
    described = DescribedPart(
        dataset_id=dataset_id, resolution=resolution, coverage=coverage, cut=_cut(resolution)
    )
    parts.keep(stamp, described)
    return described


def _stored_definition(store: DatasetStore, dataset_id: str) -> StoredDefinition:
    with store.transaction() as tx:
        known_dataset(tx, dataset_id)
        quarantined, found = read_stored_definitions(tx, [dataset_id])
    if quarantined:
        raise DefinitionWithheld(dataset_id)
    stored = found.get(dataset_id)
    if stored is None:
        raise ProblemError("not_found", detail=f"No stored definition of {dataset_id}.")
    return stored


def _not_describable(dataset_id: str) -> ProblemError:
    return ProblemError(
        "not_found",
        detail=(
            f"{dataset_id} cannot be described: derived, party_totals and identity version 2 "
            "datasets list no options yet."
        ),
    )


def _cut(resolution: Resolution) -> bool:
    """Whether a read behind `resolution` was cut: the run timed out, or a warning marks a
    read that failed or ran past its deadline, by the rule the response cache applies
    (`is_storable`). A UN refusal counts as cut whatever the catalogue build refused."""
    return not is_storable(
        resolution,
        timed_out=bool(resolution.diagnostics.timed_out),
        degraded_leg=False,
        refused_at_build=frozenset(),
        skills_index_incomplete=False,
    )
