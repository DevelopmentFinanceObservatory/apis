"""The described part of a stored dataset, shared by the routes that read one.

`described_part` looks the dataset up (`known.known_definition`, which reads the registry and
then a definition row an answer stored, and writes nothing), and runs `describe_resolution`
over its definition, the engine's describe entry, which reads the stored identity as stored at
either identity version and calls no model. With `coverage` it asks the engine for option
coverage (`include_option_coverage`), the probes that give each constraint-slot option its
rows and parent and each entity option its coverage. With `answer` it asks for the reads a
route 4 answer shows, observations and skills.

Parts are cached per instance in `DescribedParts`, keyed by the generation stamp the request
binds, the content key of the release it binds (`served_content_key`), whose code index and
coverage decide each option's availability, the dataset id, its definition's digest and the
coverage and answer flags, so a visitor who opens several pickers on one dataset costs one
describe. An entry built with coverage or answer reads also serves an ask without them. A
part built from a cut read (`DescribedPart.cut`) is returned uncached. The lookup runs before
the cache, so a moved or quarantined id is refused before the cache is read.

The describe reads the stored definition's definition plan
(`stores.specs.definition_plan.definition_plan`), the plan a build of it reads. Its family and
composite datasets limit the engine's reads
(`search.engine.region.resubmit_request.payload_definition_plan`). A plan that leaves party
totals out cuts the part's observations as a build cuts its frame
(`party_totals.cut_party_totals`), so the preview reads only cells a built version of the
dataset holds (`without_party_totals_preview`).
"""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

from cachetools import TLRUCache
from dfo_frame_grammar import Frame, FrameError
from dfo_spec_kit.identity import IdentityError

from dfo_apis.datasets.frames.party_totals import cut_party_totals, open_party_roles
from dfo_apis.search.models.doors.response import DefinitePart, Part, Resolution
from dfo_apis.search.models.spec.observations import ObservationSeries
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.runtime.errors import EngineInputError
from dfo_apis.stores.database.store import DatasetStore
from dfo_apis.stores.specs.definition_plan import DefinitionPlan, definition_plan
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.v2.answer.describe import describe_resolution
from dfo_apis.v2.answer.identity_entry import (
    NotDescribable,
    base_definition,
    describe_entry,
    is_derived,
)
from dfo_apis.v2.known import (
    DefinitionQuarantined,
    KnownDefinition,
    dataset_unknown,
    known_definition,
)
from dfo_apis.v2.naming import Named
from dfo_apis.v2.problems import ProblemError
from dfo_data_tools.indexes.binding.release import served_content_key
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import PartyRow
from dfo_data_tools.platform.generation.stamp import ttu_from_stamp_key
from search.engine.core import RequestBudget
from search.engine.deps import SearchDeps
from search.engine.response_cache_keys import is_storable

logger = logging.getLogger(__name__)

CACHE_ENTRIES = 256
"""Entries one instance keeps. A described part with option coverage is tens of kilobytes of
models, so 256 entries hold a few megabytes: every dataset a busy minute of picker opens
touches, well under an instance's memory."""


@dataclass(frozen=True, slots=True)
class DescribedPart:
    """One dataset's described part, with the one-part `resolution` it came from, which an
    answer projects, and the public `definition` it describes. `coverage` is true when the
    engine ran the option coverage probes for it, `answer` when it read the observations and
    skills a route 4 answer shows, and `cut` when a read behind it was cut or failed, so the
    part may lack options or counts a complete read would give. `definition` is the identity
    version 2 public definition an edit of the dataset applies to, `None` for a spec1
    definition the importer reads (`identity_entry.base_definition`). `identity` is the stored
    identity as the engine reads it (`identity_entry.describe_entry`)."""

    dataset_id: str
    resolution: Resolution
    coverage: bool
    answer: bool
    cut: bool
    definition: Mapping[str, Any] | None
    identity: BaseIdentity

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


type NotDescribedKind = Literal["derived", "engine"]


class NotDescribed(Exception):
    """A stored dataset `describe` cannot state, with the `kind` that stops it: a derived
    definition, or one the engine refuses outright (`engine`, `cause` the `IdentityError`
    or `EngineInputError`)."""

    def __init__(self, dataset_id: str, kind: NotDescribedKind, cause: Exception) -> None:
        super().__init__(f"{dataset_id} cannot be described ({kind})")
        self.dataset_id = dataset_id
        self.kind: NotDescribedKind = kind
        self.cause = cause


type _Key = tuple[str, str, str, str, bool, bool]

_SERVING_FLAGS = ((True, True), (True, False), (False, True), (False, False))
"""The coverage and answer flags of the entries `DescribedParts.lookup` tries, fullest first."""


class DescribedParts:
    """The described parts one instance keeps, at most `maxsize`, each for the lifetime its
    generation stamp gives (`ttu_from_stamp_key`)."""

    def __init__(self, *, maxsize: int = CACHE_ENTRIES) -> None:
        self._entries: TLRUCache[_Key, DescribedPart] = TLRUCache(
            maxsize=maxsize, ttu=ttu_from_stamp_key
        )
        self._lock = threading.Lock()

    def lookup(
        self,
        stamp: str,
        stored: StoredDefinition,
        *,
        release: str,
        coverage: bool,
        answer: bool = False,
    ) -> DescribedPart | None:
        """The kept part for the ask under `stamp` and the release content key `release`, an
        entry with coverage or answer reads serving an ask without them."""
        key = (stamp, release, stored.spec_id, stored.identity_digest)
        with self._lock:
            for flags in _SERVING_FLAGS:
                if (
                    flags[0] >= coverage
                    and flags[1] >= answer
                    and (found := self._entries.get((*key, *flags)))
                ):
                    return found
        return None

    def keep(
        self, stamp: str, stored: StoredDefinition, described: DescribedPart, *, release: str
    ) -> None:
        """Keep `described`, the part of `stored`, under `stamp` and the release content key
        `release`, unless a read behind it was cut."""
        if described.cut:
            return
        key = (
            stamp,
            release,
            stored.spec_id,
            stored.identity_digest,
            described.coverage,
            described.answer,
        )
        with self._lock:
            self._entries[key] = described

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
    answer: bool = False,
    parts: DescribedParts = PARTS,
    named: Named | None = None,
    budget: RequestBudget | None = None,
) -> DescribedPart:
    """The described part of the stored dataset `dataset_id`, from `parts` when kept there.

    Call inside `bound_search_deps`, whose generation stamp and bound release key the entry.
    The stored definition is read in a short transaction on `store` that closes before the
    engine runs, so the run does not take a pool connection, and before `parts`, so a moved or
    quarantined id is refused before the cache is read. `named` keeps the stored definition,
    which route 4 writes as the dataset's definition row before it names the id, a refusal's
    links included. `answer` asks for the observations and skills a route 4 answer shows. A
    describe runs under `budget`, the caller's request budget, or a new one when omitted.

    Raises:
        DatasetMoved: the id map has `dataset_id`.
        ProblemError: `dataset_unknown` when neither the registry nor a definition row that
            hashes to the id records the dataset, or the registry has no readable definition
            of it, and `not_found` when its definition is quarantined (`DefinitionWithheld`).
        NotDescribed: the definition cannot be described: a derived definition, or one the
            engine refuses outright.
        MintedQueryMismatch: the engine read another member query than the stored
            definition's, an internal error naming the dataset.
    """
    stored = await asyncio.to_thread(_stored_definition, store, dataset_id)
    if named is not None:
        named.put_stored(stored)
    stamp = deps.generation.stamp().key
    release = served_content_key()
    kept = parts.lookup(stamp, stored, release=release, coverage=coverage, answer=answer)
    if kept is not None:
        return kept
    try:
        definition = base_definition(stored)
        identity = describe_entry(stored).identity
        plan = definition_plan(stored.identity)
        resolution = await describe_resolution(
            stored, context=deps, option_coverage=coverage, answer=answer, budget=budget
        )
    except (NotDescribable, IdentityError, EngineInputError) as exc:
        raise NotDescribed(dataset_id, _not_described_kind(stored), exc) from exc
    if plan.party_totals_left_out:
        resolution = without_party_totals_preview(resolution, plan, parties=get_index().parties)
    described = DescribedPart(
        dataset_id=dataset_id,
        resolution=resolution,
        coverage=coverage,
        answer=answer,
        cut=_cut(resolution),
        definition=definition,
        identity=identity,
    )
    parts.keep(stamp, stored, described, release=release)
    return described


@dataclass(frozen=True, slots=True)
class DescribedIdentity:
    """One dataset's stored identity as the engine reads it, and the public `definition` an
    edit of it applies to, read with no engine run (`described_identity`)."""

    dataset_id: str
    definition: Mapping[str, Any] | None
    identity: BaseIdentity


async def described_identity(dataset_id: str, *, store: DatasetStore) -> DescribedIdentity:
    """The stored identity and public definition of the dataset `dataset_id`, looked up as
    `described_part` looks it up, for a read that needs no described part, such as route 7's
    entity roles, whose options the options door computes from the identity.

    Raises:
        DatasetMoved: the id map has `dataset_id`.
        ProblemError: as `described_part` raises for the lookup.
        NotDescribed: a derived definition, or one this process's identity model refuses.
    """
    stored = await asyncio.to_thread(_stored_definition, store, dataset_id)
    try:
        return DescribedIdentity(
            dataset_id=dataset_id,
            definition=base_definition(stored),
            identity=describe_entry(stored).identity,
        )
    except (NotDescribable, IdentityError) as exc:
        raise NotDescribed(dataset_id, _not_described_kind(stored), exc) from exc


def without_party_totals_preview(
    resolution: Resolution, plan: DefinitionPlan, *, parties: Mapping[str, PartyRow]
) -> Resolution:
    """`resolution` with its one part's observations cut as a build of a definition under
    `plan` cuts its frame (`build.leave_party_totals_out`), when `plan` leaves party totals
    out (`series_without_party_totals`), kinds coming from the code index's `parties`. When
    the points cannot be cut (`FrameError`), the part keeps no observations, so the preview
    shows no scalar where it could show a total a built version leaves out, and the reason
    is logged with the dataset id. Any other resolution is returned as it is."""
    if not plan.party_totals_left_out:
        return resolution
    (part,) = resolution.parts
    observations = part.spec.resolved.observations if isinstance(part, DefinitePart) else None
    if observations is None or not observations.series:
        return resolution
    assert isinstance(part, DefinitePart)
    try:
        kept = series_without_party_totals(observations.series, query=plan.query, parties=parties)
    except FrameError as exc:
        # The v2 wire has no field for why a preview is absent, so the reason is logged.
        logger.warning(
            "dataset %s: preview omitted, party totals cannot be cut: %s", part.spec.spec_id, exc
        )
        cut = None
    else:
        if kept == observations.series:
            return resolution
        cut = observations.model_copy(update={"series": kept})
    resolved = part.spec.resolved.model_copy(update={"observations": cut})
    spec = part.spec.model_copy(update={"resolved": resolved})
    return resolution.model_copy(update={"parts": [part.model_copy(update={"spec": spec})]})


def series_without_party_totals(
    series: list[ObservationSeries], *, query: Mapping[str, Any], parties: Mapping[str, PartyRow]
) -> list[ObservationSeries]:
    """`series` less the points `cut_party_totals` leaves out of the frame they form, the
    frame a build of the same observations reads: one row per point with a value, its
    series' `StatVar`, role entities, unit, measurement method and provenance its
    observation group. A point with no value is no row of a built version. It stays while
    its series loses no point to the cut, and a series with no point left leaves the list.

    Raises:
        FrameError: the points do not form a frame, as a build of the same rows refuses.
    """
    role_keys = sorted({entity.role for one in series for entity in one.entities})
    roles = open_party_roles(query, role_keys)
    if not roles:
        return series
    columns = ("stat_var", *role_keys, "unit", "measurementMethod", "provenance", "time_period")

    def row(one: ObservationSeries, date: str) -> dict[str, object]:
        entities = {entity.role: entity.ref for entity in one.entities}
        return {
            "stat_var": one.stat_var.ref,
            **{key: entities.get(key) for key in role_keys},
            "unit": _facet_ref(one, "unit"),
            "measurementMethod": _facet_ref(one, "measurementMethod"),
            "provenance": _provenance(one),
            "time_period": date,
        }

    frame = Frame.build(
        role_keys=role_keys,
        rows=[
            row(one, point.date) | {"value": point.value}
            for one in series
            for point in one.points
            if point.value is not None
        ],
    )
    cut = cut_party_totals(lambda: iter((frame,)), roles=roles, parties=parties)
    at = [frame.columns.index(name) for name in columns]
    kept = {
        tuple(cells[index] for index in at)
        for chunk in cut.chunks(lambda: iter((frame,)))()
        for cells in chunk.rows
    }
    out: list[ObservationSeries] = []
    for one in series:
        valued = [point for point in one.points if point.value is not None]
        survivors = [point for point in valued if tuple(row(one, point.date).values()) in kept]
        if len(survivors) == len(valued):
            out.append(one)
        elif survivors:
            out.append(one.model_copy(update={"points": survivors}))
    return out


def _facet_ref(series: ObservationSeries, axis: str) -> str | None:
    facet = series.facet.get(axis)
    return None if facet is None else facet.ref


def _provenance(series: ObservationSeries) -> str | None:
    return _facet_ref(series, "provenance") or (
        series.source_refs[0].ref if series.source_refs else None
    )


def _stored_definition(store: DatasetStore, dataset_id: str) -> StoredDefinition:
    try:
        with store.transaction() as tx:
            known: KnownDefinition = known_definition(tx, dataset_id)
    except DefinitionQuarantined as exc:
        raise DefinitionWithheld(dataset_id) from exc
    if known.stored is None:
        raise dataset_unknown(dataset_id)
    return known.stored


def _not_described_kind(stored: StoredDefinition) -> NotDescribedKind:
    """The kind of the stored definition `describe` refused: derived, or a base definition
    the engine refuses."""
    return "derived" if is_derived(stored.identity) else "engine"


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
