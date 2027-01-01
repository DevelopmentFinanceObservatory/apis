"""The names of what a dataset holds, by which a withdrawal under one id is seen under another.

A content stored at identity version 1 has an id of that version. `/v2` issues it at version 2 in
two ways: read afresh, in the family of the dataset the engine elected and with party totals left out, and
imported from version 1, in the family the cutover taxonomy gives and with party totals kept
(`dfo_apis.v2.edits.public_base`). Either can also name its source or leave it to its family. No
table links these ids.

So two definitions are compared by what they say. A content has one name for each family it can be
in: the version 2 projection of the definition in that family, without its party totals, with the
source it names or reads. Two definitions have the same content when they share a name
(`content_names`), so the comparison is symmetric. It is not transitive: a definition that can be
in two families shares a name with a dataset of each, and those two share none. Compare each pair
by itself, and never follow a name to a third definition.

Party totals kept and left out are one content here, since a wrong total can come from a wrong
figure of either. So are a content in two units or at two price bases, since a figure that is wrong
in the source is wrong in each. The unit a definition states, whether a conversion, a unit of the
source or none declared, is therefore no part of a name, and a dataset whose conversion alone is
wrong shares its names with those in the other units. Two definitions that say the same thing in
different ways are two contents, such as a region beside the list of its members. Those are found by
their rows alone (`datasets.versions.storage.matching_versions`).

Every name and every id hashes the subject of its definition: the measure, the places, the years
and the open roles. No slot, facet, family, source or party total changes those four on the way to
a name. Two definitions with different subjects therefore share no name and no id, and
`shares_no_subject` tells such a pair apart without working a name out.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import suppress
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from dfo_spec_kit import identity as identity_core

from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.identity import BaseIdentity, IdentityShapePin
from dfo_apis.stores.specs.issued import admitting
from dfo_apis.stores.specs.runtime import (
    enabled_rules,
    legacy_member_document,
    registry_projection,
    search_projection,
)
from dfo_apis.stores.specs.v2 import (
    Family,
    FamilyUnplaced,
    canonical_projection,
    import_v1_slots,
    project_v1,
    provenance_refs,
    select_family,
)
from dfo_data_tools.indexes.binding.release import served_content_key
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.members import (
    canonical_identity,
    identity_family_query,
    index_family,
)
from dfo_data_tools.platform.telemetry.cloud_logging import log_event
from dfo_data_tools.platform.vocabulary.roles import axis_for_role

if TYPE_CHECKING:
    # Search imports this module, and loads no store while the Datasets surface is off.
    from dfo_apis.stores.database.v2_versions import KnownDataset

logger = logging.getLogger(__name__)

# The protection `verify-compatible` asks an image for before a rollback to it: a name leaves out the
# unit, so a withheld content stays withheld in each. `dataset_ids` states the weaker one, that
# contents are compared, which a forward deploy may not drop.
HONOURS = "withdrawn_contents_in_every_unit"

_CONTENT, _READS, _SUBJECT = "content_", "reads_", "subject_"

SUBJECT_MEMBERS = ("shape", "entities", "requested_window", "open_roles")
"""The members of an identity that `subject_name` reads."""

_EVERY_SUBJECT = "every_subject_known"
"""Stands in the names of the withdrawn datasets (`withdrawn_names`) that have the subject of each."""


def content_names(identity: BaseIdentity, *, sources: Collection[str] = ()) -> frozenset[str]:
    """The names of the content of `identity`, at least one. `sources` are the datasets the engine
    read, where the code index elects none for it.

    Each has a twin that says the dataset reads that content (`read_names`), where one family
    alone is left or the code index elects one.

    Raises:
        IdentityError: `identity` is no identity the rules read.
        ReleaseNotBound: no graph release is bound.
    """
    # A block that admits version 1 alone refuses a version 2 identity (`issued.admits_version_2`).
    with admitting(2):
        return frozenset(_names(identity, sources))


def lookup_names(identity: BaseIdentity, *, sources: Collection[str] = ()) -> frozenset[str]:
    """`content_names` with the id of `identity`, for a look-up among withdrawn datasets: one whose
    definition is gone is known by its id alone."""
    with admitting(2):
        return frozenset({identity_spec_id(identity), *_names(identity, sources)})


def stored_names(
    definition: bytes, version: str, *, sources: Collection[str] = ()
) -> frozenset[str]:
    """`content_names` of the canonical bytes of a stored definition at identity `version`, whose
    rows were read from `sources`. None for a dataset made from others, which is known by its own
    id.

    Raises:
        IdentityError, ValueError: `definition` is no definition the rules read (`UNNAMED`).
        ReleaseNotBound: no graph release is bound.
    """
    identity = _stored_identity(definition, version)
    return frozenset() if identity is None else content_names(identity, sources=sources)


def _stored_identity(definition: bytes, version: str) -> BaseIdentity | None:
    """The identity a stored definition states, None for a dataset made from others.

    Raises:
        IdentityError, ValueError: as `stored_names` raises.
    """
    document = json.loads(definition)
    if "inputs" in document:
        return None
    projection = registry_projection(document, version)
    if isinstance(entities := projection.get("entities"), dict):
        projection = {**projection, "entities": _on_axes(entities)}
    with admitting(2):
        return BaseIdentity.model_validate(projection)


def _on_axes(entities: Mapping[str, Any]) -> Mapping[str, Any]:
    """`entities` keyed by flow axis, as Search keys them (`measure_election.entity_role_keys`).
    The Datasets mint also takes a graph role name, such as `financingProvider`, and stores it.
    Two roles on one axis keep their names, since the axis cannot tell them apart."""
    keyed = {axis_for_role(role) or role: refs for role, refs in entities.items()}
    return keyed if len(keyed) == len(entities) else entities


def subject_name(identity: BaseIdentity) -> str:
    """The name of what `identity` is about, whatever its slots, facets, family and party totals.
    It has the form in which `content_names` and the id of `identity` hash the same members.

    Raises:
        IdentityError: `identity` is no identity the rules read.
    """
    stated = identity.model_dump(mode="json", exclude_none=True, include={*SUBJECT_MEMBERS})
    query = {"identity_version": identity_core.IDENTITY_VERSION, "slots": [], **stated}
    projection = project_v1(query, enabled_rules())
    subject = [projection.get(member) for member in SUBJECT_MEMBERS]
    text = json.dumps(subject, sort_keys=True, separators=(",", ":"))
    return _SUBJECT + hashlib.sha256(text.encode()).hexdigest()[:32]


def shares_no_subject(subjects: Collection[str], withdrawn: frozenset[str]) -> bool:
    """Whether no dataset behind the names `withdrawn` (`withdrawn_names`) has one of `subjects`
    (`subject_name`), and so none has the content of a definition with one. False when the names do
    not tell the subject of every dataset."""
    return _EVERY_SUBJECT in withdrawn and withdrawn.isdisjoint(subjects)


def known_names(dataset: KnownDataset, *, sources: Iterable[str] = ()) -> frozenset[str]:
    """The names of the content of `dataset`: those stored when it was taken down, and those its
    definitions have under the graph release bound, since a release can move a content to another
    family. An ERROR line names a dataset with a definition that cannot be read. `sources` are those a version of it was read from. None where nothing of it can be
    read, and for a dataset made from others.

    Raises:
        ReleaseNotBound: no graph release is bound.
    """
    return _known_names(dataset, frozenset(sources), served_content_key())


@lru_cache(maxsize=4096)
def _known_names(dataset: KnownDataset, sources: frozenset[str], _release: str) -> frozenset[str]:
    names = set(dataset.names)
    for version, definition in dataset.definitions:
        try:
            names |= stored_names(definition, version, sources=sources)
        except UNNAMED as exc:
            category = exc.category if isinstance(exc, identity_core.IdentityError) else None
            _log_unread(dataset.id, category or type(exc).__name__)
    return frozenset(names)


@lru_cache(maxsize=4096)
def _log_unread(dataset: str, reason: str) -> None:
    """Log, once for each process, a dataset compared by its ids and stored names alone."""
    log_event(logger, logging.ERROR, "dataset_definition_unread", dataset=dataset, reason=reason)


def withdrawn_names(datasets: tuple[KnownDataset, ...]) -> frozenset[str]:
    """What an answer looks its content up in (`lookup_names`): the ids of `datasets` and the names
    of their contents, kept for as long as the same graph release content is served. An ERROR line
    names those of which nothing but the ids is known.

    Their subjects are there too, for `shares_no_subject`, when that of every dataset is known. No
    dataset is looked up by one.

    Raises:
        ReleaseNotBound: no graph release is bound.
    """
    return _withdrawn_names(datasets, served_content_key())


@lru_cache(maxsize=4)
def _withdrawn_names(datasets: tuple[KnownDataset, ...], _release: str) -> frozenset[str]:
    names = {dataset.id: known_names(dataset) for dataset in datasets}
    unknown = [each.id for each in datasets if not names[each.id] and not made_from_others(each)]
    if unknown:
        log_event(logger, logging.ERROR, "withdrawn_contents_unknown", datasets=sorted(unknown))
    held = _subjects_held([(each, names[each.id]) for each in datasets])
    return frozenset().union(held, *(each.ids | names[each.id] for each in datasets))


def _subjects_held(datasets: Sequence[tuple[KnownDataset, frozenset[str]]]) -> frozenset[str]:
    """The subjects of `datasets`, each given with its names, and `_EVERY_SUBJECT`. Empty when that
    of one is unknown, and a WARNING line then names it.

    A dataset with no definition has the subject of one it shares a name with, since a name hashes
    the subject. That is how the version 2 id a takedown behind `/api` blocks is known when nothing
    was stored under it: its block keeps the names of the version 1 dataset."""
    held, named = {_EVERY_SUBJECT}, set[str]()
    untold: list[tuple[KnownDataset, frozenset[str]]] = []
    for dataset, names in datasets:
        subjects = _stated_subjects(dataset, names)
        if subjects is None:
            untold.append((dataset, names))
        else:
            held |= subjects
            named |= names
    unknown = [each.id for each, names in untold if each.definitions or named.isdisjoint(names)]
    if unknown:
        log_event(logger, logging.WARNING, "withdrawn_subjects_unknown", datasets=sorted(unknown))
        return frozenset()
    return frozenset(held)


def _stated_subjects(dataset: KnownDataset, names: frozenset[str]) -> set[str] | None:
    """The subjects of `dataset`, whose names are `names`, by its definitions (`subject_name`). None
    when they do not tell that of every id: one has no definition, or one that cannot be read.

    A dataset made from others has the id and the content of no identity, and so has no subject.
    Nor has an id of another form than a definition's (`mint_spec_id`), such as that of an
    analysis: no identity has it."""
    read, subjects = 0, set[str]()
    for version, definition in dataset.definitions:
        with suppress(*UNNAMED):
            identity = _stored_identity(definition, version)
            if identity is not None:
                subjects.add(subject_name(identity))
            read += 1
    minted = sum(each.startswith("spec_") for each in dataset.ids)
    every = read >= max(minted, len(dataset.definitions))
    return subjects if every and (subjects or not names) else None


def made_from_others(dataset: KnownDataset) -> bool:
    """Whether `dataset` is made from others, by its definition."""
    for _, definition in dataset.definitions:
        with suppress(ValueError):
            if "inputs" in json.loads(definition):
                return True
    return False


def version_2_ids(definition: Mapping[str, Any]) -> dict[str, str | None]:
    """The version 2 ids `/v2` gives a version 1 `definition` when it reads it as a new question,
    each with its family: one with party totals left out and one with them kept, where a party is
    open or unstated.

    Raises:
        IdentityError, ValueError, ReleaseNotBound: as `stored_names` raises.
    """
    with admitting(2):
        first = _version_1(BaseIdentity.model_validate(definition))
        query = project_v1(_document(first), enabled_rules())
        read = _dataset_read(first, ())
        ids: dict[str, str | None] = {}
        for family in _families_of(query, () if read is None else (read,))[1]:
            draft = _drafted(query, family)
            for totals in ("left_out", "kept"):
                stated = {**draft, "party_totals": totals}
                with suppress(identity_core.IdentityError):
                    form = BaseIdentity.model_validate(search_projection(stated))
                    ids[identity_spec_id(form)] = form.family
        return ids


def read_names(names: Iterable[str]) -> frozenset[str]:
    """Those of `names` that say what the dataset reads. Two datasets that share one read the same
    source, where two that share a content name alone can read different ones."""
    return frozenset(name for name in names if name.startswith(_READS))


UNNAMED = (identity_core.IdentityError, ValueError)
"""What `stored_names` raises for a definition whose content cannot be told."""


def _names(identity: BaseIdentity, sources: Collection[str]) -> Iterator[str]:
    rules = enabled_rules()
    if identity.identity_version == 2:
        stated = _document(identity)
        families = {family.id: family for family in rules.working.families_for(stated["shape"])}
        family = families.get(identity.family or "")
        read = None
        if family is None or len(family.datasets) > 1:
            read = _dataset_read(_version_1(identity), sources)
        yield from _named(stated, family, read, reads=True)
        return
    first = _version_1(identity)
    query = project_v1(_document(first), rules)
    read = _dataset_read(first, sources)
    chosen, families = _families_of(query, (read,) if read is not None else sources)
    # A family has one id in the working taxonomy and in the frozen one of the import.
    reads = {family.id for family in families if family is not None}
    if len(reads) > 1:
        reads = set() if chosen is None else {chosen.id}
    named = False
    for family in families:
        draft = _drafted(query, family)
        try:
            names = list(_named(draft, family, read, reads=family is None or family.id in reads))
        except identity_core.IdentityError:
            # The content binds a property the family lacks, so `/v2` stores no such dataset.
            continue
        named = True
        yield from names
    if not named:
        yield from _hashed(query, _NO_SOURCE, reads=True)


def _drafted(query: Mapping[str, Any], family: Family | None) -> dict[str, Any]:
    """The version 1 `query` at version 2, in `family`."""
    draft = {**query, "identity_version": 2, "slots": list(query["slots"])}
    if family is not None:
        import_v1_slots(draft, family)
    return draft


def _named(
    definition: Mapping[str, Any], family: Family | None, read: str | None, *, reads: bool
) -> Iterator[str]:
    """The names of the content of the version 2 `definition` in `family`, of which it reads the
    dataset `read` where that is known. One that names no source has the name with none, and the
    one it would have if it named the dataset it reads, the family's own where it has one. One
    that names all of several has the name with none too."""
    projection = canonical_projection(definition, rules=enabled_rules())
    published = frozenset() if family is None else family.datasets
    if refs := provenance_refs(projection):
        yield from _hashed(projection, refs, reads=reads)
        if refs == published and len(refs) > 1:
            yield from _hashed(projection, _NO_SOURCE, reads=reads)
        return
    yield from _hashed(projection, _NO_SOURCE, reads=reads)
    if len(published) == 1:
        (read,) = published
    if read is not None and (not published or read in published):
        # A named dataset can fix a slot, which the projection then leaves out.
        facets = {
            **definition.get("facets", {}),
            "provenance": {"state": "value", "ref": read},
        }
        projection = canonical_projection({**definition, "facets": facets}, rules=enabled_rules())
        yield from _hashed(projection, frozenset({read}), reads=reads)


_NO_SOURCE: frozenset[str] = frozenset()


def _hashed(projection: Mapping[str, Any], refs: frozenset[str], *, reads: bool) -> Iterator[str]:
    """The name of what `projection` says when `refs` are the sources it names, whatever its party
    totals and its unit, and its twin when the dataset `reads` it."""
    stated = {
        key: value
        for key, value in projection.items()
        if key not in ("identity_version", "party_totals", "facets")
    }
    facets = projection.get("facets", {})
    if kept := {k: v for k, v in facets.items() if k not in ("provenance", "unit")}:
        stated["facets"] = kept
    text = json.dumps([stated, sorted(refs)], sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(text.encode()).hexdigest()[:32]
    yield _CONTENT + digest
    if reads:
        yield _READS + digest


def _version_1(identity: BaseIdentity) -> BaseIdentity:
    """`identity` as version 1 states it. A version 2 identity with no family has lost the slots
    version 1 states unbound, and a name does without them."""
    document = legacy_member_document(_document(identity))
    canonical = identity_core.build_projection(canonical_identity(get_index(), document))
    return BaseIdentity.model_validate(canonical)


def _families_of(
    query: Mapping[str, Any], sources: Collection[str]
) -> tuple[Family | None, Sequence[Family | None]]:
    """The family `/v2` reads the version 1 `query` in, None where that is not decided, and every
    one it can place it in, None alone where its measure has none. The import, which knows no
    `sources`, adds its family where it can choose one, and all of them only where a fresh read
    cannot choose either. One that changed since the import is there as each has it."""
    rules = enabled_rules()
    # A named provenance places the content by itself.
    if provenance_refs(query):
        sources = ()
    fresh = rules.mint_families(query, sources=sources)
    frozen = rules.baseline.families_for(query["shape"])
    read, imported = _placed(query, fresh, sources), _placed(query, frozen, ())
    chosen = [read] if read is not None else [*fresh]
    if imported is not None:
        chosen.append(imported)
    elif read is None:
        chosen += frozen
    return read, [each for at, each in enumerate(chosen) if each not in chosen[:at]] or [None]


def _dataset_read(first: BaseIdentity, sources: Collection[str]) -> str | None:
    """The dataset that the version 1 identity `first`, which names no provenance, reads: the one
    the code index elects, or that of `sources` where it does not decide the members. The election
    is the Datasets mint's (`index_family`)."""
    document = _document(first)
    if provenance_refs(document):
        return None
    if not isinstance(first.shape, IdentityShapePin):
        index = get_index()
        family = index_family(index, identity_family_query(index, document))
        if family is not None and family.provenance:
            return family.provenance
    return next(iter(sources)) if len(sources) == 1 else None


def _placed(
    query: Mapping[str, Any], families: tuple[Family, ...], sources: Collection[str]
) -> Family | None:
    """The one family of `families` that has the content of `query`, read from `sources`."""
    if not families:
        return None
    try:
        return select_family(
            dict(query), families, allow_composite=True, sources=frozenset(sources)
        )
    except FamilyUnplaced:
        return None


def _document(identity: BaseIdentity) -> dict[str, Any]:
    return identity.model_dump(mode="json", exclude_none=True)


__all__ = [
    "SUBJECT_MEMBERS",
    "UNNAMED",
    "content_names",
    "known_names",
    "lookup_names",
    "made_from_others",
    "read_names",
    "shares_no_subject",
    "stored_names",
    "subject_name",
    "version_2_ids",
    "withdrawn_names",
]
