"""The names of what a dataset contains, so a withdrawal under one id is seen under another.

`/v2` issues one version 1 content under different ids that no table links, so definitions are
compared by what they say: one name per family, without party totals or unit, as a figure wrong in
the source is wrong in each. A shared name means the same content. It is not transitive, so compare
pairs and never follow a name to a third definition. Every name and id hashes the subject (measure,
places, years, open roles), so different subjects share neither.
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
    member_query,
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
    MemberQuery,
    canonical_identity,
    index_family,
)
from dfo_data_tools.platform.telemetry.cloud_logging import log_event
from dfo_data_tools.platform.vocabulary.roles import axis_for_role

if TYPE_CHECKING:
    # Search imports this module, and loads no store while the Datasets surface is off.
    from dfo_apis.stores.database.v2_versions import KnownDataset

logger = logging.getLogger(__name__)

# `verify-compatible` asks a rollback image for this: a withheld content stays withheld in every
# unit. A forward deploy may not drop `dataset_ids`, which states that contents are compared.
HONOURS = "withdrawn_contents_in_every_unit"

_CONTENT, _READS, _SUBJECT = "content_", "reads_", "subject_"

SUBJECT_MEMBERS = ("shape", "entities", "requested_window", "open_roles")
_EVERY_SUBJECT = "every_subject_known"
"""Marks in `withdrawn_names` that every dataset's subject is known."""


def content_names(identity: BaseIdentity, *, sources: Collection[str] = ()) -> frozenset[str]:
    """The names of `identity`'s content, at least one. `sources` are the datasets read, where the
    code index elects none.

    Raises `IdentityError`, or `ReleaseNotBound` when no graph release is bound.
    """
    # A block admitting version 1 alone would refuse a version 2 identity.
    with admitting(2):
        return frozenset(_names(identity, sources))


def lookup_names(identity: BaseIdentity, *, sources: Collection[str] = ()) -> frozenset[str]:
    """A withdrawn dataset whose definition is gone is known by its id alone."""
    with admitting(2):
        return frozenset({identity_spec_id(identity), *_names(identity, sources)})


def stored_names(
    definition: bytes, version: str, *, sources: Collection[str] = ()
) -> frozenset[str]:
    """None for a dataset made from others, which is known by its id.

    Raises `IdentityError`, `ValueError` or `ReleaseNotBound`.
    """
    identity = _stored_identity(definition, version)
    return frozenset() if identity is None else content_names(identity, sources=sources)


def _stored_identity(definition: bytes, version: str) -> BaseIdentity | None:
    document = json.loads(definition)
    if "inputs" in document:
        return None
    projection = registry_projection(document, version)
    if isinstance(entities := projection.get("entities"), dict):
        projection = {**projection, "entities": _on_axes(entities)}
    with admitting(2):
        return BaseIdentity.model_validate(projection)


def _on_axes(entities: Mapping[str, Any]) -> Mapping[str, Any]:
    """`entities` keyed by flow axis, as Search keys them. Two roles on one axis keep their names."""
    keyed = {axis_for_role(role) or role: refs for role, refs in entities.items()}
    return keyed if len(keyed) == len(entities) else entities


def subject_name(identity: BaseIdentity) -> str:
    """The name of what `identity` is about, whatever its slots, facets, family and party totals."""
    stated = identity.model_dump(mode="json", exclude_none=True, include={*SUBJECT_MEMBERS})
    query = {"identity_version": identity_core.IDENTITY_VERSION, "slots": [], **stated}
    projection = project_v1(query, enabled_rules())
    subject = [projection.get(member) for member in SUBJECT_MEMBERS]
    text = json.dumps(subject, sort_keys=True, separators=(",", ":"))
    return _SUBJECT + hashlib.sha256(text.encode()).hexdigest()[:32]


def shares_no_subject(subjects: Collection[str], withdrawn: frozenset[str]) -> bool:
    """False when `withdrawn` does not tell every dataset's subject."""
    return _EVERY_SUBJECT in withdrawn and withdrawn.isdisjoint(subjects)


def known_names(dataset: KnownDataset, *, sources: Iterable[str] = ()) -> frozenset[str]:
    """Stored names plus those under the bound release, which can move a content to another family.

    Raises `ReleaseNotBound`.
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
    log_event(logger, logging.ERROR, "dataset_definition_unread", dataset=dataset, reason=reason)


def withdrawn_names(datasets: tuple[KnownDataset, ...]) -> frozenset[str]:
    """The ids and content names of withdrawn `datasets`, plus their subjects when all are known.
    Subjects are only for `shares_no_subject`.

    Raises `ReleaseNotBound`.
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
    """The subjects of all `datasets`, empty when one is unknown.

    A dataset with no definition takes the subject of one it shares a name with, since a name hashes
    the subject.
    """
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
    """`None` when the definitions do not tell the subject of every id. Datasets made from others
    and non-definition ids have none.
    """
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
    for _, definition in dataset.definitions:
        with suppress(ValueError):
            if "inputs" in json.loads(definition):
                return True
    return False


def version_2_ids(definition: Mapping[str, Any]) -> dict[str, str | None]:
    """The version 2 ids `/v2` gives a version 1 definition read as a new question, by family."""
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
    """The names that say what is read, so sharing one means reading the same source."""
    return frozenset(name for name in names if name.startswith(_READS))


UNNAMED = (identity_core.IdentityError, ValueError)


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
    draft = {**query, "identity_version": 2, "slots": list(query["slots"])}
    if family is not None:
        import_v1_slots(draft, family)
    return draft


def _named(
    definition: Mapping[str, Any], family: Family | None, read: str | None, *, reads: bool
) -> Iterator[str]:
    """A definition naming no source also gets the name it would have naming the dataset it reads."""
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
        facets = {
            **definition.get("facets", {}),
            "provenance": {"state": "value", "ref": read},
        }
        projection = canonical_projection({**definition, "facets": facets}, rules=enabled_rules())
        yield from _hashed(projection, frozenset({read}), reads=reads)


_NO_SOURCE: frozenset[str] = frozenset()


def _hashed(projection: Mapping[str, Any], refs: frozenset[str], *, reads: bool) -> Iterator[str]:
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
    """A version 2 identity with no family has lost the slots version 1 states unbound, and a name
    does without them.
    """
    document = member_query(_document(identity)).document
    canonical = identity_core.build_projection(canonical_identity(get_index(), document))
    return BaseIdentity.model_validate(canonical)


def _families_of(
    query: Mapping[str, Any], sources: Collection[str]
) -> tuple[Family | None, Sequence[Family | None]]:
    """The family `/v2` reads the query in, and every family it can be placed in."""
    rules = enabled_rules()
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
    """The election is the Datasets mint's."""
    document = _document(first)
    if provenance_refs(document):
        return None
    if not isinstance(first.shape, IdentityShapePin):
        index = get_index()
        family = index_family(index, MemberQuery(document).family_query(index))
        if family is not None and family.provenance:
            return family.provenance
    return next(iter(sources)) if len(sources) == 1 else None


def _placed(
    query: Mapping[str, Any], families: tuple[Family, ...], sources: Collection[str]
) -> Family | None:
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
