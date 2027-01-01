"""What the region pipeline reads from a part's compiled `SourceScope`: refusal records, idle
mention warnings, UN eligibility and which parties an answer counts.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Collection, Iterable, Sequence
from collections.abc import Set as AbstractSet
from typing import TYPE_CHECKING, Literal

from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.measure_election import shape_listed_rows
from dfo_apis.search.families.values.measure_families import shape_datasets
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import (
    QUERY_QUALIFIER_DROPPED,
)
from dfo_apis.search.models.request import (
    SourceMention,
)
from dfo_apis.search.models.spec.scope import (
    PartScope,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.spec.trace import (
    ResolvedQualifier,
)
from dfo_apis.search.models.terms.grammar import (
    GraphRef,
)
from dfo_apis.search.models.terms.identity import (
    IdentityBindingSet,
    IdentityBindingValue,
)
from dfo_apis.search.render.heading import heading_for
from dfo_apis.search.retrieval.units.departures import (
    served_datasets,
)
from dfo_apis.search.scope.sources import (
    NamedSource,
    SourceCollection,
    SourceScope,
    normalise_source_text,
    read_provenances,
    source_label,
)
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.composites import provenance_datasets
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import WholeMarker
from dfo_data_tools.indexes.entity_resolution.pack.pack import organisations_named
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.origin_catalogue.tables.origins import UN_SYSTEM
from dfo_data_tools.platform.vocabulary.roles import RoleAxis, RoleNoun, role_key_axis, role_wording

if TYPE_CHECKING:
    pass


def source_record(ref: str) -> ResolvedQualifier:
    label = source_label(ref)
    return ResolvedQualifier(
        text=label, named=[GraphRef(ref=ref, label=label)], slot=None, disposition="unbound"
    )


def _named_record(named: NamedSource) -> ResolvedQualifier:
    members = named.members if isinstance(named, SourceCollection) else (named,)
    return ResolvedQualifier(
        text=named.label,
        named=[GraphRef(ref=member.ref, label=member.label) for member in members],
        slot=None,
        disposition="unbound",
    )


def scope_records(scope: SourceScope) -> tuple[ResolvedQualifier, ...]:
    """Records for the sources the part includes, else excludes, less mentions that limited no
    answer.
    """
    polarity = "include" if scope.named else "exclude"
    return tuple(
        _named_record(named)
        for position, (mention, named) in enumerate(
            zip(scope.mentions, scope.references, strict=True)
        )
        if mention.polarity == polarity and named is not None and position not in scope.idle
    )


def with_idle_exclusions(
    scope: SourceScope | None, shapes: Sequence[ShapeDraft]
) -> SourceScope | None:
    """`scope` with each excluding mention that removes nothing marked idle. One mark drives both
    the warning and its absence from refusals.
    """
    if scope is None:
        return None
    index = get_index()
    catalogue = current_catalogue()
    idle = frozenset(
        position
        for position, (mention, expansion) in enumerate(
            zip(scope.mentions, scope.expansions, strict=True)
        )
        if mention.polarity == "exclude"
        and not any(_may_publish(shape, expansion, index, catalogue) for shape in shapes)
    )
    return dataclasses.replace(scope, idle=idle)


def with_withheld_composites(scope: SourceScope, stated: Iterable[PartScope | None]) -> SourceScope:
    """Unmark an exclusion that withheld a composite the part was offered, since it changed what the
    part may read.
    """
    index = get_index()
    tables = {
        option.availability.detail["source"]
        for choices in stated
        if choices is not None
        for choice in choices.choices
        for option in choice.options
        if option.availability.code == "source_excluded"
    }
    if not tables or not scope.idle:
        return scope
    members = read_provenances(tables, code_index=index)
    applied = frozenset(position for position in scope.idle if scope.removed(position) & members)
    return dataclasses.replace(scope, idle=scope.idle - applied) if applied else scope


def idle_exclusion_warnings(scope: SourceScope | None) -> list[Warning]:
    return [idle_exclusion_warning(words) for words in idle_exclusion_words(scope)]


def idle_exclusion_words(scope: SourceScope | None) -> list[str]:
    return _idle_words(scope, "exclude")


def with_idle_words(scope: SourceScope, words: Collection[str]) -> SourceScope:
    idle = frozenset(
        position
        for position, (mention, named) in enumerate(
            zip(scope.mentions, scope.references, strict=True)
        )
        if mention.polarity == "exclude" and _mention_words(mention, named) in words
    )
    return dataclasses.replace(scope, idle=idle)


def idle_exclusion_warning(words: str) -> Warning:
    """An organisation can give or receive money though it publishes none of the data."""
    party = " Search did not take out any money it gives or receives."
    return Warning(
        code=QUERY_QUALIFIER_DROPPED,
        severity="degraded",
        message=(
            f'The requested exclusion "{words}" was not applied: no data this question reads '
            f"is published by it.{party if organisations_named(words) else ''}"
        ),
        params={"exclusion": words},
    )


def with_article(name: str, phrase: str) -> str:
    written = re.search(rf"\bthe\s+{re.escape(name)}(?!\w)", phrase, re.IGNORECASE)
    return f"the {name}" if written else name


def organisation_exclusion_warning(
    spec: Spec,
    *,
    phrase: str,
    organisations: Sequence[tuple[str, AbstractSet[str]]],
    idle: Collection[str],
) -> Warning | None:
    """The warning for an exclusion read as leaving an organisation out as a source, naming those
    `spec` counts or may count as a party. None where `spec` counts none.

    `idle` has the normalised names whose exclusion removed no data, which the message says was not
    applied.
    """
    read: list[tuple[str, tuple[RoleNoun, ...], bool]] = []
    for name, parties in organisations:
        if counted := parties_counted(spec, parties):
            read.append((name, _role_nouns(spec, counted), True))
        if eligible := parties_eligible(spec, parties):
            read.append((name, _role_nouns(spec, eligible), False))
    if not read:
        return None
    removed = [row for row in read if normalise_source_text(row[0]) not in idle]
    kept = list(dict.fromkeys(name for name, _, _ in read if normalise_source_text(name) in idle))
    said: list[str] = []
    if removed:
        names = " and ".join(dict.fromkeys(name for name, _, _ in removed))
        roles = " or ".join(dict.fromkeys(noun.plural for _, nouns, _ in removed for noun in nouns))
        each = " and ".join(
            f"this answer counts {name} among its {' or '.join(n.plural for n in nouns)}"
            if counted
            else f"this answer's {' or '.join(n.plural for n in nouns)} may include {name}"
            for name, nouns, counted in removed
        )
        said.append(
            f'The requested exclusion "{phrase}" left out {names} as a source of '
            f"data only: {each}, and search does not leave out {roles}."
        )
    for name in kept:
        includes = (
            "still includes"
            if (name, True) in {(n, c) for n, _, c in read}
            else "can still include"
        )
        shown = with_article(name, phrase)
        reason = (
            f"no data this question reads is published by {shown}, and the figure {includes} "
            "its money"
        )
        said.append(f'The requested exclusion "{phrase}" was not applied: {reason}.')
    return Warning(
        code=QUERY_QUALIFIER_DROPPED,
        severity="degraded",
        message=" ".join(said),
        spec_id=spec.spec_id,
        params={
            "exclusion": phrase,
            "organisations": [name for name, _, _ in read],
            "roles": [" or ".join(noun.singular for noun in nouns) for _, nouns, _ in read],
            "evidence": ["counted" if counted else "eligible" for _, _, counted in read],
        },
    )


def _role_nouns(spec: Spec, axes: Sequence[RoleAxis]) -> tuple[RoleNoun, ...]:
    wording = role_wording(heading_for(spec).heading.family)
    return tuple(wording.noun(axis) for axis in axes)


def with_idle_inclusions(scope: SourceScope, served: frozenset[str]) -> SourceScope:
    """Mark idle each including mention that served nothing of the answer."""
    idle = frozenset(
        position
        for position, (mention, expansion) in enumerate(
            zip(scope.mentions, scope.expansions, strict=True)
        )
        if mention.polarity == "include" and expansion.isdisjoint(served)
    )
    return dataclasses.replace(scope, idle=scope.idle | idle)


def idle_inclusion_warnings(scope: SourceScope | None) -> list[Warning]:
    return [
        _dropped_warning(
            f'The requested source "{words}" was not served: no data in this answer comes from it.'
        )
        for words in _idle_words(scope, "include")
    ]


def answer_provenances(specs: Sequence[Spec]) -> frozenset[str] | None:
    """The provenances serving `specs`, including a composite's component datasets. None when one
    binds none, so what served it is unknown.
    """
    bound: set[str] = set()
    for spec in specs:
        binding = (spec.definition.identity.facets or {}).get("provenance")
        if isinstance(binding, IdentityBindingValue):
            bound.add(binding.ref)
        elif isinstance(binding, IdentityBindingSet):
            bound.update(binding.refs)
        else:
            return None
    index = get_index()
    return frozenset(bound).union(
        map(index.dataset_of, bound), *(provenance_datasets(ref) for ref in bound)
    )


def _idle_words(scope: SourceScope | None, polarity: Literal["include", "exclude"]) -> list[str]:
    if scope is None:
        return []
    return [
        _mention_words(mention, named)
        for position, (mention, named) in enumerate(
            zip(scope.mentions, scope.references, strict=True)
        )
        if position in scope.idle and mention.polarity == polarity
    ]


def _dropped_warning(message: str) -> Warning:
    return Warning(code=QUERY_QUALIFIER_DROPPED, severity="degraded", message=message)


def _may_publish(
    shape: ShapeDraft, provenances: frozenset[str], index: CodeIndex, catalogue: Catalogue
) -> bool:
    """Whether any of `provenances` may publish `shape`, read as candidacy reads publishers. Where
    none is known, any dataset the index does not declare may, since a declared one publishes
    only its rows.
    """
    if datasets := shape_datasets(shape, index):
        return not provenances.isdisjoint(datasets)
    if listed := shape_listed_rows(shape, index):
        return any(not provenances.isdisjoint(row.datasets) for row in listed)
    known = frozenset(
        index.dataset_of(row.id)
        for sv in shape.sv_arc_facts or ()
        for row in catalogue.variable_provenances(sv)
    )
    if not known:
        return not provenances <= index.datasets.keys()
    return not provenances.isdisjoint(known)


def _mention_words(mention: SourceMention, named: NamedSource | None) -> str:
    if mention.text is not None or named is None:
        return mention.text or ""
    return named.label


def allows_un_system(scope: SourceScope | None) -> bool:
    if scope is None:
        return True
    catalogue = current_catalogue()
    return any(
        row is not None and row.data_commons == UN_SYSTEM
        for row in map(catalogue.provenance, scope.provenances)
    )


_FLOW_AXES: tuple[RoleAxis, ...] = ("origin", "destination")


def parties_counted(spec: Spec, parties: AbstractSet[str]) -> tuple[RoleAxis, ...]:
    """The flow axes on which `spec`'s data is shown to count one of `parties`.

    A bound party, a party above it or a whole total whose marker covers its class counts ("ODA to
    Nigeria" from DAC2a includes the World Bank's rows). Other bound parties or unmarked totals
    count none. An unserved bound entity keeps its axis bound.
    """
    index = get_index()
    datasets = served_datasets(spec)
    bound = _bound_parties(spec)
    open_roles = spec.definition.identity.open_roles or ()
    counted: list[RoleAxis] = []
    for axis, refs in bound.items():
        if axis in open_roles:
            continue
        for dcid in parties:
            row = index.parties.get(dcid)
            if row is None or not row.publishes(axis, datasets):
                continue
            above = {dcid, *index.party_ancestors(dcid)}
            if any(ref in above for ref in refs) or any(
                (total := index.parties.get(ref)) is not None
                and (marker := total.marker_over(dataset)) is not None
                and _marker_holds(marker, spec)
                and any(
                    row.class_of(kind) in marker.covers for kind in row.kinds_over(axis, (dataset,))
                )
                for ref in refs
                for dataset in datasets
                if row.publishes(axis, (dataset,))
            ):
                counted.append(axis)
                break
    return tuple(axis for axis in _FLOW_AXES if axis in counted)


def parties_eligible(spec: Spec, parties: AbstractSet[str]) -> tuple[RoleAxis, ...]:
    """The flow axes `spec` leaves open or unbound where a serving dataset publishes one of
    `parties`. Neither rows nor a total's definition show it is counted.
    """
    index = get_index()
    datasets = served_datasets(spec)
    bound = _bound_parties(spec)
    open_roles = spec.definition.identity.open_roles or ()
    return tuple(
        axis
        for axis in _FLOW_AXES
        if (axis in open_roles or axis not in bound)
        and any(
            (row := index.parties.get(dcid)) is not None and row.publishes(axis, datasets)
            for dcid in parties
        )
    )


def _bound_parties(spec: Spec) -> dict[RoleAxis, list[str]]:
    unserved = frozenset(spec.resolved.unserved_entities)
    bound: dict[RoleAxis, list[str]] = {}
    for entity in spec.resolved.entities:
        if (axis := role_key_axis(entity.role)) is None:
            continue
        refs = bound.setdefault(axis, [])
        if (entity.role, entity.ref) not in unserved:
            refs.append(entity.ref)
    return bound


def _marker_holds(marker: WholeMarker, spec: Spec) -> bool:
    """Without served years the overlap is unknown, so a windowed marker does not hold."""
    if marker.years is None:
        return True
    served = spec.resolved.stat_vars.data_date_range
    if served is None:
        return False
    years = [(date or "")[:4] for date in (served.start, served.end)]
    if not all(year.isdigit() for year in years):
        return False
    first, last = marker.years
    return int(years[0]) <= last and first <= int(years[1])
