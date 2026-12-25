"""A part's source scope as the region pipeline reads it.

A part's source mentions compile into a `SourceScope` before the pipeline runs
(`dfo_apis.search.scope.sources`). This module has what the pipeline reads from it. That is
the unbound-qualifier records that name the scope's sources in a refusal (`scope_records`),
the mark and warning of an excluding mention that removes nothing (`with_idle_exclusions`,
`idle_exclusion_warnings`, lifted where the mention withheld a composite the part was offered,
`with_withheld_composites`) and of an including mention that serves nothing of the answer
(`with_idle_inclusions`, `idle_inclusion_warnings`), and whether the scope allows a
provenance of the UN System Data Commons (`allows_un_system`), and on which flow axes an
answer counts or may count a code-index party (`parties_counted`, `parties_eligible`).
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from typing import TYPE_CHECKING, Literal

from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.measure_election import shape_listed_rows
from dfo_apis.search.families.values.measure_families import shape_datasets
from dfo_apis.search.models.doors.request import (
    SourceMention,
)
from dfo_apis.search.models.parts.asked import (
    AskedExclusion,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import (
    QUERY_QUALIFIER_DROPPED,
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
    """The unbound record of the source `ref`, under its label (`source_label`)."""
    label = source_label(ref)
    return ResolvedQualifier(
        text=label, named=[GraphRef(ref=ref, label=label)], slot=None, disposition="unbound"
    )


def _named_record(named: NamedSource) -> ResolvedQualifier:
    """The unbound record of a reference, or of a collection under its label with its
    members named."""
    members = named.members if isinstance(named, SourceCollection) else (named,)
    return ResolvedQualifier(
        text=named.label,
        named=[GraphRef(ref=member.ref, label=member.label) for member in members],
        slot=None,
        disposition="unbound",
    )


def scope_records(scope: SourceScope) -> tuple[ResolvedQualifier, ...]:
    """The unbound records naming the sources `scope` was compiled from: those its part
    includes when it names any (`SourceScope.named`), else those it excludes, less a
    mention that resolved to no source or is marked idle (`SourceScope.idle`), which
    limited no answer."""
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
    """`scope` with each excluding mention that removes nothing from a part that recalled
    `shapes` marked idle (`SourceScope.idle`). One mark decides both the warning that the
    exclusion was not applied (`idle_exclusion_warnings`) and that no refusal names it
    (`scope_records`).

    A mention whose words resolved to no source stands for no provenance, so it always
    removes nothing. Any other mention removes nothing when the provenances it stands for
    (`SourceScope.expansions`) may publish none of `shapes` (`_may_publish`): candidacy
    then keeps every shape it would keep without the mention, and no read of them meets a
    facet of those provenances. The mark stands unless the mention withholds a composite
    the part is offered (`with_withheld_composites`), which only the answer's scope shows."""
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
    """`scope` with no idle mark on an excluding mention that withheld a composite the part
    was offered: an option of the scope choices the part states (`stated`) is unavailable
    as `source_excluded`, naming a table one of whose members (`source_scope.read_provenances`)
    the mention removes (`SourceScope.removed`). The mention removed no recalled shape
    (`with_idle_exclusions`), but it changed what the part may read, so it is applied. A
    mention that could withhold a composite the part was not offered stays idle."""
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
    """One `query_qualifier_dropped` warning per excluding mention of `scope` marked idle
    (`with_idle_exclusions`), quoting the mention's words (`idle_exclusion_warning`)."""
    return [idle_exclusion_warning(words) for words in idle_exclusion_words(scope)]


def idle_exclusion_words(scope: SourceScope | None) -> list[str]:
    """The words of each excluding mention of `scope` marked idle, in posted order, which a
    part's `asked.exclusions` records (`models.AskedExclusion.idle_measure`)."""
    return _idle_words(scope, "exclude")


def with_idle_words(scope: SourceScope, words: Collection[str]) -> SourceScope:
    """`scope`, a part's as its question states it, with each excluding mention quoted by one of
    `words`, the idle ones of the part's answer (`idle_exclusion_words`), marked idle."""
    idle = frozenset(
        position
        for position, (mention, named) in enumerate(
            zip(scope.mentions, scope.references, strict=True)
        )
        if mention.polarity == "exclude" and _mention_words(mention, named) in words
    )
    return dataclasses.replace(scope, idle=idle)


def idle_exclusion_warning(words: str) -> Warning:
    """The `query_qualifier_dropped` warning that the exclusion `words` removed nothing, its
    `params` the quoted words (`{exclusion}`), as an organisation warning's quote them. An
    organisation can give or receive the money though it publishes none of the data."""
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


def asked_exclusion_warnings(
    spec: Spec, exclusions: Sequence[AskedExclusion], *, measure: str
) -> list[Warning]:
    """The warnings `spec`, a rebuilt part's answer reading `measure`, its measure_id
    (`engine.asked.measure_id`), states for the exclusions its question asked
    (`PartAsked.exclusions`), with no model call: one per mention that removed nothing from
    an answer of the same measure (`idle_exclusion_warning`), then one for the
    organisations the exclusions name that `spec` counts or may count as parties
    (`organisation_exclusion_warning`), which stands for the first of the same organisation."""
    idle = {
        normalise_source_text(e.phrase): e.idle_measure == measure
        for e in exclusions
        if e.idle_measure is not None
    }
    counts = [
        warning
        for exclusion in exclusions
        if exclusion.organisations
        and (
            warning := organisation_exclusion_warning(
                spec,
                phrase=exclusion.phrase,
                organisations=[(o.name, frozenset(o.parties)) for o in exclusion.organisations],
                idle=idle,
            )
        )
        is not None
    ]
    named = {
        normalise_source_text(name) for warning in counts for name in _organisations_of(warning)
    }
    alone = [
        e.phrase
        for e in exclusions
        if e.idle_measure == measure and normalise_source_text(e.phrase) not in named
    ]
    return [*map(idle_exclusion_warning, alone), *counts]


def _organisations_of(warning: Warning) -> list[str]:
    """The organisations an `organisation_exclusion_warning` names."""
    names = (warning.params or {}).get("organisations")
    return names if isinstance(names, list) else []


def with_article(name: str, phrase: str) -> str:
    """`name` with the article `phrase` writes before it: "the World Bank" from "excluding the
    World Bank", "IMF" from "excluding IMF"."""
    written = re.search(rf"\bthe\s+{re.escape(name)}(?!\w)", phrase, re.IGNORECASE)
    return f"the {name}" if written else name


def organisation_exclusion_warning(
    spec: Spec,
    *,
    phrase: str,
    organisations: Sequence[tuple[str, AbstractSet[str]]],
    idle: Mapping[str, bool],
) -> Warning | None:
    """The `query_qualifier_dropped` warning of the exclusion quoted as `phrase`, which left
    `organisations`, each by its name with its parties, out as a source, on `spec`, under
    its `spec_id`, naming those `spec` counts or may count as a party, each with the roles in `spec`'s flow family it is counted in or that may
    include it (`_role_nouns`). A reading counts an organisation where a total it binds is
    shown to have one of its parties (`parties_counted`), and may count it where it reads
    every party on an axis whose dataset publishes one (`parties_eligible`). Its `params`
    include the quoted phrase (`exclusion`), the organisations (`organisations`) and, in their
    order, each one's roles, " or "-joined (`roles`), and whether the reading counts it there
    or those roles may include it, "counted" or "eligible" (`evidence`): an organisation
    counted on one role and eligible on another is named twice, once with each. `idle` has the
    normalised name (`normalise_source_text`) of each organisation whose exclusion removed no data, with whether that holds for the data `spec`
    reads: the message says the exclusion was not applied to it, in place of saying it was left
    out as a source. None where
    `spec` counts none. The raw-text door and the dataset_resubmit door both state it, so a
    part rebuilt on another dataset identifies that dataset's roles."""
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
            if idle[normalise_source_text(name)]
            else f"the figure {includes} money of {shown}"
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
    """The noun of each of `axes` in `spec`'s flow family (`dfo_data_tools.platform.vocabulary.roles.role_wording`),
    as its `open_role` assumptions name it: a creditor in a debt answer, a provider in aid."""
    wording = role_wording(heading_for(spec).heading.family)
    return tuple(wording.noun(axis) for axis in axes)


def with_idle_inclusions(scope: SourceScope, served: frozenset[str]) -> SourceScope:
    """`scope` with each including mention none of whose provenances
    (`SourceScope.expansions`) is among `served`, the provenances that serve the part's
    answer (`answer_provenances`), marked idle (`SourceScope.idle`). Such a mention served nothing
    of the answer, so the part warns that it was not served (`idle_inclusion_warnings`)."""
    idle = frozenset(
        position
        for position, (mention, expansion) in enumerate(
            zip(scope.mentions, scope.expansions, strict=True)
        )
        if mention.polarity == "include" and expansion.isdisjoint(served)
    )
    return dataclasses.replace(scope, idle=scope.idle | idle)


def idle_inclusion_warnings(scope: SourceScope | None) -> list[Warning]:
    """One `query_qualifier_dropped` warning per including mention of `scope` marked idle
    (`with_idle_inclusions`), quoting the mention's words."""
    return [
        _dropped_warning(
            f'The requested source "{words}" was not served: no data in this answer comes from it.'
        )
        for words in _idle_words(scope, "include")
    ]


def answer_provenances(specs: Sequence[Spec]) -> frozenset[str] | None:
    """The provenances that serve `specs`: each provenance their identities bind as their
    source (`facets.provenance`, `spec_build.with_served_provenance`) and its dataset
    (`CodeIndex.dataset_of`), so a member's pin serves the dataset a mention expands to, and
    for a declared composite its component datasets too
    (`dfo_data_tools.indexes.code_index.model.composites.provenance_datasets`), so the OECD headline serves DAC1. `None`
    when one binds none, so what served it is unknown."""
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
    """The words of each mention of `scope` with `polarity` marked idle, in posted order."""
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
    """Whether one of `provenances`, datasets as a scope contains them
    (`SourceScope.expansions`), may publish `shape`, read as candidacy reads a shape's
    publishers (`phase_rank_bind._in_scope`): the datasets publishing its family
    (`shape_datasets`), else the datasets with the rows the index lists for its
    five-tuple (`shape_listed_rows`), else the datasets that the catalogue associates with
    one of its members (`Catalogue.variable_provenances`,
    `CodeIndex.dataset_of`). Where none of these is known, any dataset but one the index
    declares may, since a declared dataset publishes only the index's rows."""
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
    """The words a mention was posted with, else the label of what its ref names."""
    if mention.text is not None or named is None:
        return mention.text or ""
    return named.label


def allows_un_system(scope: SourceScope | None) -> bool:
    """Whether a part under `scope` may answer from the UN System Data Commons.
    Allow this without a scope or when the scope includes a provenance from that origin."""
    if scope is None:
        return True
    catalogue = current_catalogue()
    return any(
        row is not None and row.data_commons == UN_SYSTEM
        for row in map(catalogue.provenance, scope.provenances)
    )


_FLOW_AXES: tuple[RoleAxis, ...] = ("origin", "destination")


def parties_counted(spec: Spec, parties: AbstractSet[str]) -> tuple[RoleAxis, ...]:
    """The flow axes on which `spec`'s data is shown to count one of `parties`, code-index
    parties (`CodeIndex.parties`), in axis order. A dataset serving `spec` (`served_datasets`)
    must publish the party on the axis, and `spec` must bind there the party itself, a party
    above it (`CodeIndex.party_ancestors`), or a whole total whose marker in that dataset
    covers its class (`PartyRow.marker_over`), the total's declared composition: "ODA to
    Nigeria" from DAC2a binds Official Providers, Total, which contains IDA and IBRD, the World
    Bank's provider rows. The party's class is that of each kind it takes in the dataset
    (`PartyRow.kinds_over`, which reads a composite as its tables), and a marker with a year
    window applies only where the years `spec`'s data serve meet it (`_marker_holds`). An axis
    `spec` binds only other parties or totals without a marker that contains counts none, since
    the index cannot show the party is among what it reads. An entity the answer's read plan
    serves no point at on its role (`ResolvedSpec.unserved_entities`) binds nothing the data
    count, and its axis stays bound. An axis `spec` leaves open or binds nothing on may count
    a party, which `parties_eligible` reads."""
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
    """The flow axes on which `spec`'s data may count one of `parties`, in axis order: each
    axis `spec` leaves open (`identity.open_roles`: `"ODA to Nigeria by donor"`) or binds no
    entity on, which reads every party there, where a dataset serving `spec` publishes one of
    `parties` on that axis. The dataset's declaration makes the party eligible there. Neither
    the answer's rows nor a total's definition show the answer counts it (`parties_counted`).
    An axis bound only to an entity the read plan serves no point at is bound, and reads no
    party."""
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
    """The entities `spec` binds on each flow axis it binds, less those its read plan serves
    no point at (`ResolvedSpec.unserved_entities`), whose axis stays with no entity."""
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
    """Whether `marker` applies to `spec`. A marker without a window always applies.
    Otherwise the served years (`ResolvedStatVars.data_date_range`) must overlap
    the window. Without served years, the overlap is unknown."""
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
