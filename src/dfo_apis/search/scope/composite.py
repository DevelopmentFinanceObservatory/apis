"""Composite answers in Search: the years a composite's components cover, and the Spec minted
as the composite it serves.

A composite identity binds a declared composite provenance (`dfo_data_tools.indexes.code_index.model.composites`): the
provider-inclusive total of a provider's bilateral flows and its imputed multilateral share
(stacked), or the OECD headline, net flows to 2017 and grant equivalents from 2018 (spliced).
The Datasets mint composes its frame from one read per component, keeping the years a stacked
composite serves for the frame's places (`dfo_data_tools.materialise.run.composite.stacked_years`). Search states
those years by the same rule from the request's coverage snapshot, in memory
(`dfo_data_tools.materialise.run.composite.read_component_years`), and counts each component's observation groups
under the part's places (`component_years`). The mint gets its years from source rows, so it
can serve newly published years before the snapshot and Search include them.

`CompositeMint` mints a Search answer's Spec as the composite (`spec_build.build_spec(composite=)`)
over the table identity's arguments (`dfo_data_tools.indexes.code_index.model.composites.table_identity`): its identity and
spec_id, its coverage over the composite's years, its headline, its open role axes, its `StatVar`
counts, its provenance facet naming the composite, its download facts (`composite_download`), and
one `Component` per component with the years it serves. The table identity's observation preview
reads one table, so the minted Spec includes none. The engine reads the composite's preview per
component and composes it (`compose_observations`, `search.engine.region.composite_answer`). One
method derives each field.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Collection, Generator, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import cast

from dfo_apis.search.families.identity_edit import open_within
from dfo_apis.search.families.series.licences import provenance_licence
from dfo_apis.search.families.values.bound_values import served_members
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import ROLE_SCOPE_DEFAULTED
from dfo_apis.search.models.spec.coverage import (
    CoverageExact,
    Headline,
    HeadlineYear,
    PartiesByYear,
)
from dfo_apis.search.models.spec.observations import (
    ObservationSeries,
    SpecObservations,
    omitted_observations,
)
from dfo_apis.search.models.spec.resolved_facts import (
    DownloadFacts,
    DownloadLicence,
    ResolvedFacet,
    ResolvedScope,
    RoleAxisFact,
)
from dfo_apis.search.models.spec.scope import (
    Component,
    OptionAvailability,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.entity import (
    ResolvedEntity,
)
from dfo_apis.search.models.terms.grammar import (
    BindingValue,
    ProvenanceRef,
    Slot,
    SlotValue,
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
)
from dfo_apis.search.models.terms.statvar import (
    DateRange,
    ResolvedStatVars,
)
from dfo_apis.search.models.terms.vocab import (
    EntityRoleKey,
    ObservationsOmissionReason,
    PreviewOrder,
)
from dfo_apis.search.render.observations import composite_facet_ref, provenance_refs
from dfo_apis.search.render.parts.role_scope_warning import role_scope_defaulted_message
from dfo_apis.search.render.phrases.labels import join_labels
from dfo_apis.search.scope.edits import follows_latest_year
from dfo_apis.search.scope.sources import read_provenances
from dfo_apis.search.scope.tables import ScopeFacts
from dfo_apis.stores.specs.runtime import legacy_member_document
from dfo_data_tools.indexes.binding.catalogue import bound_catalogue, pinned_reads, scoped_reads
from dfo_data_tools.indexes.code_index.model.composites import (
    DECLARED_COMPOSITES,
    ComponentIdentity,
    CompositeNotServable,
    component_identities,
    components_splice,
    components_sum,
    provenance_account,
    table_identity,
)
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.scope_conventions import RolePopulation
from dfo_data_tools.indexes.code_index.model.types import CompositeDeclaration
from dfo_data_tools.indexes.code_index.views.members import pinned_refs
from dfo_data_tools.indexes.code_index.views.party_kinds import PartySplit, party_split
from dfo_data_tools.indexes.origin_catalogue.serving.catalogue import Catalogue
from dfo_data_tools.indexes.series_coverage.coverage_types import (
    AXIS_COVERAGE_ROLES,
    COVERAGE_ROLE_AXES,
    BoundRoles,
    Role,
    YearCount,
)
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.reads.latest import HEADLINE_YEARS, elected_year
from dfo_data_tools.indexes.series_coverage.reads.series_years import (
    KeptYears,
    SeriesYears,
    groups_by_year,
    keeping,
    within_years,
    years_by_pair,
)
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, RoleNames
from dfo_data_tools.materialise.run.composite import (
    ComponentYears,
    bound_roles,
    component_reads,
    family_variables,
    read_component_years,
    spans,
    stacked_years,
    window_include,
)
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
)

logger = logging.getLogger(__name__)

_NO_POINTS: ObservationsOmissionReason = "observations_no_points"
"""The omission of a composite whose components read and found no point in their years."""


@dataclass(frozen=True, slots=True)
class YearCounts:
    """Counts of the family's observation groups by requested year. A year with no groups
    counts as zero. For a `latest` window, `latest` gives the elected year if there is one.
    `settled` means the index resolves the family, the requested window falls within the
    snapshot, and the snapshot has a row for each of the family's statistical variables.
    A zero count confirms absence only when coverage is settled."""

    counts: Mapping[int, int]
    latest: int | None = None
    settled: bool = False

    @property
    def held(self) -> frozenset[int]:
        """Years with a positive count."""
        return frozenset(year for year, count in self.counts.items() if count > 0)


def component_years(identity: Mapping[str, object], *, facts: ScopeFacts) -> YearCounts:
    """Count the family's observation groups for `identity`'s bound places by requested year
    (`dfo_data_tools.indexes.code_index.views.members.index_family`) in `facts`' coverage
    snapshot: every year of a range, clipped to the years the snapshot represents, and every
    year up to its build year for an `all` or `latest` window, less the excluded years its
    window does not opt in to (`window_include`), as a mint of it cuts them. A `latest`
    window also elects the year a read of it serves (`dfo_data_tools.indexes.series_coverage.reads.latest.elected_year`).
    Empty for a family
    the index does not decide, or one whose named dataset does not publish it. An identity
    that pins provenances reads under them, within the caller's source scope
    (`_pinned_reads`). A composite's component read clears that scope first
    (`dfo_data_tools.indexes.binding.catalogue.pinned_reads`), as a mint of it reads its rows. Read once per
    identity and source scope for one `facts`."""
    key = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return facts.remembered(key, lambda: pinned_component_years(identity, facts=facts))


def pinned_component_years(identity: Mapping[str, object], *, facts: ScopeFacts) -> YearCounts:
    with _pinned_reads(identity, facts.index):
        return _counted_years(identity, facts=facts)


def _counted_years(identity: Mapping[str, object], *, facts: ScopeFacts) -> YearCounts:
    coverage = facts.coverage.index
    variables = family_variables(facts.index, identity)
    if not variables:
        return YearCounts(counts={})
    window = cast("Mapping[str, object]", identity.get("requested_window") or {"kind": "all"})
    first, last = _years_asked(window, coverage)
    if first > last:
        return YearCounts(counts={})
    counts = coverage.series_by_year(
        variables=variables,
        bound=bound_roles(identity),
        first_year=first,
        last_year=last,
        include=window_include(identity),
    )
    latest = elected_year(counts) if window.get("kind") == "latest" else None
    settled = all(coverage.covers(variable) for variable in variables)
    return YearCounts(counts=counts, latest=latest, settled=settled)


def donor_years(
    identity: Mapping[str, object], *, facts: ScopeFacts
) -> Mapping[str, frozenset[int]]:
    """List each named provider's years with data for the family, using the same window and
    coverage snapshot as `component_years`. Scan once per identity and source scope,
    applying any provenance pins within that scope (`_pinned_reads`). Omit providers with no data."""
    key = "donor_years:" + json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return facts.remembered(key, lambda: _donor_years(identity, facts=facts))


def _donor_years(
    identity: Mapping[str, object], *, facts: ScopeFacts
) -> Mapping[str, frozenset[int]]:
    with _pinned_reads(identity, facts.index):
        return _held_by_donor(identity, facts=facts)


def _pinned_reads(
    identity: Mapping[str, object], index: CodeIndex
) -> AbstractContextManager[object]:
    """Binds the caller's catalogue narrowed to the provenances `identity` pins, within its
    source scope (`dfo_data_tools.indexes.binding.catalogue.scoped_reads`), as a plain pinned table reads under a
    part's scope. It binds nothing where `identity` pins none. A composite's component reads run under
    `dfo_data_tools.indexes.binding.catalogue.pinned_reads(None)` first, so there the pins replace the part's
    scope."""
    return scoped_reads(_pins(identity, index))


def _held_by_donor(
    identity: Mapping[str, object], *, facts: ScopeFacts
) -> Mapping[str, frozenset[int]]:
    coverage = facts.coverage.index
    variables = family_variables(facts.index, identity)
    if not variables:
        return {}
    window = cast("Mapping[str, object]", identity.get("requested_window") or {"kind": "all"})
    first, last = _years_asked(window, coverage)
    if first > last:
        return {}
    found = coverage.series_years(
        variables=variables,
        bound=bound_roles(identity),
        first_year=first,
        last_year=last,
        include=window_include(identity),
    )
    if found is None:
        return {}
    epoch = coverage.horizon.epoch_year
    held: dict[str, set[int]] = {}
    for (_variable, _recipient, donor), bits in zip(found.keys(), found.year_bits(), strict=True):
        held.setdefault(donor, set()).update(
            epoch + offset for offset in range(bits.bit_length()) if bits >> offset & 1
        )
    return {donor: frozenset(years) for donor, years in held.items()}


def _years_asked(window: Mapping[str, object], coverage: CoverageIndex) -> tuple[int, int]:
    """The first and last year `window` asks for, inside the years `coverage` represents and
    not after its build year."""
    horizon = coverage.horizon
    last = horizon.max_year
    if coverage.build_year is not None:
        last = min(last, coverage.build_year)
    first = horizon.epoch_year
    if window.get("kind") == "range":
        start = cast("int | None", window.get("start_year"))
        end = cast("int | None", window.get("end_year"))
        first = first if start is None else max(first, start)
        last = last if end is None else min(last, end)
    return first, last


def table_document(identity: BaseIdentity, index: CodeIndex) -> dict[str, object] | None:
    """`identity` as the document a reader of one table's family reads
    (`dfo_data_tools.indexes.code_index.model.composites.table_identity`): itself, or the identity a composite's option was
    set on. None for a composite whose components cannot be derived."""
    try:
        return dict(
            table_identity(
                index, legacy_member_document(identity.model_dump(mode="json", exclude_none=True))
            ).identity
        )
    except CompositeNotServable:
        return None


def excluded_component(ref: str, index: CodeIndex, excluded: frozenset[str]) -> str | None:
    """The table of the first component of composite `ref` (`CodeIndex.composite`) one of
    whose members (`source_scope.read_provenances`) is in `excluded`, the member provenances
    a part's source mentions exclude (`PartFacts.excluded`), None when none is or `ref`
    names no composite. Every component is required, so a composite reading an excluded
    table is not offered. Each component reads with no source scope but its pin
    (`served_components`), which would bring the excluded table back."""
    declaration = index.composite(ref) if excluded else None
    if declaration is None:
        return None
    return next(
        (
            recipe.dataset
            for recipe in declaration.components
            if read_provenances({recipe.dataset}, code_index=index) & excluded
        ),
        None,
    )


def composite_exclusions(excluded: frozenset[str], index: CodeIndex) -> list[str]:
    """The provenances of `excluded` that are members of a component table of a composite
    `index` serves, sorted. These are all that `excluded_component` reads of a part's
    exclusions, so a dataset_resubmit entry echoing them
    (`ResubmitIdentityEntry.excluded_sources`) withholds what the part's search
    withheld."""
    components = {
        member
        for ref in DECLARED_COMPOSITES
        if (declaration := index.composite(ref)) is not None
        for recipe in declaration.components
        for member in read_provenances({recipe.dataset}, code_index=index)
    }
    return sorted(excluded & components)


def excluded_availability(ref: str, facts: ScopeFacts) -> OptionAvailability | None:
    """The availability of an option binding composite `ref` on a part whose source mentions
    exclude one of its component tables (`excluded_component`, `PartFacts.excluded`):
    unavailable, `source_excluded`, with `source` naming the table. None when they exclude
    none. The provider and measure-basis rules read it before any coverage, so the option is
    withheld with no window, even where the part contains it."""
    source = excluded_component(ref, facts.index, facts.part.excluded)
    if source is None:
        return None
    return OptionAvailability(
        status="unavailable", code="source_excluded", detail={"source": source}
    )


@dataclass(frozen=True, slots=True)
class ServedComponent:
    """One component, its observation-group counts per year for the part's places, the years
    it serves in the composite within its recipe's periods, and the statistical variables a mint
    of it serves (None when the index does not settle them). `elected` is the year a
    composite under a `latest` window elects, the latest year any of its components serves,
    and None for any other window. `kept` gives the years a conversion keeps of each
    observation group's rows (`ScopeFacts.kept_years`), which `years`, `served` and every
    count of the component's groups read, and None where it leaves no row out."""

    component: ComponentIdentity
    years: YearCounts
    served: frozenset[int]
    members: frozenset[str] | None
    elected: int | None = None
    kept: KeptYears | None = None

    @property
    def preview_years(self) -> frozenset[int]:
        """The years the component's preview reads rows in, the years it serves or,
        under a `latest` window, the year the composite elects (`elected`) alone where it is
        one of them. Empty when it previews no year, and then it is not read."""
        return self.served if self.elected is None else self.served & {self.elected}


def served_components(
    identity: Mapping[str, object], *, facts: ScopeFacts
) -> list[ServedComponent]:
    """Each component of composite `identity` with the years it serves, as the mint composes
    them (`dfo_data_tools.materialise.run.composite`). A stacked composite's years follow the mint's rule
    (`stacked_years`) over the coverage snapshot: every component's table covers them, and
    every component that treats a missing row as unknown has data for some of its places
    in those years. The mint gets those years from source rows, which may be newer than
    the snapshot. Every component reads with no source scope but the
    provenances its identity pins (`dfo_data_tools.indexes.binding.catalogue.pinned_reads`), whatever scope the caller reads under,
    so a part's scope build and its composite answer
    (`region.composite_answer.composite_served`) read the tables the mint reads. In them, a
    component serves its years with data. A zero-filling component
    (`ComponentRecipe.zero_absent`) serves every year with data from any component, filling
    its missing cells with zeros. A spliced component serves its years with data within its
    recipe's periods, so under a `latest` window, which its identity passes unclipped
    (`dfo_data_tools.indexes.code_index.model.composites.component_identities`), it serves no year after its period
    ends. Under a `latest` window either kind elects the latest year any component serves
    (`ServedComponent.elected`), and a member with no data in that year serves nothing.
    Where `facts` reads the composite's conversion (`ScopeFacts.kept_years`), a component's
    years with data are those with a row the conversion keeps, as the mint composes the
    converted rows.
    Raises `dfo_data_tools.indexes.code_index.model.composites.CompositeNotServable` as
    `component_identities` does, and `ValueError` for an identity that binds no
    composite."""
    identity = legacy_member_document(identity)
    components = component_identities(facts.index, identity)
    if components is None:
        raise ValueError("the identity binds no composite provenance")
    with pinned_reads(None):
        return _served(identity, components, facts=facts)


def elected_components(identity: BaseIdentity, *, facts: ScopeFacts) -> list[ServedComponent]:
    """`served_components` of composite `identity`, over the one year its build elects where it
    follows the latest year (`follows_latest_year`): the year `elected_year` gives over the
    observation groups of its one component, counted before any conversion, as a build elects
    before it converts."""
    document = identity.model_dump(mode="json", exclude_none=True)
    if follows_latest_year(identity, identity_version=facts.identity_version):
        (line,) = served_components(document, facts=replace(facts, kept_years=None))
        year = elected_year({year: line.years.counts.get(year, 0) for year in line.served})
        if year is not None:
            document["requested_window"] |= {"kind": "range", "start_year": year, "end_year": year}
    return served_components(document, facts=facts)


def unconverted_components(identity: BaseIdentity, facts: ScopeFacts) -> list[ServedComponent]:
    """The components composite `identity` would serve with no conversion
    (`elected_components`)."""
    return elected_components(identity, facts=replace(facts, kept_years=None))


def _served(
    identity: Mapping[str, object], components: Sequence[ComponentIdentity], *, facts: ScopeFacts
) -> list[ServedComponent]:
    kept = {
        component.role: facts.kept_years(component) if facts.kept_years is not None else None
        for component in components
    }
    counted = [
        (component, _converted_years(component, kept[component.role], facts=facts))
        for component in components
    ]
    if _declaration(facts.index, identity).kind == "stacked":
        covered = stacked_years(
            _read_years(c, facts=facts)
            if kept[c.role] is None or c.recipe.zero_absent
            else replace(_read_years(c, facts=facts), held=years.held)
            for c, years in counted
        )
        held_by_any = frozenset[int]().union(*(years.held for _, years in counted))
        served = [
            (c, years, covered & (held_by_any if c.recipe.zero_absent else years.held))
            for c, years in counted
        ]
    else:
        served = [(c, years, years.held) for c, years in counted]
    served = [(c, years, _in_periods(c, held)) for c, years, held in served]
    window = cast("Mapping[str, object]", identity.get("requested_window") or {"kind": "all"})
    every = frozenset[int]().union(*(years for _, _, years in served))
    elected = max(every) if window.get("kind") == "latest" and every else None
    return [
        ServedComponent(c, years, held, _members(c), elected, kept[c.role])
        for c, years, held in served
    ]


def _converted_years(
    component: ComponentIdentity, kept: KeptYears | None, *, facts: ScopeFacts
) -> YearCounts:
    """`component_years` of `component`, counting only the groups whose rows of a year `kept`
    keeps."""
    years = component_years(component.identity, facts=facts)
    if kept is None or not years.held:
        return years
    with _pinned_reads(component.identity, facts.index):
        found = _component_groups(
            component, family_variables(facts.index, component.identity), years.counts, facts=facts
        )
    horizon = facts.coverage.index.horizon
    converted = None if found is None else keeping(found, kept, horizon=horizon)
    counts = dict.fromkeys(years.counts, 0)
    if converted is not None:
        counts.update(groups_by_year(converted, horizon=horizon))
    latest = elected_year(counts) if years.latest is not None else None
    return replace(years, counts=counts, latest=latest)


def _component_groups(
    component: ComponentIdentity,
    variables: Iterable[str],
    years: Collection[int],
    *,
    facts: ScopeFacts,
) -> SeriesYears | None:
    """The observation groups of `variables` at `component`'s places in the span of `years`,
    with the years each has data in before any conversion, under the caller's source scope.
    Read once for one `facts` (`ScopeFacts.remembered`)."""
    members = sorted(variables)
    first, last = min(years), max(years)
    key = "groups:" + json.dumps([component.identity, members, first, last], sort_keys=True)
    return facts.remembered(
        key,
        lambda: facts.coverage.index.series_years(
            variables=members,
            bound=bound_roles(component.identity),
            first_year=first,
            last_year=last,
            include=window_include(component.identity),
        ),
    )


def _in_periods(component: ComponentIdentity, years: frozenset[int]) -> frozenset[int]:
    """`years` within `component`'s recipe periods, all of them where it declares none."""
    periods = component.recipe.periods
    return years if periods is None else frozenset(y for y in years if periods.holds(y))


def _read_years(component: ComponentIdentity, *, facts: ScopeFacts) -> ComponentYears:
    """The years `component` reads in `facts`' coverage snapshot
    (`dfo_data_tools.materialise.run.composite.read_component_years`), read once per identity for one
    `facts`."""
    key = f"years:{component.role}:" + json.dumps(
        component.identity, sort_keys=True, separators=(",", ":")
    )
    return facts.remembered(
        key, lambda: read_component_years(facts.index, facts.coverage.index, component)
    )


def _members(component: ComponentIdentity) -> frozenset[str] | None:
    """The statistical variables a Datasets mint of `component` serves (`bound_values.served_members`)."""
    return served_members(BaseIdentity.model_validate(component.identity))


def _declaration(index: CodeIndex, identity: Mapping[str, object]) -> CompositeDeclaration:
    """The composite `identity`'s provenance facet binds, which `index` serves."""
    facets = cast("Mapping[str, Mapping[str, object]]", identity.get("facets") or {})
    ref = cast(str, facets["provenance"]["ref"])
    declaration = index.composite(ref)
    assert declaration is not None
    return declaration


def compose_observations(
    served: Sequence[ServedComponent], reads: Sequence[SpecObservations | None]
) -> SpecObservations:
    """The composite's observation preview, composed from each component's preview as
    the mint composes its frame (`dfo_data_tools.materialise.run.composite`).

    `reads` has each component's preview in `served`'s order, None for a component with
    no read (one serving no year, no definite answer, a failed resolve, or one past the
    deadline). Each component's preview reads rows in its preview years alone
    (`component_preview`). Concatenate `series` and sum `total_obs` from previews with a
    nonempty `series` list and no omission. The composite's coverage excludes zero fills,
    so the preview omits those rows. Set `truncated` if any contributing preview was
    truncated, and keep `order` if the contributing previews agree. It serves a continuation
    (`SpecObservations.continued`) when a component's read does, serves none when every
    component previewing a year read and serves none, and states nothing of one otherwise,
    when a read is lost and no other states one.

    An empty `series` list omits the preview with `observations_no_points` when every component
    serving a year read and did not find any point in the years it serves. Else the first omission
    (in component order) of another reason a component's preview includes; else, when a
    component serving a year has no read, `observations_probe_failed`. A component
    previewing no year (`ServedComponent.preview_years`) is not read, so it bears on none of
    these."""
    series: list[ObservationSeries] = []
    total = 0
    truncated = False
    orders: set[PreviewOrder | None] = set()
    for read in reads:
        if read is None or read.omitted is not None or not read.series:
            continue
        series.extend(read.series)
        total += read.total_obs
        truncated = truncated or read.truncated
        orders.add(read.order)
    previewed = [read for item, read in zip(served, reads, strict=True) if item.preview_years]
    continued = (
        True
        if any(read is not None and read.continued for read in reads)
        else False
        if all(read is not None and read.continued is False for read in previewed)
        else None
    )
    if series:
        order = next(iter(orders)) if len(orders) == 1 else None
        composed = SpecObservations(
            series=series, total_obs=total, truncated=truncated, order=order
        )
        return composed.stating_continued(continued)
    return _composite_omission(previewed).stating_continued(continued)


def component_spec_id(item: ServedComponent) -> str:
    """The spec_id of the identity `item`'s preview resolves (`component_preview`), its window
    included, with each role bound to a population open within its members
    (`identity_edit.open_within`), as `resubmit.resolve_spec_resubmit` resolves it."""
    document, _years = component_preview(item)
    return resolved_spec_id(BaseIdentity.model_validate(document), item.component.populations)


def resolved_spec_id(identity: BaseIdentity, populations: Mapping[str, RolePopulation]) -> str:
    """The spec_id of `identity` posted with `populations`, as `resubmit.resolve_spec_resubmit`
    resolves it: each role `populations` lists open within its members
    (`identity_edit.open_within`), which leaves an identity already open as it is."""
    opened, _within = open_within(identity, populations)
    return identity_spec_id(opened)


def component_preview(item: ServedComponent) -> tuple[dict[str, object], frozenset[int]]:
    """The identity `item`'s preview reads and the years it reads rows in
    (`ServedComponent.preview_years`).

    The component's identity and window use the same facet election and window checks as
    the Datasets mint. Its read plan then reads rows over the span of the years while every
    election keeps that window (`read_plan.read_in_years`), and keeps the points in the
    years alone, so its preview shows points only in those years. Its counts follow
    the span of the served years and are exact when the served years are contiguous. A
    composite whose `latest` window no mint serves previews the year it elects
    (`ServedComponent.elected`): each component serving that year reads it alone as a
    range, so every component plan reads a range or every date."""
    identity = dict(item.component.identity)
    if item.elected is not None:
        identity["requested_window"] = {
            "kind": "range",
            "start_year": item.elected,
            "end_year": item.elected,
        }
    return identity, item.preview_years


def _composite_omission(reads: Sequence[SpecObservations | None]) -> SpecObservations:
    """Choose the composite preview's omission reason from `reads`, the previews of
    components that serve a year (`compose_observations`)."""
    if all(
        read is not None and (read.omitted is None or read.omitted.reason == _NO_POINTS)
        for read in reads
    ):
        dispatched = sum(_dispatched(read) for read in reads if read is not None)
        return omitted_observations(
            _NO_POINTS,
            f"the composite's components read {dispatched} (stat_var, role_tuple) pairs and "
            "found no point in the years each component serves.",
            dispatched=dispatched,
            empty=dispatched,
            hard_failed=0,
            facet_rejected=0,
        )
    own = next(
        (
            read.omitted
            for read in reads
            if read is not None and read.omitted is not None and read.omitted.reason != _NO_POINTS
        ),
        None,
    )
    if own is not None:
        return SpecObservations(series=[], total_obs=0, truncated=False, omitted=own)
    return omitted_observations(
        "observations_probe_failed",
        "a component of the composite was not read; Spec.resolved.observations holds no series.",
    )


def _dispatched(read: SpecObservations) -> int:
    """Count the pairs a component's preview dispatched from its `series` list or its
    `observations_no_points` omission states."""
    if read.omitted is None:
        return len(read.series)
    return read.omitted.dispatched or 0


@dataclass(frozen=True, eq=False)
class CompositeMint:
    """What `spec_build.build_spec` mints a Spec as the composite `identity` from: its
    identity and `spec_id`, its components with the years each serves
    (`elected_components`), the part's `facts`, and the request's `catalogue`, which its
    provenance facet and download licence read (`ComponentReads.catalogue`), else the bound
    one.

    Each method that `build_spec` reads a field from returns the composite's value of it in
    place of the table identity's answer (`dfo_data_tools.indexes.code_index.model.composites.table_identity`), from that
    answer's value where the field derives from it. Of the slots only the when slot changes
    (`slots`). Every other field, the entities and the stated members among them, is the
    table identity's. The composite reads the same places, and the statistical variables of
    every component (`variables`), where the table identity's answer names its own table's
    alone."""

    identity: BaseIdentity
    spec_id: str
    served: tuple[ServedComponent, ...]
    facts: ScopeFacts
    catalogue: Catalogue | None = None
    # The identity the answer's rows were read for, the composite's table identity, posted or
    # with its population roles already open (`resolved_spec_id` hashes both alike), and the
    # roles it binds to a population (`ResubmitIdentityPayload.populations`). None where the
    # minter read no separate table, as with a same-shape merge.
    read: BaseIdentity | None = None
    read_populations: Mapping[str, RolePopulation] = field(default_factory=dict)
    # The year counts read for the headline and the years beside it (`_headline_years`).
    _read: dict[tuple[_ReadKey, tuple[str, ...]], dict[int, YearCount | None]] = field(
        default_factory=dict, init=False, repr=False
    )

    @cached_property
    def declaration(self) -> CompositeDeclaration:
        """The composite `identity`'s provenance facet binds."""
        return _declaration(
            self.facts.index, self.identity.model_dump(mode="json", exclude_none=True)
        )

    @cached_property
    def table_components(self) -> tuple[tuple[str, frozenset[int]], ...]:
        """The spec_id and preview years (`ServedComponent.preview_years`) of each component
        previewing a year whose preview resolves the read the answer made (`read`). The
        identity the component's preview resolves hashes to the read's, both with their
        population roles open (`component_spec_id`, `resolved_spec_id`), window included, and
        the component reads within the same populations (`read_populations`). Empty where the
        answer did not make any separate read. A component the hash does not settle is none of
        them. Hashed once per mint, where `spec_build.build_spec` mints it, off the event
        loop."""
        if self.read is None:
            return ()
        populations = dict(self.read_populations)
        read_id = resolved_spec_id(self.read, populations)
        return tuple(
            (read_id, item.preview_years)
            for item in self.served
            if item.preview_years
            and dict(item.component.populations) == populations
            and component_spec_id(item) == read_id
        )

    @cached_property
    def years(self) -> list[int]:
        """The years some component serves, in order."""
        return sorted({year for item in self.served for year in item.served})

    @cached_property
    def served_in_every_year(self) -> Sequence[ServedComponent]:
        """The components with the years each serves once the window is removed, read from the
        coverage snapshot in memory. `served` where the identity asks for every year."""
        if self.identity.requested_window.kind == "all":
            return self.served
        document = self.identity.model_dump(mode="json", exclude_none=True)
        with self._reading():
            return served_components(
                {**document, "requested_window": {"kind": "all"}}, facts=self.facts
            )

    @cached_property
    def counted_beside(self) -> Sequence[ServedComponent]:
        """`served_in_every_year`, with the held-back years the identity's window opts in to
        (`window_include`), so a year the headline counts under them is counted alike."""
        document = self.identity.model_dump(mode="json", exclude_none=True)
        include = sorted(window_include(document))
        if self.identity.requested_window.kind == "all" or not include:
            return self.served_in_every_year
        with self._reading():
            return served_components(
                {**document, "requested_window": {"kind": "all", "include": include}},
                facts=self.facts,
            )

    @cached_property
    def window(self) -> TimeWindow | None:
        """The window the served years span, None where no component serves a year."""
        years = self.years
        return TimeWindow(start_year=years[0], end_year=years[-1]) if years else None

    def coverage(self) -> CoverageExact:
        """Count each component's observation groups by served year within `window`."""
        observations = sum(
            item.years.counts.get(year, 0) for item in self.served for year in item.served
        )
        return CoverageExact(
            has_data=observations > 0, observation_count=observations, window=self.window
        )

    def headline(self, stated: Headline | None) -> Headline | None:
        """The composite's headline (`_headline`), naming `stated`'s window."""
        with self._reading():
            counted = _headline_years(
                self.served,
                self.years[: -HEADLINE_YEARS - 1 : -1],
                facts=self.facts,
                read=self._read,
            )
        return _headline(counted, stated)

    def recent_parties(self) -> PartiesByYear | None:
        """The parties with data on each flow axis in each of three calendar years, over every
        member of every component with the window removed: the years ending at the newest they
        serve for a `latest` window, and at the newest the composite serves for any other. A
        year no component serves has no entry. None where the snapshot does not settle a
        component's members, whose parties no count has."""
        beside = self.counted_beside
        if not all(item.years.settled and item.members is not None for item in beside):
            return None
        latest = self.identity.requested_window.kind == "latest"
        end = max(
            (year for item in (beside if latest else self.served) for year in item.served),
            default=None,
        )
        if end is None:
            return {}
        with self._reading():
            counted = _headline_years(
                beside, range(end, end - HEADLINE_YEARS, -1), facts=self.facts, read=self._read
            )
        return {
            year.year: {
                COVERAGE_ROLE_AXES[role]: frozenset(held) for role, held in year.parties.items()
            }
            for year in counted
        }

    def parties(self, axis: RoleAxis) -> list[str] | None:
        """Return the parties and residual members on `axis` across the components' served
        years and bound places (`served_parties`). Exclude totals as in `party_split`
        and sort by ref, as in a table answer's scope. These are the members of the scope
        `open_axes` states. None where the snapshot cannot list some serving component's
        parties (`lists_parties`)."""
        split = self.party_split(axis)
        return None if split is None else sorted((*split.parties, *split.residuals))

    def party_split(self, axis: RoleAxis) -> PartySplit | None:
        """The members `parties(axis)` lists, split into parties and residual members as
        `dfo_data_tools.indexes.code_index.views.party_kinds.party_split` splits them in the components' datasets. Its counts are
        those of each `RoleAxisFact` `open_axes` states, and its party count the one the
        `role_scope_defaulted` warning states (`role_scope_warnings`). None where they
        cannot be listed."""
        held = self._held_parties
        if held is None:
            return None
        return party_split(
            held[AXIS_COVERAGE_ROLES[axis]],
            axis=axis,
            parties=self.facts.index.parties,
            datasets=self.datasets,
        )

    @cached_property
    def datasets(self) -> list[str]:
        """The component tables, by ref."""
        return [recipe.dataset for recipe in self.declaration.components]

    @cached_property
    def role_names(self) -> dict[str, str]:
        """The roles the components' statistical variables declare by axis, as the coverage snapshot
        names them (`CoverageIndex.role_names`), from the first served `StatVar` it names.
        Empty where it names none."""
        names = self.facts.coverage.index.role_names
        for item in self.served:
            for sv in sorted(item.members or ()):
                if (held := names.get(sv)) is not None:
                    by_axis = {"origin": held.donor, "destination": held.recipient}
                    return {axis: role for axis, role in by_axis.items() if role is not None}
        return {}

    @cached_property
    def _held_parties(self) -> dict[Role, frozenset[str]] | None:
        coverage = self.facts.coverage.index
        with self._reading():
            unlisted = [
                item for item in self.served if item.served and not lists_parties(item, coverage)
            ]
            if unlisted:
                logger.warning(
                    "composite %s keeps the open axes of its table read: the snapshot cannot "
                    "list the parties of %s",
                    self.declaration.provenance,
                    ", ".join(item.component.recipe.dataset for item in unlisted),
                )
                return None
            return served_parties(self.served, self.facts)

    def open_axes(
        self, scope: ResolvedScope | None, facts: list[RoleAxisFact] | None
    ) -> tuple[ResolvedScope | None, list[RoleAxisFact] | None]:
        """`scope` and `facts`, the table identity's answer's open role axes, over every
        component: the scope lists, and each counted fact counts, `parties` of its axis. A
        stacked composite's imputed line can cover recipients outside its bilateral line, which
        the table identity's answer, reading the bilateral table alone, leaves out. A
        member the answer listed keeps its label and type, and a member from another component gets its label from the code index. Both stand where the answer does not leave any axis
        open, and where the snapshot cannot list the parties, which `parties` logs, since
        the answer then counts the table identity's parties alone."""
        if (scope is None and not facts) or self._held_parties is None:
            return scope, facts
        counted = facts and [
            fact.counting(split)
            if fact.member_count is not None and (split := self.party_split(fact.role)) is not None
            else fact
            for fact in facts
        ]
        if scope is None or scope.axis == "observationAbout":
            return scope, counted
        listed = {member.ref: member for member in scope.members}
        parties = self.facts.index.parties
        members = [
            listed.get(dcid)
            or ResolvedEntity(
                ref=dcid, label=row.label if (row := parties.get(dcid)) else None, role=scope.axis
            )
            for dcid in self.parties(scope.axis) or ()
        ]
        return scope.model_copy(update={"members": members}), counted

    def stat_vars(self, stated: ResolvedStatVars) -> ResolvedStatVars:
        """`stated`, the table identity's `StatVar` counts, over every component (`stat_vars`)."""
        with self._reading():
            return stat_vars(self.served, stated, self.declaration, facts=self.facts)

    def slots(self, stated: Sequence[Slot]) -> list[Slot]:
        """`stated` with the when slot bound to `window` (`_window_binding`), where some
        component serves a year."""
        window = self.window
        return [
            slot.model_copy(update={"binding": _window_binding(window)})
            if slot.key.axis == "when" and window is not None
            else slot
            for slot in stated
        ]

    def download(self) -> DownloadFacts | None:
        """The facts of the composite file a Datasets mint writes (`composite_download`)."""
        with self._reading():
            return composite_download(self.served, self.identity, facts=self.facts)

    def measure_label(self, stated: str | None) -> str | None:
        """The measure label the composite's sentence names (`_measure_label`)."""
        return _measure_label(self.declaration, stated)

    def sources(self) -> list[ProvenanceRef]:
        """The component tables, each under its declared label (`_component_sources`)."""
        return _component_sources(self.facts.index, self.declaration)

    def published_tables(self) -> str | None:
        """The component tables' labels, joined."""
        return join_labels([source.label for source in self.sources()])

    def provenance_facet(self) -> ResolvedFacet:
        """The provenance facet naming the composite, with its label, the source and Data
        Commons its component tables share (`dfo_apis.search.render.observations.composite_facet_ref`), and
        the account they give."""
        with self._reading():
            ref = composite_facet_ref(self.declaration, index=self.facts.index)
        return ResolvedFacet(
            basis="bound",
            ref=ref.ref,
            label=ref.label,
            source=ref.source,
            data_commons=ref.data_commons,
            account=provenance_account(self.facts.index, self.declaration.provenance),
        )

    def facets(self, stated: Mapping[str, ResolvedFacet]) -> dict[str, ResolvedFacet]:
        """`stated` with the provenance facet naming the composite."""
        return {**stated, "provenance": self.provenance_facet()}

    def data_years(self) -> tuple[int, int] | None:
        """The first and last year some component has data in before any conversion
        (`ResolvedSpec.data_years`). A year only a missing deflator leaves out is among them,
        so the answer states the deflator and not an end of the data."""
        held = unconverted_components(self.identity, self.facts)
        years = {year for item in held for year in item.served}
        return (min(years), max(years)) if years else None

    def components(self) -> list[Component]:
        """The composite's components (`CompiledScope.components`)."""
        return _components(self.served)

    def variables(self) -> frozenset[str] | None:
        """The statistical variables of every component (`ResolvedSpec.served_variables`), None
        where those of one are not settled. A component whose periods the window does not reach is
        among them, since the years with data are stated with the window removed
        (`retrieval.download.composite_years`)."""
        members = [item.members for item in (*self.served, *self.served_in_every_year)]
        if None in members:
            return None
        return frozenset[str]().union(*(each for each in members if each is not None))

    def role_scope_warnings(self, warnings: Sequence[Warning], spec: Spec) -> tuple[Warning, ...]:
        """`warnings`, with each `role_scope_defaulted` warning about `spec`, the Spec minted
        from this composite, worded to count the `parties` of its `params["axis"]`, as a
        fresh answer's warning states its count (`role_scope_warning.role_scope_defaulted_message`).
        The count is the one `spec`'s role axis fact states (`open_axes`), so the warning
        and the Spec agree where the snapshot cannot list the parties and the fact keeps the
        table's count. A warning is about `spec` where it is keyed to `spec` or to no Spec.
        One keyed to another reading, such as a flagged match or a suggestion beside the
        answer, counts that reading's parties and keeps its words. Each axis is named by the
        noun of the role the components declare on it (`role_names`). An axis on which `spec`
        has no counted role axis fact keeps its warning, as does every other warning."""

        counted = {
            fact.role: (fact.member_count, fact.residual_count or 0)
            for fact in reversed(spec.resolved.role_axis_facts or ())
            if fact.member_count is not None
        }
        labels = {entity.ref: entity.label or entity.ref for entity in spec.resolved.entities}

        def stated(warning: Warning) -> Warning:
            axis = (warning.params or {}).get("axis")
            if (
                warning.code != ROLE_SCOPE_DEFAULTED
                or warning.spec_id not in (None, spec.spec_id)
                or axis not in counted
            ):
                return warning
            role = axis
            opposite: EntityRoleKey = "origin" if role == "destination" else "destination"
            member_count, residual_count = counted[role]
            message = role_scope_defaulted_message(
                role,
                member_count=member_count,
                residual_count=residual_count,
                bound_dcids=list(dict.fromkeys(self.identity.entities.get(opposite, ()))),
                label_of=lambda dcids: [labels.get(dcid, dcid) for dcid in dcids],
                role_names=self.role_names,
            )
            return warning.model_copy(update={"message": message})

        return tuple(map(stated, warnings))

    @contextmanager
    def _reading(self) -> Generator[None]:
        """Binds `catalogue`, where one is given, for the body of the `with` block."""
        if self.catalogue is None:
            yield
            return
        with bound_catalogue(self.catalogue):
            yield


def lists_parties(item: ServedComponent, coverage: CoverageIndex) -> bool:
    """Whether the snapshot lists the parties for `item`: its members are known and
    each has a snapshot row (`CoverageIndex.covers`), as required by `composite_download`."""
    return item.members is not None and all(coverage.covers(sv) for sv in item.members)


def served_parties(
    served: Sequence[ServedComponent], facts: ScopeFacts
) -> dict[Role, frozenset[str]]:
    """Get the frame's providers and recipients from each component's served years
    (`served_groups`) when the snapshot lists its parties (`lists_parties`)."""
    parties: dict[Role, set[str]] = {"recipient": set(), "donor": set()}
    for item in served:
        for recipient, donor in served_groups(item, facts).pairs:
            parties["recipient"].add(recipient)
            parties["donor"].add(donor)
    return {role: frozenset(held - {ABSENT_ENTITY}) for role, held in parties.items()}


def _measure_label(declaration: CompositeDeclaration, measure: str | None) -> str | None:
    """The measure label a composite answer's sentence names: a stacked composite's
    `measure_noun` after `measure`, the label of the measure its components share, and a
    spliced one's in its place. A stacked composite with no measure label keeps none, so the
    sentence names its members' measure as the table identity's would."""
    if declaration.kind == "spliced":
        return declaration.measure_noun
    return f"{measure} {declaration.measure_noun}" if measure is not None else None


def _component_sources(index: CodeIndex, declaration: CompositeDeclaration) -> list[ProvenanceRef]:
    """The tables a composite is served from, in component order, once each, as the
    provenance refs a sentence's byline and a citation name (`observations.provenance_refs`),
    each under its declared label, as a plain answer names its table
    (`spec_build.elected_sources`)."""
    datasets = [recipe.dataset for recipe in declaration.components]
    labels = {dataset: index.datasets[dataset].label for dataset in datasets}
    return [
        ref.model_copy(update={"label": labels[ref.ref]})
        for ref in provenance_refs(datasets, labels)
    ]


def _window_binding(window: TimeWindow) -> BindingValue:
    """The when slot's binding to `window`, as `spec_build.bind_when_slot` binds it."""
    return BindingValue(value=SlotValue(ref=None, value_kind="time_window", time_window=window))


def composite_components(identity: BaseIdentity, *, facts: ScopeFacts) -> list[Component] | None:
    """The components of composite `identity` (`CompiledScope.components`), each with its
    role, the table it reads, the years it serves and its identity; None for an identity
    that binds no composite. Raises `dfo_data_tools.indexes.code_index.model.composites.CompositeNotServable` as
    `component_identities` does."""
    document = legacy_member_document(identity.model_dump(mode="json", exclude_none=True))
    if component_identities(facts.index, document) is None:
        return None
    return _components(elected_components(identity, facts=facts))


def _components(served: Sequence[ServedComponent]) -> list[Component]:
    return [
        Component(
            role=item.component.role,
            periods=list(spans(item.served)),
            provenance=item.component.recipe.dataset,
            stat_vars=len(item.members) if item.members is not None else None,
            identity=BaseIdentity.model_validate(item.component.identity),
        )
        for item in served
    ]


def _with_data(
    item: ServedComponent, bound: BoundRoles, coverage: CoverageIndex, years: Iterable[int]
) -> frozenset[str]:
    """The statistical variables of `item` with data for `bound` over the span of `years`.
    Read only under the provenance pins of its identity (`dfo_data_tools.materialise.run.composite.component_reads`)."""
    held = sorted(set(years))
    if item.members is None or not held:
        return frozenset()
    with component_reads(item.component.identity):
        found = coverage.series_years(
            variables=sorted(item.members),
            bound=bound,
            first_year=held[0],
            last_year=held[-1],
            kept_years=item.kept,
            include=window_include(item.component.identity),
        )
    if found is None:
        return frozenset()
    return found.held_variables()


def stat_vars(
    served: Sequence[ServedComponent],
    stated: ResolvedStatVars,
    declaration: CompositeDeclaration,
    *,
    facts: ScopeFacts,
) -> ResolvedStatVars:
    """`stated`, the table identity's `StatVar` counts, counted over every component of the
    composite `declaration`. The member count is the number of statistical variables with data for their
    component's places (`_bound`) in the years it serves, the served count sums the
    statistical variables a mint of each component serves (None where the index does not settle some
    component's members), the served date
    range spans the years the components serve, and `sums_components` states whether a
    groupby sum adds the components (`dfo_data_tools.indexes.code_index.model.composites.components_sum`), the rule the
    mint sums by, and `splices_components` whether it splices them
    (`dfo_data_tools.indexes.code_index.model.composites.components_splice`), the rule the mint splices by."""
    years = sorted({year for item in served for year in item.served})
    confirmed = sum(
        len(
            _with_data(
                item, bound_roles(item.component.identity), facts.coverage.index, item.served
            )
        )
        for item in served
    )
    counts = [len(item.members) if item.members is not None else None for item in served]
    return stated.model_copy(
        update={
            "member_count": confirmed,
            "member_count_exact": True,
            "served_count": None if None in counts else sum(c for c in counts if c is not None),
            "sums_components": components_sum(declaration),
            "sums_one_component": components_sum(declaration)
            and sum(bool(item.served) for item in served) == 1,
            "splices_components": components_splice(declaration),
            "data_date_range": (
                DateRange(start=str(years[0]), end=str(years[-1])) if years else None
            ),
        }
    )


def composite_download(
    served: Sequence[ServedComponent], identity: BaseIdentity, *, facts: ScopeFacts
) -> DownloadFacts | None:
    """The facts of the default file a Datasets mint of composite `identity` writes, counted
    from `facts`' coverage snapshot in memory as `dfo_data_tools.materialise.run.composite` composes the frame.

    Each component writes one row per observation group per year it serves within its
    recipe's periods (`ServedComponent.served`). A zero-filling component
    (`ComponentRecipe.zero_absent`) writes one row per member for each (recipient, provider,
    year) cell with data from any component in its served years, including zero fills.
    `series` counts the distinct (`StatVar`, recipient, provider) keys, including zero fills. The window spans the years
    written. The licence is the one every component table's source-index entry names, else
    None.

    The count reads no facet: it keeps a member's rows under a source, unit or method the
    mint's facet election leaves out, and counts the zero rows of such a member. Under a unit
    request it leaves out the rows the conversion drops where `served` read them
    (`ServedComponent.kept`).
    So `rows` can overstate the file, and `rows_exact` is always false. A component the
    snapshot settles as serving no year (`YearCounts.settled`) writes no row, so it counts
    nothing whatever its members. `rows`, `series` and `window` are None where some other
    component has members not settled in memory
    (`ServedComponent.members`), as for a family of `observationAbout` members, whose rows
    only facet metadata counts, and where the coverage snapshot has no row of some member
    (`CoverageIndex.covers`) of a component that writes its members' source rows, as
    `download._coverage_extent` returns None for a plan reading one, since the count would
    leave that member's rows out. A zero-filling component's members count one row per cell
    whether or not the snapshot contains them. None for a `latest` window no mint of a
    composite serves (`follows_latest_year`)."""
    if identity.requested_window.kind == "latest" and not follows_latest_year(
        identity, identity_version=facts.identity_version
    ):
        return None
    licence = _shared_licence(served)
    coverage = facts.coverage.index
    writing = [item for item in served if item.served or not item.years.settled]
    if any(
        item.members is None
        or not (
            item.component.recipe.zero_absent or all(coverage.covers(sv) for sv in item.members)
        )
        for item in writing
    ):
        return DownloadFacts(rows=None, rows_exact=False, series=None, window=None, licence=licence)
    rows = series = 0
    years: set[int] = set()
    cells: dict[tuple[str, str], set[int]] = {}
    for item in writing:
        groups = served_groups(item, facts)
        for pair, held in groups.pairs.items():
            cells.setdefault(pair, set()).update(held)
        if not item.component.recipe.zero_absent:
            rows += groups.rows
            series += groups.series
            years.update(groups.by_year)
    for item in writing:
        if item.component.recipe.zero_absent and cells:
            members = len(cast("frozenset[str]", item.members))
            rows += members * sum(len(held) for held in cells.values())
            series += members * len(cells)
            years.update(*cells.values())
    return DownloadFacts(
        rows=rows,
        rows_exact=False,
        series=series,
        window=TimeWindow(start_year=min(years), end_year=max(years)) if years else None,
        licence=licence,
    )


@dataclass(frozen=True, slots=True)
class ServedGroups:
    """The observation groups a component serves a year of (`served_groups`): how many
    (`series`), how many serve each year (`by_year`), and the years each (recipient, provider)
    pair serves of any `StatVar` (`pairs`). `role_names` has the graph roles of the
    component's members, None where the snapshot names none."""

    series: int
    by_year: Mapping[int, int]
    pairs: Mapping[tuple[str, str], frozenset[int]]
    role_names: RoleNames | None

    @property
    def rows(self) -> int:
        """The observations the groups serve, one a year each."""
        return sum(self.by_year.values())


def served_groups(item: ServedComponent, facts: ScopeFacts) -> ServedGroups:
    """The observation groups `item` serves at its bound places, in the years it serves and,
    of those, the ones its conversion keeps (`ServedComponent.kept`). Read under only its
    provenance pins (`dfo_data_tools.materialise.run.composite.component_reads`). Empty where
    it serves no year or the index does not settle its members."""
    coverage = facts.coverage.index
    members = sorted(item.members or ())
    names = next(
        (held for sv in members if (held := coverage.role_names.get(sv)) is not None), None
    )
    found = None
    if members and item.served:
        with component_reads(item.component.identity):
            found = _component_groups(
                item.component, members, item.served.union(item.years.counts), facts=facts
            )
    horizon = coverage.horizon
    if found is not None:
        found = within_years(found, item.served, horizon=horizon)
    if found is not None and item.kept is not None:
        found = keeping(found, item.kept, horizon=horizon)
    if found is None:
        return ServedGroups(series=0, by_year={}, pairs={}, role_names=names)
    return ServedGroups(
        series=found.series,
        by_year=groups_by_year(found, horizon=horizon),
        pairs=years_by_pair(found, horizon=horizon),
        role_names=names,
    )


def _shared_licence(served: Sequence[ServedComponent]) -> DownloadLicence | None:
    """The licence every component table of `served` names (`licences.provenance_licence`),
    or None when they name different ones or one names none."""

    licences = [provenance_licence(item.component.recipe.dataset) for item in served]
    first = licences[0] if licences else None
    return first if all(licence == first for licence in licences) else None


@dataclass(frozen=True, slots=True)
class _CountedYear:
    """One year of a composite's headline: its observation groups, the parties each role has
    in it, and the graph names of those roles, None where the snapshot names none."""

    year: int
    series: int
    parties: Mapping[Role, Collection[str]]
    names: RoleNames | None

    @property
    def role_counts(self) -> dict[str, int]:
        """How many parties each named role has, by its graph name. A role with none is left
        out."""
        if self.names is None:
            return {}
        dcids = {"donor": self.names.donor, "recipient": self.names.recipient}
        return {
            dcid: len(members)
            for role, members in self.parties.items()
            if members and (dcid := dcids.get(role)) is not None
        }


def _headline(counted: Sequence[_CountedYear], stated: Headline | None) -> Headline | None:
    """The composite's headline from `counted`, the newest years it serves, newest first: the
    latest year any component serves, counted over the
    rows of every component serving it, each under its places and the provenances it
    pins (`_headline_years`), with the same counts for it and the two years before it among
    those the composite serves. A
    component reads its places, so one that binds its destinations to a population
    (`ComponentIdentity.populations`) counts that population alone. The named window is
    `stated`'s, the request's. None when no component serves a year or settles its
    members."""
    if not counted:
        return None
    head = counted[0]
    return Headline(
        year=head.year,
        year_named=stated.year_named if stated is not None else False,
        named_window=stated.named_window if stated is not None else None,
        observations=head.series,
        series=head.series,
        role_counts=head.role_counts,
        recent_years=[
            HeadlineYear(
                year=year.year,
                observations=year.series,
                series=year.series,
                role_counts=year.role_counts,
            )
            for year in counted
        ],
    )


def _headline_years(
    served: Sequence[ServedComponent],
    years: Sequence[int],
    *,
    facts: ScopeFacts,
    read: dict[tuple[_ReadKey, tuple[str, ...]], dict[int, YearCount | None]],
) -> list[_CountedYear]:
    """The counts of each of `years` some component of `served` serves, in their order. The
    components that bind the same places under the same pins (`_ReadKey`) are read together,
    once for all the years the same ones serve. `read` keeps each year read, None for one
    with no row, and a year it has is not read again."""
    if any(item.kept is not None for item in served):
        return _kept_years(served, years, facts=facts)
    members: dict[tuple[_ReadKey, int], set[str]] = {}
    for item in served:
        serving = item.served.intersection(years)
        if item.members is None or not serving:
            continue
        identity = item.component.identity
        key = (
            tuple(sorted(bound_roles(identity).items())),
            _pins(identity, facts.index),
            window_include(identity),
        )
        for year in serving:
            members.setdefault((key, year), set()).update(item.members)
    reads: dict[tuple[_ReadKey, tuple[str, ...]], list[int]] = {}
    for (key, year), held in members.items():
        reads.setdefault((key, tuple(sorted(held))), []).append(year)
    coverage = facts.coverage.index
    found: dict[int, list[YearCount]] = {}
    names: dict[int, RoleNames | None] = {}
    for (key, variables), asked in reads.items():
        counts = read.setdefault((key, variables), {})
        if unread := [year for year in asked if year not in counts]:
            places, pins, include = key
            with pinned_reads(pins):
                counted = coverage.year_counts(
                    variables=variables, bound=dict(places), years=unread, include=include
                )
            counts.update({year: counted.get(year) for year in unread})
        for year in asked:
            if (count := counts[year]) is not None:
                found.setdefault(year, []).append(count)
                names.setdefault(year, coverage.role_names.get(variables[0]))
    return [_counted_year(year, found[year], names[year]) for year in years if year in found]


def _counted_year(year: int, found: Sequence[YearCount], names: RoleNames | None) -> _CountedYear:
    """The counts of `year` over `found`, one for each group of components read together,
    which have different statistical variables: their observation groups summed, and a party
    of several counted once."""
    parties: Mapping[Role, Collection[str]] = found[0].role_members
    if len(found) > 1:
        sides: tuple[Role, ...] = ("recipient", "donor")
        parties = {
            role: frozenset().union(*(count.role_members.get(role, ()) for count in found))
            for role in sides
        }
    return _CountedYear(
        year=year, series=sum(count.series for count in found), parties=parties, names=names
    )


def _kept_years(
    served: Sequence[ServedComponent], years: Iterable[int], *, facts: ScopeFacts
) -> list[_CountedYear]:
    """The counts of each of `years` over the rows a conversion keeps (`served_groups`), as
    `_headline_years` counts those of a composite no conversion drops rows of. An observation
    group has one observation a year."""
    groups = [served_groups(item, facts) for item in served]
    counted: list[_CountedYear] = []
    for year in years:
        serving = [held for held in groups if held.by_year.get(year)]
        if not serving:
            continue
        pairs = {pair for held in serving for pair, kept in held.pairs.items() if year in kept}
        counted.append(
            _CountedYear(
                year=year,
                series=sum(held.by_year[year] for held in serving),
                parties={
                    "recipient": {pair[0] for pair in pairs} - {ABSENT_ENTITY},
                    "donor": {pair[1] for pair in pairs} - {ABSENT_ENTITY},
                },
                names=serving[0].role_names,
            )
        )
    return counted


def _pins(identity: Mapping[str, object], index: CodeIndex) -> frozenset[str] | None:
    """The provenances `identity` pins: those a read naming its pinned refs admits under
    `index` (`dfo_data_tools.indexes.code_index.views.members.pinned_refs`, `source_scope.read_provenances`), every member
    provenance of a declared dataset. None for none."""
    facets = cast("Mapping[str, Mapping[str, object]]", identity.get("facets") or {})
    return read_provenances(pinned_refs(facets), code_index=index) or None


type _ReadKey = tuple[
    tuple[tuple[Role, frozenset[str]], ...], frozenset[str] | None, frozenset[str]
]
"""The places a component binds, as sorted items of `bound_roles`, the provenances it pins
(`_pins`) and the held-back years its window opts in to (`window_include`). The components
of one key read their series together."""
