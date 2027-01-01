"""Composite answers: the years a composite's components cover, and the Spec minted as the
composite.

Search states years from the coverage snapshot in memory, by the mint's rule. The mint reads source
rows, so it can serve newly published years first.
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
from dfo_apis.stores.specs.runtime import member_query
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


@dataclass(frozen=True, slots=True)
class YearCounts:
    """Observation-group counts by requested year; a year with none counts as zero.

    A zero confirms absence only when `settled`.
    """

    counts: Mapping[int, int]
    latest: int | None = None
    settled: bool = False

    @property
    def held(self) -> frozenset[int]:
        return frozenset(year for year, count in self.counts.items() if count > 0)


def component_years(identity: Mapping[str, object], *, facts: ScopeFacts) -> YearCounts:
    """Count the family's observation groups for `identity`'s places by requested year, read once.

    Empty for a family the index does not decide. A `latest` window also elects the year a read
    serves.
    """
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
    """Each named provider's years with data for the family; providers with none are omitted."""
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
    """Binds the catalogue narrowed to `identity`'s pinned provenances, within the source scope.

    Component reads clear that scope first, so there the pins replace it.
    """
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
    """The one-table identity behind `identity`, or None for a composite with no derivable
    components.
    """
    try:
        return dict(
            table_identity(
                index, member_query(identity.model_dump(mode="json", exclude_none=True)).document
            ).identity
        )
    except CompositeNotServable:
        return None


def excluded_component(ref: str, index: CodeIndex, excluded: frozenset[str]) -> str | None:
    """The first component table of composite `ref` that the part's source mentions exclude, or
    None.

    Every component is required, and reading one would bring an excluded table back.
    """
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
    components = {
        member
        for ref in DECLARED_COMPOSITES
        if (declaration := index.composite(ref)) is not None
        for recipe in declaration.components
        for member in read_provenances({recipe.dataset}, code_index=index)
    }
    return sorted(excluded & components)


def excluded_availability(ref: str, facts: ScopeFacts) -> OptionAvailability | None:
    """`source_excluded` availability for composite `ref`, or None.

    Rules read it before coverage, so the option is withheld with no window even where the part has
    it.
    """
    source = excluded_component(ref, facts.index, facts.part.excluded)
    if source is None:
        return None
    return OptionAvailability(
        status="unavailable", code="source_excluded", detail={"source": source}
    )


@dataclass(frozen=True, slots=True)
class ServedComponent:
    """One component of a composite, with the years it serves.

    `elected` is the year a `latest` window elects. `kept` gives the years a conversion keeps, None
    where it drops none.
    """

    component: ComponentIdentity
    years: YearCounts
    served: frozenset[int]
    members: frozenset[str] | None
    elected: int | None = None
    kept: KeptYears | None = None

    @property
    def preview_years(self) -> frozenset[int]:
        """Under a `latest` window, the elected year alone."""
        return self.served if self.elected is None else self.served & {self.elected}


def served_components(
    identity: Mapping[str, object], *, facts: ScopeFacts
) -> list[ServedComponent]:
    """Each component of composite `identity` with the years it serves, by the mint's rules.

    Components read with no source scope but their pins, so they read the tables the mint reads. A
    zero-filling component serves every year any component has. Under `latest`, the elected year is
    the latest any component serves. Raises `CompositeNotServable`, and `ValueError` for an identity
    that binds no composite.
    """
    identity = member_query(identity).document
    components = component_identities(facts.index, identity)
    if components is None:
        raise ValueError("the identity binds no composite provenance")
    with pinned_reads(None):
        return _served(identity, components, facts=facts)


def elected_components(identity: BaseIdentity, *, facts: ScopeFacts) -> list[ServedComponent]:
    """`served_components`, cut to the elected year where the composite follows the latest year.

    The year is elected before any conversion, as a build does.
    """
    document = identity.model_dump(mode="json", exclude_none=True)
    if follows_latest_year(identity, identity_version=facts.identity_version):
        (line,) = served_components(document, facts=replace(facts, kept_years=None))
        year = elected_year({year: line.years.counts.get(year, 0) for year in line.served})
        if year is not None:
            document["requested_window"] |= {"kind": "range", "start_year": year, "end_year": year}
    return served_components(document, facts=facts)


def unconverted_components(identity: BaseIdentity, facts: ScopeFacts) -> list[ServedComponent]:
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
    periods = component.recipe.periods
    return years if periods is None else frozenset(y for y in years if periods.holds(y))


def _read_years(component: ComponentIdentity, *, facts: ScopeFacts) -> ComponentYears:
    key = f"years:{component.role}:" + json.dumps(
        component.identity, sort_keys=True, separators=(",", ":")
    )
    return facts.remembered(
        key, lambda: read_component_years(facts.index, facts.coverage.index, component)
    )


def _members(component: ComponentIdentity) -> frozenset[str] | None:
    return served_members(BaseIdentity.model_validate(component.identity))


def _declaration(index: CodeIndex, identity: Mapping[str, object]) -> CompositeDeclaration:
    facets = cast("Mapping[str, Mapping[str, object]]", identity.get("facets") or {})
    ref = cast(str, facets["provenance"]["ref"])
    declaration = index.composite(ref)
    assert declaration is not None
    return declaration


def compose_observations(
    served: Sequence[ServedComponent], reads: Sequence[SpecObservations | None]
) -> SpecObservations:
    """The composite's observation preview, composed from its components' as the mint composes its
    frame.

    `reads` follows `served`, None for a component with no read. Zero fills are left out, as the
    composite's coverage excludes them. `observations_no_points` requires every component serving a
    year to have read and found nothing.
    """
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
    """The spec_id `definition_read.resolve_definition` gives `item`'s preview identity."""
    document, _years = component_preview(item)
    return resolved_spec_id(BaseIdentity.model_validate(document), item.component.populations)


def resolved_spec_id(identity: BaseIdentity, populations: Mapping[str, RolePopulation]) -> str:
    """The spec_id `identity` resolves to with `populations`: each such role opened within its
    members.
    """
    opened, _within = open_within(identity, populations)
    return identity_spec_id(opened)


def component_preview(item: ServedComponent) -> tuple[dict[str, object], frozenset[int]]:
    """The identity `item`'s preview reads and the years it reads rows in.

    A composite whose `latest` window no mint serves previews the elected year, read as a range.
    """
    identity = dict(item.component.identity)
    if item.elected is not None:
        identity["requested_window"] = {
            "kind": "range",
            "start_year": item.elected,
            "end_year": item.elected,
        }
    return identity, item.preview_years


def _composite_omission(reads: Sequence[SpecObservations | None]) -> SpecObservations:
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
    if read.omitted is None:
        return len(read.series)
    return read.omitted.dispatched or 0


@dataclass(frozen=True, eq=False)
class CompositeMint:
    """What `spec_build.build_spec` mints a Spec as the composite from.

    Each method replaces the table identity's value of a field with the composite's. Every field not
    replaced, the entities among them, is the table identity's.
    """

    identity: BaseIdentity
    spec_id: str
    served: tuple[ServedComponent, ...]
    facts: ScopeFacts
    catalogue: Catalogue | None = None
    # The composite's table identity the answer read, None where no separate table was read.
    read: BaseIdentity | None = None
    read_populations: Mapping[str, RolePopulation] = field(default_factory=dict)
    _read: dict[tuple[_ReadKey, tuple[str, ...]], dict[int, YearCount | None]] = field(
        default_factory=dict, init=False, repr=False
    )

    @cached_property
    def declaration(self) -> CompositeDeclaration:
        return _declaration(
            self.facts.index, self.identity.model_dump(mode="json", exclude_none=True)
        )

    @cached_property
    def table_components(self) -> tuple[tuple[str, frozenset[int]], ...]:
        """The spec_id and preview years of each component whose preview repeats the answer's read.

        Hashes each component's identity, so call it once, off the event loop.
        """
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
        return sorted({year for item in self.served for year in item.served})

    @cached_property
    def served_in_every_year(self) -> Sequence[ServedComponent]:
        """`served` with the window removed."""
        if self.identity.requested_window.kind == "all":
            return self.served
        document = self.identity.model_dump(mode="json", exclude_none=True)
        with self._reading():
            return served_components(
                {**document, "requested_window": {"kind": "all"}}, facts=self.facts
            )

    @cached_property
    def counted_beside(self) -> Sequence[ServedComponent]:
        """`served_in_every_year` with the held-back years the window opts in to, as the headline
        counts.
        """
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
        years = self.years
        return TimeWindow(start_year=years[0], end_year=years[-1]) if years else None

    def coverage(self) -> CoverageExact:
        observations = sum(
            item.years.counts.get(year, 0) for item in self.served for year in item.served
        )
        return CoverageExact(
            has_data=observations > 0, observation_count=observations, window=self.window
        )

    def headline(self, stated: Headline | None) -> Headline | None:
        with self._reading():
            counted = _headline_years(
                self.served,
                self.years[: -HEADLINE_YEARS - 1 : -1],
                facts=self.facts,
                read=self._read,
            )
        return _headline(counted, stated)

    def recent_parties(self) -> PartiesByYear | None:
        """Parties with data on each flow axis in each of three calendar years, window removed.

        None where the snapshot does not settle a component's members.
        """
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
        """The parties on `axis`, totals excluded, sorted by ref; None where the snapshot cannot
        list them.
        """
        split = self.party_split(axis)
        return None if split is None else sorted((*split.parties, *split.residuals))

    def party_split(self, axis: RoleAxis) -> PartySplit | None:
        """`parties(axis)` split into parties and residual members, or None."""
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
        return [recipe.dataset for recipe in self.declaration.components]

    @cached_property
    def role_names(self) -> dict[str, str]:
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
        """`scope` and `facts` widened to every component's parties.

        An imputed line can cover recipients its bilateral line does not. Where the parties cannot
        be listed, the table identity's counts stand.
        """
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
        with self._reading():
            return stat_vars(self.served, stated, self.declaration, facts=self.facts)

    def slots(self, stated: Sequence[Slot]) -> list[Slot]:
        window = self.window
        return [
            slot.model_copy(update={"binding": _window_binding(window)})
            if slot.key.axis == "when" and window is not None
            else slot
            for slot in stated
        ]

    def download(self) -> DownloadFacts | None:
        with self._reading():
            return composite_download(self.served, self.identity, facts=self.facts)

    def measure_label(self, stated: str | None) -> str | None:
        return _measure_label(self.declaration, stated)

    def sources(self) -> list[ProvenanceRef]:
        return _component_sources(self.facts.index, self.declaration)

    def published_tables(self) -> str | None:
        return join_labels([source.label for source in self.sources()])

    def provenance_facet(self) -> ResolvedFacet:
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
        return {**stated, "provenance": self.provenance_facet()}

    def data_years(self) -> tuple[int, int] | None:
        """Data years before any conversion, so a missing deflator is not reported as the data
        ending.
        """
        held = unconverted_components(self.identity, self.facts)
        years = {year for item in held for year in item.served}
        return (min(years), max(years)) if years else None

    def components(self) -> list[Component]:
        return _components(self.served)

    def variables(self) -> frozenset[str] | None:
        """`StatVar` rows of every component, None where one's are not settled.

        Includes components outside the window, since data years are stated with the window removed.
        """
        members = [item.members for item in (*self.served, *self.served_in_every_year)]
        if None in members:
            return None
        return frozenset[str]().union(*(each for each in members if each is not None))

    def role_scope_warnings(self, warnings: Sequence[Warning], spec: Spec) -> tuple[Warning, ...]:
        """`warnings` with each `role_scope_defaulted` one about `spec` recounting the composite's
        parties.

        Warnings about other readings keep their words, as do those on an axis with no counted fact.
        """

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
        if self.catalogue is None:
            yield
            return
        with bound_catalogue(self.catalogue):
            yield


def lists_parties(item: ServedComponent, coverage: CoverageIndex) -> bool:
    return item.members is not None and all(coverage.covers(sv) for sv in item.members)


def served_parties(
    served: Sequence[ServedComponent], facts: ScopeFacts
) -> dict[Role, frozenset[str]]:
    parties: dict[Role, set[str]] = {"recipient": set(), "donor": set()}
    for item in served:
        for recipient, donor in served_groups(item, facts).pairs:
            parties["recipient"].add(recipient)
            parties["donor"].add(donor)
    return {role: frozenset(held - {ABSENT_ENTITY}) for role, held in parties.items()}


def _measure_label(declaration: CompositeDeclaration, measure: str | None) -> str | None:
    """A stacked composite's noun follows the measure label; a spliced one's replaces it."""
    if declaration.kind == "spliced":
        return declaration.measure_noun
    return f"{measure} {declaration.measure_noun}" if measure is not None else None


def _component_sources(index: CodeIndex, declaration: CompositeDeclaration) -> list[ProvenanceRef]:
    datasets = [recipe.dataset for recipe in declaration.components]
    labels = {dataset: index.datasets[dataset].label for dataset in datasets}
    return [
        ref.model_copy(update={"label": labels[ref.ref]})
        for ref in provenance_refs(datasets, labels)
    ]


def _window_binding(window: TimeWindow) -> BindingValue:
    return BindingValue(value=SlotValue(ref=None, value_kind="time_window", time_window=window))


def composite_components(identity: BaseIdentity, *, facts: ScopeFacts) -> list[Component] | None:
    """The components of composite `identity`, None where it binds none.

    Raises `CompositeNotServable`.
    """
    document = member_query(identity.model_dump(mode="json", exclude_none=True)).document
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
    """`stated` counted over every component, summing and splicing by the same rules as the mint."""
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
    """The facts of the default file a Datasets mint of `identity` writes, counted from the
    snapshot.

    The count reads no facet, so `rows` can overstate the file and `rows_exact` is always false.
    `rows`, `series` and `window` are None where members are not settled in memory, or where the
    snapshot lacks a member whose source rows would be written, since counting would leave it out.
    Returns None for a `latest` window no mint serves.
    """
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
    """The observation groups a component serves.

    `pairs` has the years of each (recipient, provider) pair across any `StatVar`.
    """

    series: int
    by_year: Mapping[int, int]
    pairs: Mapping[tuple[str, str], frozenset[int]]
    role_names: RoleNames | None

    @property
    def rows(self) -> int:
        return sum(self.by_year.values())


def served_groups(item: ServedComponent, facts: ScopeFacts) -> ServedGroups:
    """`item`'s observation groups at its places, under its provenance pins and conversion."""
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
    """The licence every component table names, or None when they differ or one names none."""

    licences = [provenance_licence(item.component.recipe.dataset) for item in served]
    first = licences[0] if licences else None
    return first if all(licence == first for licence in licences) else None


@dataclass(frozen=True, slots=True)
class _CountedYear:
    year: int
    series: int
    parties: Mapping[Role, Collection[str]]
    names: RoleNames | None

    @property
    def role_counts(self) -> dict[str, int]:
        if self.names is None:
            return {}
        dcids = {"donor": self.names.donor, "recipient": self.names.recipient}
        return {
            dcid: len(members)
            for role, members in self.parties.items()
            if members and (dcid := dcids.get(role)) is not None
        }


def _headline(counted: Sequence[_CountedYear], stated: Headline | None) -> Headline | None:
    """The headline over the newest years served, newest first, with `stated`'s window."""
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
    """Counts of each served year in `years`. `read` caches them, None for a year with no row."""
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
    """Observation groups are summed, and a party found in several groups is counted once."""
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
    facets = cast("Mapping[str, Mapping[str, object]]", identity.get("facets") or {})
    return read_provenances(pinned_refs(facets), code_index=index) or None


type _ReadKey = tuple[
    tuple[tuple[Role, frozenset[str]], ...], frozenset[str] | None, frozenset[str]
]
"""Places, pins and opt-in years: components with one key read their series together."""
