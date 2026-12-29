"""Build slot, open-role, and facet options for responses or trailing events.

Count slot options from the answer's served observation groups (`count_slot_options`).
Probe only menus still uncounted, and skip that probe and entity-option label reads if
`include_option_coverage` is off. Build facet options either way (`_maybe_build_facet_options`).
Use the materialised result for open-role members and counts. Dispatch previews separately.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Collection, Container, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, NamedTuple, cast, get_args

import numpy as np
import pyarrow as pa

import search.engine.region.observations.party_totals as party_totals_rules
from dfo_apis.search.families.series.member_facts import (
    IndexMemberFacts,
    MemberFacts,
    walked_member_facts,
)
from dfo_apis.search.families.shape import ShapeDraft, is_role_bearing, role_names_by_axis
from dfo_apis.search.families.values.bound_values import (
    query_members,
    shape_member_facts,
)
from dfo_apis.search.families.values.measure_election import (
    OptionServedFact,
    RoleKeys,
    SeriesRows,
    ServedRows,
    ServedSeries,
    ServedSeriesRows,
    bound_values_from_bindings,
    entity_role_keys,
    identity_query,
    members_by_value,
    shape_listed_rows,
    shape_query,
    without_values,
)
from dfo_apis.search.families.values.measure_families import (
    shape_slot_properties,
    synthetic_shape_for_identity,
)
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.families.values.walked_members import (
    held_family_exact,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.spec.options import (
    EntityOptions,
    FacetOptions,
    SlotOption,
    SlotOptions,
)
from dfo_apis.search.models.terms.entity import (
    Entity,
)
from dfo_apis.search.models.terms.grammar import (
    GraphRef,
    Slot,
    SlotValue,
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    NULL_REF_FACET_AXES,
    BaseIdentity,
    IdentityFacetValueNationalCurrency,
    IdentityShapeSchema,
)
from dfo_apis.search.models.terms.vocab import (
    FacetAxis,
    ValueKind,
)
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.render.observations import facet_value_label
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.download import coverage_kept_years, series_rows
from dfo_apis.search.retrieval.materialise.results import Materialised
from dfo_apis.search.retrieval.materialise.role_scope import open_role_axis_members
from dfo_apis.search.retrieval.materialise.standard import standard_option_coverage
from dfo_apis.search.retrieval.plans.elected_dataset import (
    NO_DATASETS,
    ElectedDatasets,
    elected_datasets,
    published,
    publishes,
)
from dfo_apis.search.retrieval.plans.plan_kinds import (
    BulkPlan,
    PairPlan,
    ReadPlan,
)
from dfo_apis.search.retrieval.plans.plan_series import (
    PlanYears,
    opt_in,
)
from dfo_apis.search.retrieval.plans.read_plan import (
    minimal_constraint_svs,
    points_in_years,
    served_role_entities,
    stat_vars_with_points,
)
from dfo_apis.search.retrieval.units.conversion import (
    CountConversion,
    CountedConversion,
    counted_exact,
    merged_conversion,
)
from dfo_apis.search.retrieval.units.conversion_catalogue import current_conversion_catalogue
from dfo_apis.search.runtime import answer_profile
from dfo_apis.search.runtime.budgets.concurrency import create_owned_task
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import (
    READ_DEADLINE_ERRORS,
    EngineInfraError,
    GraphInfraError,
)
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.binding.catalogue import recording_un_blocked_places, unit_lifted_reads
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.members import (
    FamilyQuery,
    SourceNotInFamily,
    eligible_datasets,
    index_decides,
    listed_family_arcs,
    listed_group,
    option_families,
)
from dfo_data_tools.indexes.series_coverage.coverage_types import BoundRoles, Role, SeriesSelection
from dfo_data_tools.indexes.series_coverage.index import CoverageIndex
from dfo_data_tools.indexes.series_coverage.kernels.key_codes import decode_codes, dictionary_codes
from dfo_data_tools.indexes.series_coverage.kernels.year_masks import year_bits
from dfo_data_tools.indexes.series_coverage.reads.series_years import SeriesYears
from dfo_data_tools.indexes.series_coverage.schema import VARIABLE_COLUMN, RoleNames
from dfo_data_tools.indexes.statvar_members.cache import shared_enumerator
from dfo_data_tools.indexes.statvar_members.member_groups import (
    DegenerateObservationProperties,
    MemberEnumerationTooLarge,
    MemberRoleDisagreement,
    MultiValuedConstraint,
)
from dfo_data_tools.indexes.statvar_members.role_elections import confirm_member, covers_role_keys
from dfo_data_tools.materialise.facets.candidates import (
    role_bearing_facet_candidates_of,
)
from dfo_data_tools.materialise.facets.facets import (
    currency_native_matches,
    facet_axis_value,
)
from dfo_data_tools.materialise.reads.enrichment import read_party_kinds
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.materialise.vocabulary.errors import VariableBreadthUnreadError
from dfo_data_tools.materialise.vocabulary.window import latest_period
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
)
from search.engine.events import EntityOptionsEvent, FacetOptionsEvent, SlotOptionsEvent
from search.engine.facet_refusals import pin_admitted, pins_admit_facet
from search.engine.region.facet_probe import NO_PINS, FacetPins, FacetProbe
from search.engine.region.observations.party_totals import (
    LeftOutTotals,
    Retained,
    TotalsCut,
    retain,
    retained_with_facets,
)
from search.engine.region.probe_results import (
    _OptionEvent,
    _OptionProbeResult,
    lost_probe,
)
from search.engine.region.refs import provenance_labels
from search.engine.region.un_system import un_unavailable_warning
from search.engine.region.unshown_reads import facet_menu_axes
from search.engine.spec_build import RoleAxisFactInput

logger = logging.getLogger(__name__)


def role_axis_facts_for_materialised(
    mat: Materialised, *, shape: ShapeDraft, plan: ReadPlan | None
) -> list[RoleAxisFactInput]:
    """Return one fact per open directional role axis, reusing `mat`'s resolved populations.

    An open origin uses `open_origin_dcids`. Discovered scope supplies its axis and members.
    When both axes are open, the companion population comes from `role_index_by_sv`.
    Use the population the answer's `plan` serves on the role (`read_plan.served_role_entities`)
    so the count reflects the parties served by the plan. The resolver can include parties
    outside the plan's observations. Use its population if there is no plan or the shape
    declares no role on the axis. Unknown role-index data yields
    `member_dcids=None`. A known empty population is an empty set. Returns `[]` when no
    role axis is open. These facts do not add any SDMX reads and feed both the resolved spec and
    entity options.
    """
    role_names = role_names_by_axis(shape)

    def fact(axis: RoleAxis, population: frozenset[str] | None) -> RoleAxisFactInput:
        role_name = role_names.get(axis)
        if plan is not None and population is not None and role_name is not None:
            population = served_role_entities(plan, role_name)
        return RoleAxisFactInput(role=axis, member_dcids=population)

    if mat.open_origin_dcids is not None:
        return [fact("origin", mat.open_origin_dcids)]
    if mat.discovered_scope is None:
        return []
    facts: list[RoleAxisFactInput] = []
    discovered_axis = mat.discovered_scope.axis
    if discovered_axis in ("origin", "destination"):
        # Materialised.discovered_scope exists only for role-bearing resolves. This check
        # narrows its EntityRoleKey to the two accepted axes.
        facts.append(fact(discovered_axis, frozenset(mat.discovered_scope.member_dcids)))
    companion_axis = mat.also_defaulted_axis
    if companion_axis is not None:
        companion_dcids: frozenset[str] | None = None
        if mat.role_index_by_sv is not None:
            companion_role_name = role_names.get(companion_axis)
            if companion_role_name is not None:
                companion_dcids = open_role_axis_members(
                    mat.role_index_by_sv, role_name=companion_role_name, svs=mat.sv_dcids
                )
        facts.append(fact(companion_axis, companion_dcids))
    return facts


def _entity_options_from_facts(role_axis_facts: Sequence[RoleAxisFactInput]) -> list[EntityOptions]:
    """Build one unlabeled entry per open axis without a graph call.

    Each entry has `entity_ref=None`. Known members use their dcids as labels. Unknown
    membership (`member_dcids=None`) yields empty options with `truncated=True`.
    """
    result: list[EntityOptions] = []
    for fact in role_axis_facts:
        if fact.member_dcids is None:
            result.append(
                EntityOptions(
                    entity_ref=None, role=fact.role, options=[], truncated=True, source="observed"
                )
            )
            continue
        ranked = sorted(fact.member_dcids)
        truncated = len(ranked) > settings().max_options
        options = [
            SlotOption(value=SlotValue(ref=GraphRef(ref=dcid, label=dcid), value_kind="entity"))
            for dcid in ranked[: settings().max_options]
        ]
        result.append(
            EntityOptions(
                entity_ref=None,
                role=fact.role,
                options=options,
                truncated=truncated,
                source="observed",
            )
        )
    return result


def _entity_options_count_only(
    role_axis_facts: Sequence[RoleAxisFactInput],
) -> list[EntityOptions]:
    """Return empty option lists and mark withheld or unknown membership as truncated.

    A known empty population is complete and has `truncated=False`. Axis facts and member
    counts stay available on `ResolvedSpec.role_axis_facts`.
    """
    return [
        EntityOptions(
            entity_ref=None,
            role=fact.role,
            options=[],
            truncated=not (fact.member_dcids is not None and len(fact.member_dcids) == 0),
            source="observed",
        )
        for fact in role_axis_facts
    ]


def _enrich_entity_options(
    entity_options: list[EntityOptions],
    *,
    graph: EngineGraphClient,
    sv_dcids: Iterable[str],
) -> list[EntityOptions]:
    """Resolve member labels in one batch, using the dcid when a label lookup misses, and give
    each member the party kind the code index lists for it on its axis in the datasets that
    publish the Spec's member statistical variables `sv_dcids` (`dfo_data_tools.materialise.reads.enrichment.read_party_kinds`).
    Without such a dataset every dataset is read, where a party whose kind differs between
    datasets has none.

    Membership and counts come from the materialised result, so only labels require a read.
    """
    all_dcids = sorted(
        {o.value.ref.ref for eo in entity_options for o in eo.options if o.value.ref is not None}
    )
    labels = graph.node_labels_batch(all_dcids) if all_dcids else {}
    index = get_index()
    kinds = read_party_kinds(
        (
            (eo.role, o.value.ref.ref)
            for eo in entity_options
            for o in eo.options
            if o.value.ref is not None
        ),
        parties=index.parties,
        datasets=index.statvar_provenances(sv_dcids),
    )
    return [
        eo.model_copy(
            update={
                "options": [
                    SlotOption(
                        value=SlotValue(
                            ref=GraphRef(
                                ref=o.value.ref.ref,
                                label=labels.get(o.value.ref.ref, o.value.ref.ref),
                            ),
                            value_kind="entity",
                        ),
                        party_kind=kinds.get((eo.role, o.value.ref.ref)),
                    )
                    for o in eo.options
                    if o.value.ref is not None
                ]
            }
        )
        for eo in entity_options
    ]


class _FacetSource(NamedTuple):
    """A coverage facet's provenance, the field an elected dataset's test reads."""

    provenance_id: str | None


class PickServed(NamedTuple):
    """The observation groups a pick serves and, under `latest`, the period it elects
    (`OptionServedFact.elected`)."""

    series: ServedSeriesRows
    elected: str | None


class _ClassRead(NamedTuple):
    """One coverage read of a served test, over the members of one role class
    (`RoleServedFilter._class_reads`)."""

    found: SeriesYears
    retained: Retained
    converts: Mapping[str, bool]
    """Whether each variable's count can be exact under the answer's facet pins and unit
    conversion (`unit.conversion.counted_exact`)."""

    def variables(self, groups: np.ndarray) -> list[str]:
        """The distinct variables of the observation groups the mask `groups` selects."""
        column = self.found.key_rows.combine_chunks()[VARIABLE_COLUMN]
        dictionary = cast("pa.DictionaryArray", column.chunk(0)).dictionary
        return decode_codes(dictionary, np.unique(dictionary_codes(column)[groups]))


@dataclass(frozen=True, slots=True)
class RoleServedFilter:
    """The served test of a role-bearing answer, read in memory from the coverage index.

    An observation group is a `StatVar` at one recipient and one provider, as an answer's download counts it
    (`CoverageIndex.served_extent`). It is served when the coverage index has a row of it
    at the answer's bound roles with a point inside `years` in a facet its elected dataset
    publishes, the rows the role paths elect a facet from
    (`dfo_data_tools.materialise.facets.candidates.role_bearing_facets`). Use the union of years across those facets. For
    `latest`, count groups with data in the one year elected over the rows of the members a pick
    reads (`CoverageIndex.elected_years`, `CoverageIndex.series_years`). `probe_entities` maps each
    declared role name to its bound entities (`coverage_probe_role_entities`). A role it
    omits stays open. No graph or SDMX request is made.

    A member's count is exact when its observations fall in one facet collapse group
    (`dfo_data_tools.indexes.series_coverage.reads.series_years.KeptFacets.groups`). A pair read elects one facet group per
    member across role tuples, and may serve fewer observations when several groups exist.
    `bulk_read`, for an
    answer read in bulk (`plan_kinds.BulkPlan`), includes each member's facet ids, so a
    pick whose members sit in more than one facet counts an upper bound
    (`measure_election.served_rows`). `facets_pinned` marks every count an upper bound, for
    an answer whose identity binds a facet value (a unit, a provenance or a method), which
    this test does not apply. A unit request instead keeps of each observation group the years its
    `conversion` keeps (`unit.conversion.CountedConversion`), and its counts are exact by
    the same rule as the answer's download (`unit.conversion.counted_exact`).

    `party_totals`, for an answer whose definition leaves party totals out, counts the rows a
    build keeps. The coverage rows the read selects are cut as a build cuts its frame
    (`party_totals.coverage_cut`), and a group the cut empties is not served. Where the cut
    cannot be decided from coverage, the count is the uncut one. That is so for a unit `conversion`, which a build applies before its
    cut. It is also so for a facet whose period is not a year, a read of more than
    `party_totals.SAMPLED_CUT_ROWS` coverage rows, or a variable whose rows sit in more than one
    facet group. The count is marked an upper bound where the group's party on
    an open party role is a total the code index declares in the dataset of one of its kept
    facets (`party_totals.holds_declared_total`). The cut never empties an observation group
    (`dfo_apis.datasets.frames.party_totals`), so a pick counted above zero has data once
    built.
    """

    probe_entities: Mapping[str, Sequence[str]]
    # The flow axes the answer leaves open (`place_roles.PlaceRoles.open_axes`), which its
    # picks elect under beside the roles `probe_entities` binds.
    open_axes: frozenset[RoleAxis]
    years: PlanYears
    coverage: CoverageIndex
    facets_pinned: bool = False
    bulk_read: bool = False
    conversion: CountConversion = None
    party_totals: LeftOutTotals | None = None

    def served(self, member_facts: Mapping[str, MemberFacts]) -> Mapping[str, ServedSeriesRows]:
        """Return the served observation groups and their rows for each covered member of a
        read of `member_facts`."""
        year = self.elected_years(member_facts, [tuple(member_facts)])[0]
        return self._served_in(member_facts, year)

    def served_picks(
        self, member_facts: Mapping[str, MemberFacts], picks: Sequence[Sequence[str]]
    ) -> list[PickServed]:
        """What a read of each of `picks`, some of the members `member_facts`, serves. Under
        `latest` each is counted in the year its own members elect, as its resubmit reads
        them, with one coverage read for the elections and one for each year elected."""
        years = self.elected_years(member_facts, picks)
        reads: dict[int | None, dict[str, MemberFacts]] = {}
        for year, svs in zip(years, picks, strict=True):
            reads.setdefault(year, {}).update((sv, member_facts[sv]) for sv in svs)
        served = {year: self._served_in(members, year) for year, members in reads.items()}
        return [
            PickServed(_pick_series(served[year], svs), None if year is None else str(year))
            for year, svs in zip(years, picks, strict=True)
        ]

    def elected_years(
        self, member_facts: Mapping[str, MemberFacts], picks: Sequence[Sequence[str]]
    ) -> list[int | None]:
        """The year a `latest` read of each of `picks` serves, None for one with no year to elect
        and under any other window."""
        if self.years != "latest" or not any(picks):
            return [None] * len(picks)
        return self.coverage.elected_years(
            selections=[
                SeriesSelection(variables=svs, bound=self._bound(names))
                for names, svs in self._by_roles(member_facts).items()
            ],
            reads=picks,
            admits=self._admits(member_facts),
        )

    def _by_roles(self, members: Iterable[str]) -> dict[RoleNames, list[str]]:
        by_roles: dict[RoleNames, list[str]] = {}
        for sv in members:
            if (names := self.coverage.role_names.get(sv)) is not None:
                by_roles.setdefault(names, []).append(sv)
        return by_roles

    def _admits(self, member_facts: Mapping[str, MemberFacts]) -> Callable[[str, str], bool]:
        """Whether a member's elected dataset publishes a facet."""
        datasets = elected_datasets(member_facts)
        metadata = self.coverage.facet_metadata

        def admits(sv: str, facet_id: str) -> bool:
            found = metadata.get(facet_id)
            return publishes(datasets, sv, _FacetSource(found.provenance_id if found else None))

        return admits

    def count(self, member_facts: Mapping[str, MemberFacts]) -> ServedRows:
        """The rows a read of `member_facts` serves, as `measure_election.served_rows` counts
        them over `served`. The count sums the arrays each read keeps, so its work per
        observation group is in numpy, with one decoded value per variable."""
        year = self.elected_years(member_facts, [tuple(member_facts)])[0]
        rows = 0
        exact = True
        bulk_facets: set[str] = set()
        for read in self._class_reads(member_facts, year):
            held = read.retained.masks.any(axis=1)
            variables = read.variables(held)
            rows += read.retained.rows()
            exact = (
                exact
                and bool(read.retained.group_exact[held].all())
                and all(read.converts[sv] for sv in variables)
            )
            if self.bulk_read:
                bulk_facets.update(*(read.found.variables[sv].facet_ids for sv in variables))
        return ServedRows(rows=rows, exact=exact and len(bulk_facets) <= 1)

    def _served_in(
        self, member_facts: Mapping[str, MemberFacts], family_year: int | None
    ) -> Mapping[str, ServedSeriesRows]:
        """What `served` returns, where a `latest` read serves `family_year`."""
        served: dict[str, dict[ServedSeries, SeriesRows]] = {}
        for read in self._class_reads(member_facts, family_year):
            for (sv, recipient, donor), years, exact in zip(
                read.found.keys(),
                year_bits(read.retained.masks),
                read.retained.group_exact.tolist(),
                strict=True,
            ):
                if not years:
                    continue
                served.setdefault(sv, {})[(sv, f"{recipient}|{donor}")] = SeriesRows(
                    rows=years.bit_count(),
                    exact=exact and read.converts[sv],
                    years=years,
                    bulk_facets=(
                        read.found.variables[sv].facet_ids if self.bulk_read else frozenset()
                    ),
                )
        return served

    def _class_reads(
        self, member_facts: Mapping[str, MemberFacts], family_year: int | None
    ) -> Iterator[_ClassRead]:
        """The coverage read of each role class of `member_facts` that finds an observation
        group, where a `latest` read serves `family_year`."""
        window = self.years if isinstance(self.years, TimeWindow) else None
        latest = self.years == "latest"
        metadata = self.coverage.facet_metadata
        admits = self._admits(member_facts)
        conversion = self.conversion
        counted = conversion if isinstance(conversion, CountedConversion) else None
        for names, svs in self._by_roles(member_facts).items():
            role_names: dict[Role, str] = {
                role: name
                for role, name in (("recipient", names.recipient), ("donor", names.donor))
                if name is not None
            }
            bound = self._bound(names)
            found = self.coverage.series_years(
                variables=svs,
                bound=bound,
                admits=admits,
                first_year=window.start_year if window is not None else None,
                last_year=window.end_year if window is not None else None,
                latest=(
                    ({} if family_year is None else dict.fromkeys(svs, family_year))
                    if latest
                    else None
                ),
                kept_years=(
                    coverage_kept_years(counted, role_names) if counted is not None else None
                ),
                include=window.opt_in if window is not None else frozenset(),
                with_facets=self._totals_cut(names) is not None
                and retained_with_facets(self.party_totals, converted=conversion is not None),
                facets_limit=party_totals_rules.SAMPLED_CUT_ROWS,
            )
            if found is None:
                continue
            retained = retain(
                found,
                role_names=role_names,
                totals=self.party_totals,
                facet_metadata=metadata,
                horizon=self.coverage.horizon,
                converted=conversion is not None,
            )
            yield _ClassRead(
                found=found,
                retained=retained,
                converts={
                    sv: counted_exact(
                        not self.facets_pinned,
                        conversion,
                        units=(
                            found_facet.unit if (found_facet := metadata.get(f)) else None
                            for f in kept.facet_ids
                        ),
                    )
                    for sv, kept in found.variables.items()
                },
            )

    def _totals_cut(self, names: RoleNames) -> TotalsCut | None:
        """The party-totals cut of the observation groups of roles `names`, `None` where the
        answer keeps totals or the roles have no open party role."""
        if self.party_totals is None:
            return None
        roles = tuple((name, "") for name in (names.recipient, names.donor) if name is not None)
        return self.party_totals.cut([roles])

    def _bound(self, names: RoleNames) -> BoundRoles:
        roles: tuple[tuple[Role, str | None], ...] = (
            ("donor", names.donor),
            ("recipient", names.recipient),
        )
        return {
            role: frozenset(dcids)
            for role, declared in roles
            if declared is not None and (dcids := self.probe_entities.get(declared))
        }


def role_served_filter(
    shape: ShapeDraft,
    probe_entities: Mapping[str, Sequence[str]],
    *,
    open_axes: frozenset[RoleAxis],
    years: PlanYears,
    coverage: CoverageIndex,
    facets_pinned: bool,
    plan: ReadPlan | None,
    conversion: CountConversion = None,
    party_totals: LeftOutTotals | None = None,
) -> RoleServedFilter | None:
    """The in-memory served test of an answer over `shape` read by `plan` under
    `conversion` (`RoleServedFilter`), or None for a subject-place family, whose served
    test needs graph reads."""
    if not is_role_bearing(shape) or "observationAbout" in probe_entities:
        return None
    return RoleServedFilter(
        probe_entities=probe_entities,
        open_axes=open_axes,
        years=years,
        coverage=coverage,
        facets_pinned=facets_pinned,
        bulk_read=isinstance(plan, BulkPlan),
        conversion=conversion,
        party_totals=party_totals,
    )


def _plan_series(
    plan: PairPlan, *, facets_pinned: bool, conversion: CountConversion
) -> Mapping[str, ServedSeriesRows]:
    """Group the plan's served observations by `StatVar` and count each group's rows
    in the years `conversion` keeps (`download.series_rows`). Treat counts as upper
    bounds under `facets_pinned`. Otherwise use the download's exactness rule
    (`unit.conversion.counted_exact`)."""
    counted = conversion if isinstance(conversion, CountedConversion) else None
    found: dict[str, dict[ServedSeries, SeriesRows]] = {}
    for s in plan.served:
        kept = counted.kept_years(dict(s.role_tuple)) if counted is not None else None
        rows, exact = series_rows(s, plan.years_read(s, plan.years), kept)
        if rows:
            found.setdefault(s.stat_var, {})[s.key] = SeriesRows(
                rows=rows,
                exact=counted_exact(
                    exact and not facets_pinned, conversion, units=(f.unit for f in s.group)
                ),
            )
    return found


@dataclass(frozen=True)
class _PickPopulation:
    """The members a pick of some slot's options reads from, before antichain reduction,
    and their constraints."""

    members: Mapping[str, MemberFacts]
    constraints: Mapping[str, Mapping[str, str]]

    def picks(self, prop: str, values: Sequence[str]) -> dict[str, list[str]]:
        """For each of `values`, the members a pick of it on `prop` reads: those including it
        or a descendant, reduced to their antichain-minimal members as a mint reduces the
        family that pick resolves."""
        admitted = members_by_value({sv: c.get(prop) for sv, c in self.constraints.items()}, values)
        return {
            value: minimal_constraint_svs(svs, {sv: self.constraints[sv] for sv in svs})
            for value, svs in admitted.items()
        }


def _pick_population(
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    served_filter: RoleServedFilter,
    *,
    index_only: bool,
) -> _PickPopulation | None:
    """The members an answer over `shape` under `bindings` reads from (`query_members`).
    None when `index_only` and neither the code index decides the family nor the catalogue
    contains it whole for the shape (`held_family_exact`): a graph-walked family has the
    answer's bindings alone, so it cannot stand for bindings that differ from them,
    while a complete catalogue family includes every member under those bindings."""
    role_keys = entity_role_keys(served_filter.probe_entities, open_axes=served_filter.open_axes)
    query = shape_query(shape, bindings, role_keys.bound, open_role_keys=role_keys.open)
    members, index_sourced = query_members(shape, query)
    if index_only and not index_sourced and not held_family_exact(shape):
        return None
    return _PickPopulation(
        members=members, constraints={sv: m.read_constraints() for sv, m in members.items()}
    )


type _PickGroup = tuple[Literal["elected", "population", "other_class"], str | None]
"""The members a pick is counted over (`option_axis_facts`): those of the dataset its
election serves, by provenance, those of the population it is drawn from, by the bound
property it leaves open, None for the answer's own, or those of another role class, by the
property picked."""


class _IndexPick(NamedTuple):
    """The members a pick of one option reads where the code index decides the picks, and
    the dataset its election serves them from."""

    dataset: str | None
    members: dict[str, MemberFacts]
    """The antichain-minimal members of the family the pick elects, in pick order."""


def _index_option_picks(
    query: FamilyQuery, prop: str, values: Sequence[str]
) -> dict[str, _IndexPick] | None:
    """For each of `values`, the members a pick of it on `prop` reads when the code index
    decides the picks: the family the index elects for `query` with `prop` bound to the
    value (`dfo_data_tools.indexes.code_index.views.members.option_families`), reduced to its antichain-minimal members,
    as a mint reduces the family that pick resolves. A pick another dataset serves reads
    that dataset's rows. None when the index does not decide the picks, or `query` names a
    dataset that does not publish its five-tuple."""
    try:
        families = option_families(get_index(), query, prop, values)
    except SourceNotInFamily:
        return None
    if families is None:
        return None
    picks: dict[str, _IndexPick] = {}
    for value, family in families.items():
        rows = {row.dcid: row for row in family.rows}
        constraints = {dcid: dict(row.constraint_properties) for dcid, row in rows.items()}
        picks[value] = _IndexPick(
            dataset=family.provenance,
            members={
                sv: IndexMemberFacts(row=rows[sv], dataset=family.provenance)
                for sv in minimal_constraint_svs(list(constraints), constraints)
            },
        )
    return picks


def _known_option_members(
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    prop: str,
    values: Sequence[str],
    role_keys: RoleKeys,
) -> dict[str, dict[str, MemberFacts]]:
    """For each of `values` whose members are known, the members a pick of it on the bound
    slot `prop` reads where the graph walk decides the family: those a resubmit's walks
    resolved (`ShapeDraft.bound_option_members`), or those the mint elects from the variables
    the code index lists for the five-tuple (`listed_group`). Reads no graph. A listed
    five-tuple's variables are whole, so a value none of them includes beside the other bound
    slots has no members and serves nothing. A value left out is undecided. Outside a block
    that counts bound options (`AnswerProfile.counts_bound_options`) no value is known,
    so the slot is not counted."""
    if not answer_profile.current().counts_bound_options:
        return {}
    if shape.bound_option_members is not None and prop in shape.bound_option_members:
        walked = shape.bound_option_members[prop]
        return {value: dict(found) for value in values if (found := walked.get(value))}
    return _listed_option_members(shape, bindings, prop, values, role_keys)


def _other_class_values(
    shape: ShapeDraft,
    bound: Mapping[str, Collection[str]],
    prop: str,
    values: Sequence[str],
    role_keys: RoleKeys,
) -> list[str]:
    """Those of `values`, which no member of the answer's population includes, that a variable
    the code index lists for the five-tuple includes on `prop` beside the values `bound`
    admits, while it declares every role a pick states and no property a pick's query has no
    slot for. The population has one role class, and a pick can elect another: IMF credit
    states its provider and the debt total does not."""
    if not values:
        return []
    keys = role_keys.bound | role_keys.open
    slots = shape_slot_properties(shape) | bound.keys()
    rows = {
        row.dcid: row.constraint_properties[prop]
        for row in shape_listed_rows(shape)
        if prop in row.constraint_properties
        and row.constraint_properties.keys() <= slots
        and all(row.constraint_properties.get(p) in admitted for p, admitted in bound.items())
        and covers_role_keys(tuple(row.observation_properties), keys)
    }
    return [value for value, found in members_by_value(rows, values).items() if found]


def _listed_option_members(
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    prop: str,
    values: Sequence[str],
    role_keys: RoleKeys,
) -> dict[str, dict[str, MemberFacts]]:
    """For each of `values`, the members the mint elects for a pick of it on `prop` from the
    variables the code index lists for the five-tuple (`listed_group`), none where no variable
    includes the value beside the other bound slots. A value the election leaves undecided is
    left out, and so is every value of a five-tuple the index does not list."""
    index = get_index()
    known: dict[str, dict[str, MemberFacts]] = {}
    axis = next((slot.axis for slot in shape.slot_keys if slot.property_dcid == prop), "how")
    others = [b for b in bindings if b.property_dcid != prop]
    for value in values:
        query = shape_query(
            shape,
            [
                *others,
                SlotBindingDraft(axis=axis, property_dcid=prop, kind="value", value_dcids=[value]),
            ],
            role_keys.bound,
            open_role_keys=role_keys.open,
        )
        if query.five_tuple not in index.listed_by_five_tuple:
            return {}
        if index_decides(index, query):
            continue
        try:
            group = listed_group(index, query, member_cap=shared_enumerator().member_cap)
        except (
            MemberEnumerationTooLarge,
            MemberRoleDisagreement,
            DegenerateObservationProperties,
            MultiValuedConstraint,
        ):
            continue
        if group is not None:
            known[value] = {
                m.stat_var: walked_member_facts(query.five_tuple, m) for m in group.members
            }
        elif not any(
            confirm_member(dcid, arcs, five_tuple=query.five_tuple, slots=query.slots).member
            for dcid, arcs in (listed_family_arcs(index, query) or {}).items()
        ):
            known[value] = {}
    return known


def _family_rows(
    shape: ShapeDraft, query: FamilyQuery, served_filter: RoleServedFilter
) -> ServedRows | None:
    """The rows of the family `query` resolves in the code index a mint serves and
    `served_filter` serves, or None when the index does not decide the family."""
    members, index_sourced = shape_member_facts(shape, query)
    if not index_sourced:
        return None
    minimal = minimal_constraint_svs(
        list(members), {sv: member.read_constraints() for sv, member in members.items()}
    )
    return served_filter.count({sv: members[sv] for sv in minimal})


def option_axis_facts(
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    *,
    menus: Mapping[str, Sequence[str]],
    plan: ReadPlan | None,
    member_facts: Mapping[str, MemberFacts],
    served_members: Collection[str],
    served_filter: RoleServedFilter | None,
    facets_pinned: bool,
    conversion: CountConversion = None,
) -> tuple[OptionServedFact, ...]:
    """Return the observation groups and rows each option would serve for what and how
    slots in `menus` (property to option value dcids). `served_members` are the variables
    the answer has rows of. `member_facts` can hold more, the population they were elected from.

    Under `latest` an option counts in the year its pick's own members elect, or for a
    subject-place family in the newest period they reach, since the pick is a `latest`
    read of them alone. That period can differ from the answer's.

    A role-bearing family counts in memory (`served_filter`), each option over the members
    its pick reads: the family the code index elects with the option bound where the index
    decides the picks (`_index_option_picks`), so a pick another dataset serves counts that
    dataset's rows, else those of the pick's population, reduced as that pick's family is
    (`_PickPopulation.picks`). Each pick counts the facets of the dataset its election
    serves, though another pick elects another dataset for a row both publish. An
    unbound slot's pick reads the answer's family, whether the code index or the mint's
    graph walk decides it, so an answer serving its family total still counts the parts a
    pick would serve. A bound slot's pick reads the family with that slot left unbound and
    every other binding kept, which only the code index resolves without a graph walk. In a
    graph-walked family each option reads the members the mint resolves for it where they are
    known (`_known_option_members`), and stays uncounted where they are not
    (`OptionServedFact.undecided`). Under an answer that leaves flow axes
    open, a pick whose members do not declare every open axis gets a zero count
    (`_serving_open_keys`). A menu counted at zero for every option is dropped, since a pick
    reads the coverage the count reads and has no data either. The exception is a menu that
    offers a value of a variable the answer has rows of, which gets no fact and stays uncounted
    (`_contradicts_answer`).

    A subject-place family's served test needs graph reads, so an unbound slot uses the
    observation groups `plan` holds, elected for each pick alone (`_plan_facts`), unless none of their variables
    declares it: an answer serving its family total leaves the slot to the coverage probe
    (`_maybe_enrich_slot_options`), as it does every bound slot. A family the code index
    decides with more than one eligible dataset does not get any fact, since a pick may elect a
    dataset the plan does not read (`_options_may_elect_elsewhere`). The probe counts its
    menus, each option over the dataset its election serves. A subject-place plan is
    always a pair plan. Only a role-bearing read plans in bulk (`read_plan.plan_role_read`),
    and every role-bearing answer has a served filter (`role_served_filter`). Without a
    plan no slot is counted. `facets_pinned` marks the plan's counts upper bounds, as
    `RoleServedFilter.facets_pinned` does the filter's, and the plan's groups keep the
    years `conversion` keeps, as `RoleServedFilter.conversion` does the filter's.
    """
    if plan is None:
        return ()
    bound = bound_values_from_bindings(bindings)
    slot_properties = dict.fromkeys(
        prop
        for slot in shape.slot_keys
        if (prop := slot.property_dcid) is not None
        and prop in menus
        and slot.axis in ("what", "how")
    )
    if served_filter is None:
        if not isinstance(plan, PairPlan) or _options_may_elect_elsewhere(shape, bindings):
            return ()
        return _plan_facts(
            [prop for prop in slot_properties if prop not in bound],
            menus,
            plan=plan,
            member_facts=member_facts,
            facets_pinned=facets_pinned,
            conversion=conversion,
        )
    role_keys = entity_role_keys(served_filter.probe_entities, open_axes=served_filter.open_axes)
    # Each pick is counted over the members of the group it reads from: the dataset its
    # election serves, or the population it is drawn from. A row two datasets publish thus
    # counts the facets of each pick's dataset. The picks of one group overlap, so they
    # share its coverage reads (`RoleServedFilter.served_picks`).
    groups: dict[_PickGroup, dict[str, MemberFacts]] = {}
    prop_picks: dict[str, dict[str, tuple[_PickGroup, Sequence[str]]]] = {}
    undecided: dict[str, frozenset[str]] = {}
    answer_population: _PickPopulation | None = None
    for prop in slot_properties:
        pick_bindings = without_values(bindings, {prop}) if prop in bound else bindings
        index_picks = _index_option_picks(
            shape_query(shape, pick_bindings, role_keys.bound, open_role_keys=role_keys.open),
            prop,
            menus[prop],
        )
        if index_picks is not None:
            prop_picks[prop] = {}
            for value, pick in index_picks.items():
                group = ("elected", pick.dataset)
                groups.setdefault(group, {}).update(pick.members)
                prop_picks[prop][value] = (
                    group,
                    _serving_open_keys(pick.members, list(pick.members), role_keys.open),
                )
            continue
        if prop in bound:
            population = _pick_population(shape, pick_bindings, served_filter, index_only=True)
            group = ("population", prop)
        else:
            if answer_population is None:
                answer_population = _pick_population(
                    shape, bindings, served_filter, index_only=False
                )
            population = answer_population
            group = ("population", None)
        if population is not None:
            groups[group] = dict(population.members)
            picked = population.picks(prop, menus[prop])
            prop_picks[prop] = {
                value: (group, _serving_open_keys(population.members, svs, role_keys.open))
                for value, svs in picked.items()
            }
            unheld = _other_class_values(
                shape, bound, prop, [value for value, svs in picked.items() if not svs], role_keys
            )
            if unheld:
                elsewhere = _listed_option_members(shape, bindings, prop, unheld, role_keys)
                other = ("other_class", prop)
                groups[other] = {
                    sv: m for members in elsewhere.values() for sv, m in members.items()
                }
                prop_picks[prop] |= {
                    value: (other, _serving_open_keys(members, list(members), role_keys.open))
                    for value, members in elsewhere.items()
                }
                undecided[prop] = frozenset(unheld) - elsewhere.keys()
                for value in undecided[prop]:
                    del prop_picks[prop][value]
        elif known := _known_option_members(shape, bindings, prop, menus[prop], role_keys):
            groups[group] = {sv: m for members in known.values() for sv, m in members.items()}
            prop_picks[prop] = {
                value: (group, _serving_open_keys(members, list(members), role_keys.open))
                for value, members in known.items()
            }
            undecided[prop] = frozenset(menus[prop]) - known.keys()
    counted: dict[tuple[str, str], PickServed] = {}
    for group, members in groups.items():
        asked = {
            (prop, value): svs
            for prop, grouped in prop_picks.items()
            for value, (read, svs) in grouped.items()
            if read == group
        }
        counts = served_filter.served_picks(members, list(asked.values()))
        counted.update(zip(asked, counts, strict=True))
    facts: list[OptionServedFact] = []
    for prop, grouped in prop_picks.items():
        picks = {value: svs for value, (_group, svs) in grouped.items()}
        fact = _served_fact(
            prop,
            {value: counted[prop, value] for value in picks},
            undecided=undecided.get(prop, frozenset()),
        )
        if not _contradicts_answer(fact, picks, served_members, shape_id=shape.shape_id):
            facts.append(fact)
    return tuple(facts)


def _options_may_elect_elsewhere(shape: ShapeDraft, bindings: Sequence[SlotBindingDraft]) -> bool:
    """Whether a pick of an option of an answer over `shape` under `bindings` may elect a
    dataset other than the answer's: the code index decides the family and more than one
    dataset is eligible for it (`dfo_data_tools.indexes.code_index.views.members.eligible_datasets`). The answer's plan
    has only its dataset's observations, so it cannot count such an option."""
    query = shape_query(shape, bindings, ())
    index = get_index()
    return index_decides(index, query) and len(eligible_datasets(index, query)) > 1


def _served_fact(
    prop: str, counted: Mapping[str, PickServed], *, undecided: frozenset[str] = frozenset()
) -> OptionServedFact:
    return OptionServedFact(
        property=prop,
        served={value: pick.series for value, pick in counted.items()},
        undecided=undecided,
        elected={value: p for value, pick in counted.items() if (p := pick.elected) is not None},
    )


def _pick_series(
    served: Mapping[str, ServedSeriesRows], members: Sequence[str]
) -> ServedSeriesRows:
    """The served observation groups for a pick of `members`."""
    return {key: rows for sv in members for key, rows in served.get(sv, {}).items()}


def _serving_open_keys(
    facts: Mapping[str, MemberFacts], members: Sequence[str], open_keys: frozenset[str]
) -> list[str]:
    """The members a pick reading `members` counts under an answer leaving `open_keys`
    open: all of them when each declares a role on every open key (`covers_role_keys`),
    else none. A pick whose elected members leave an open axis undeclared serves the
    total, and its resubmit, which inherits the answer's `open_roles`, refuses
    `open_role_unavailable`, so its option gets a zero count."""
    if not open_keys:
        return list(members)
    if all(covers_role_keys(facts[sv].read_declared_roles(), open_keys) for sv in members):
        return list(members)
    return []


def _contradicts_answer(
    fact: OptionServedFact,
    picks: Mapping[str, Sequence[str]],
    served_members: Container[str],
    *,
    shape_id: str,
) -> bool:
    """Whether `fact` counts zero for every option though a pick of one (`picks`) reads a
    variable the answer has rows of (`served_members`), logged as a warning. That option has
    data, so the count is wrong, as when its facets lack metadata, and the
    menu stays uncounted. A menu whose picks read other variables alone counts zero when they
    have no data for the answer's entities and years."""
    if any(fact.served.values()) or not any(
        sv in served_members for members in picks.values() for sv in members
    ):
        return False
    logger.warning(
        "option counting found no served series for any option of %r on shape_id=%r, though "
        "the answer serves a variable one of them reads; leaving the menu uncounted",
        fact.property,
        shape_id,
    )
    return True


def _plan_facts(
    properties: Sequence[str],
    menus: Mapping[str, Sequence[str]],
    *,
    plan: PairPlan,
    member_facts: Mapping[str, MemberFacts],
    facets_pinned: bool,
    conversion: CountConversion,
) -> tuple[OptionServedFact, ...]:
    """Count each option in `properties` from the plan of its own variables
    (`PairPlan.over_members`), as a pick reads them: `plan` elects one facet group for all its
    members, and an option whose variables are in another unit still has a group of its own.
    Reads no graph: an option whose own facets tie, which only a graph read settles, is
    undecided (`OptionServedFact.undecided`). Skip a property that none of the variables
    `plan` serves declares (`option_axis_facts`)."""
    members = {sv: member_facts[sv].read_constraints() for sv in plan.members if sv in member_facts}
    # Options with the same variables, as a parent with one child, share a plan.
    pick_plans: dict[frozenset[str], PickServed | None] = {}

    def pick(svs: Sequence[str]) -> PickServed | None:
        read = frozenset(svs)
        if read not in pick_plans:
            try:
                pick_plan = plan.over_members(read)
            except VariableBreadthUnreadError:
                pick_plans[read] = None
                return None
            served = _plan_series(pick_plan, facets_pinned=facets_pinned, conversion=conversion)
            pick_plans[read] = PickServed(
                _pick_series(served, svs),
                latest_period(
                    dates[1]
                    for s in pick_plan.served
                    if (dates := pick_plan.series_dates(s)) is not None
                )
                if plan.years == "latest"
                else None,
            )
        return pick_plans[read]

    answered = {s.stat_var for s in plan.served}
    facts: list[OptionServedFact] = []
    for prop in properties:
        values = {sv: c.get(prop) for sv, c in members.items()}
        # Served statistical variables none of which declares the slot are its family total, and an
        # option binds a part the answer does not read: they cannot count it.
        if all(value is None for sv, value in values.items() if sv in answered):
            continue
        admitted = members_by_value(values, menus[prop])
        picks = {value: pick(svs) for value, svs in admitted.items()}
        facts.append(
            _served_fact(
                prop,
                {value: served for value, served in picks.items() if served is not None},
                undecided=frozenset(value for value, served in picks.items() if served is None),
            )
        )
    return tuple(facts)


def _current_values(slots: Sequence[Slot]) -> dict[str, frozenset[str]]:
    """Each bound slot's property and the value dcids it is bound to."""
    current: dict[str, frozenset[str]] = {}
    for slot in slots:
        if slot.key.property is None:
            continue
        binding = slot.binding
        if binding.kind == "value":
            refs = [binding.value.ref]
        elif binding.kind == "set":
            refs = [v.ref for v in binding.values]
        else:
            continue
        current[slot.key.property.ref] = frozenset(r.ref for r in refs if r is not None)
    return current


def count_slot_options(
    slot_options: Sequence[SlotOptions],
    facts: Sequence[OptionServedFact],
    slots: Sequence[Slot],
) -> list[SlotOptions]:
    """Count each slot menu `facts` covers and drop the options it would serve nothing for.

    Every producer of slot menus passes its menus through here before the Spec is built, and
    the coverage probe and trailing `slot_options` events start from the result, so an
    option dropped here reaches none of them. An option's `served_rows` and
    `served_rows_exact` are the rows its slot's fact says a pick of it would serve
    (`OptionServedFact.rows`). The current value of a bound slot in `slots` stays whatever
    its count, and an option the fact leaves undecided stays uncounted. A menu no fact covers
    is returned as given, uncounted; a menu left with no option is dropped.
    """
    by_property = {fact.property: fact for fact in facts}
    current = _current_values(slots)
    counted: list[SlotOptions] = []
    for so in slot_options:
        fact = by_property.get(so.key.property.ref) if so.key.property is not None else None
        if fact is None:
            counted.append(so)
            continue
        kept = current.get(fact.property, frozenset())
        options: list[SlotOption] = []
        for o in so.options:
            if o.value.ref is None or o.value.ref.ref in fact.undecided:
                options.append(o)
                continue
            found = fact.rows(o.value.ref.ref)
            if found.rows or o.value.ref.ref in kept:
                options.append(
                    o.model_copy(
                        update={"served_rows": found.rows, "served_rows_exact": found.exact}
                    )
                )
        if options:
            counted.append(so.model_copy(update={"options": options}))
    return counted


class CountedSlotOptions(NamedTuple):
    """An answer's counted slot menus and the facts they were counted from, which a
    same-shape merge unions to count the merged menus (`RegionResult.option_axis_facts`)."""

    options: list[SlotOptions]
    facts: tuple[OptionServedFact, ...]


def counted_slot_options(
    slot_options: Sequence[SlotOptions],
    *,
    slots: Sequence[Slot],
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    plan: ReadPlan | None,
    member_facts: Mapping[str, MemberFacts],
    served_filter: RoleServedFilter | None,
    facets_pinned: bool,
    conversion: CountConversion = None,
) -> CountedSlotOptions:
    """An answer's grounded slot menus counted from its facts (`option_axis_facts`,
    `count_slot_options`). `facets_pinned` is whether the answer's identity binds a facet
    value, which makes every count an upper bound, and `conversion` how its unit request
    changes the counts (`unit.conversion.counted_conversion`). An answer that leaves
    slot menus out lists none and counts none (`AnswerProfile.lists_no_slot_menu`)."""
    if answer_profile.current().lists_no_slot_menu:
        return CountedSlotOptions(options=[], facts=())
    facts = option_axis_facts(
        shape,
        bindings,
        menus={
            so.key.property.ref: [o.value.ref.ref for o in so.options if o.value.ref is not None]
            for so in slot_options
            if so.key.property is not None
        },
        plan=plan,
        member_facts=member_facts,
        served_members=stat_vars_with_points(plan),
        served_filter=served_filter,
        facets_pinned=facets_pinned,
        conversion=conversion,
    )
    return CountedSlotOptions(count_slot_options(slot_options, facts, slots), facts)


def measure_served_counter(
    served_filter: RoleServedFilter | None,
) -> Callable[[BaseIdentity], ServedRows | None] | None:
    """The rows a resubmit of a sibling measure's identity would serve, counted as a bound
    slot's options are (`_family_rows`), for `spec_build`'s measure alternatives. None for
    a subject-place family. The counter returns None for an identity whose family the
    index does not decide."""
    if served_filter is None:
        return None

    def count(identity: BaseIdentity) -> ServedRows | None:
        if not isinstance(identity.shape, IdentityShapeSchema):
            return None
        # Count only the index family, without adding members to the synthetic shape.
        shape = replace(synthetic_shape_for_identity(identity.shape), sv_arc_facts_complete=False)
        return _family_rows(shape, identity_query(identity), served_filter)

    return count


def merged_served_filter(filters: Sequence[RoleServedFilter | None]) -> RoleServedFilter | None:
    """The served test of a same-shape merge of answers tested by `filters`: each role's
    entities unioned in first-seen order, as the merged identity binds them. The merged
    test pins facets and reads in bulk when any answer's does, and keeps the years their
    conversions keep (`unit.conversion.merged_conversion`). None when an answer has no
    test or the answers read different years, coverage, open axes or party-totals cuts."""
    if not filters or any(f is None for f in filters):
        return None
    tests = [f for f in filters if f is not None]
    first = tests[0]
    if any(
        t.years != first.years
        or t.coverage is not first.coverage
        or t.open_axes != first.open_axes
        or t.party_totals != first.party_totals
        for t in tests
    ):
        return None
    entities: dict[str, list[str]] = {}
    for test in tests:
        for role, dcids in test.probe_entities.items():
            entities.setdefault(role, [])
            entities[role].extend(d for d in dcids if d not in entities[role])
    return RoleServedFilter(
        probe_entities=entities,
        open_axes=first.open_axes,
        years=first.years,
        coverage=first.coverage,
        facets_pinned=any(t.facets_pinned for t in tests),
        bulk_read=any(t.bulk_read for t in tests),
        conversion=merged_conversion([t.conversion for t in tests]),
        party_totals=first.party_totals,
    )


def _uncounted(so: SlotOptions) -> bool:
    """Whether no option of `so` includes served rows, so the coverage probe counts it."""
    return all(o.served_rows is None for o in so.options)


def _pick_members(
    shape: ShapeDraft,
    bindings: Sequence[SlotBindingDraft],
    menus: Sequence[SlotOptions],
    role_keys: RoleKeys,
) -> dict[str, dict[str, list[str] | None]]:
    """For each menu's property and each of its options, the members a pick of that option
    reads. Where the code index decides the picks, each reads the family the index elects
    with the option bound (`_index_option_picks`), so a pick another dataset serves reads
    that dataset's rows. Otherwise each reads, as `_PickPopulation.picks` selects them, the
    members of the pick's population including the option or a descendant, reduced to their
    antichain-minimal members. An unbound slot's pick reads the answer's population, a
    bound slot's the population with that slot left unbound (`query_members`).

    An option no member includes maps to an empty list when the population is exact, so the
    pick serves nothing, and to None when it is not, so the option stays uncounted. A
    bound slot's option whose members are known apart from the population
    (`_known_option_members`) reads those where the population has none. A
    population is exact when the code index decides it, when the catalogue's tables have its
    family whole (`held_family_exact`), whatever the bindings, or for an unbound slot when the
    shape has its family exactly (`ShapeDraft.sv_arc_facts_complete`). A walked family
    has the answer's bindings alone, so it cannot rule out an option of a bound slot.
    A pick whose members do not declare every open key of `role_keys` reads none of them
    (`_serving_open_keys`).
    """
    bound = bound_values_from_bindings(bindings)
    picks: dict[str, dict[str, list[str] | None]] = {}
    for so in menus:
        if so.key.property is None:
            continue
        prop = so.key.property.ref
        is_bound = prop in bound
        query = shape_query(
            shape,
            without_values(bindings, {prop}) if is_bound else bindings,
            role_keys.bound,
            open_role_keys=role_keys.open,
        )
        values = [o.value.ref.ref for o in so.options if o.value.ref is not None]
        index_picks = _index_option_picks(query, prop, values)
        if index_picks is not None:
            picks[prop] = {
                value: _serving_open_keys(pick.members, list(pick.members), role_keys.open)
                for value, pick in index_picks.items()
            }
            continue
        members, index_sourced = query_members(shape, query)
        exact = (
            index_sourced
            or held_family_exact(shape)
            or (not is_bound and shape.sv_arc_facts_complete)
        )
        population = _PickPopulation(
            members=members, constraints={sv: m.read_constraints() for sv, m in members.items()}
        )
        picks[prop] = {
            value: counted
            if (counted := _serving_open_keys(members, svs, role_keys.open)) or exact
            else None
            for value, svs in population.picks(prop, values).items()
        }
        unknown = [value for value in values if picks[prop][value] is None]
        if is_bound and unknown:
            known = _known_option_members(shape, bindings, prop, unknown, role_keys)
            picks[prop].update(
                (value, _serving_open_keys(members, list(members), role_keys.open))
                for value, members in known.items()
            )
    return picks


def _counted_from_probe(so: SlotOptions, kept: frozenset[str]) -> SlotOptions:
    """`so` after the coverage probe: each option the probe counted dropped when it serves
    nothing, unless it is the slot's current value (`kept`). An option the probe could not
    count does not keep any count."""
    return so.model_copy(
        update={
            "options": [
                o
                for o in so.options
                if o.served_rows != 0 or (o.value.ref is not None and o.value.ref.ref in kept)
            ]
        }
    )


_LOST_PROBE_ERRORS = (*READ_DEADLINE_ERRORS, GraphInfraError)
"""What a probe read is lost to, which leaves the options it would have counted or named as
they stand."""


def _maybe_enrich_slot_options(
    shape_draft: ShapeDraft,
    bindings: list[SlotBindingDraft],
    slot_options: list[SlotOptions],
    *,
    identity_version: IdentityVersion,
    entities: Mapping[str, list[str]],
    open_axes: frozenset[RoleAxis],
    date_request: DateRequest | None,
    graph: EngineGraphClient,
    materialise_graph: GraphReader | None,
    place_dcids: list[str] | None = None,
    include_option_coverage: bool,
    facets_pinned: bool,
) -> tuple[list[SlotOptions], Warning | None]:
    """Count the menus `count_slot_options` left uncounted from the coverage probe, when
    enabled. Graph failures preserve the original options.

    `slot_options` are counted menus (`count_slot_options`). A menu with a served count is
    returned as given: its count is exact and the probe, which conditions on the place
    alone, would only weaken it. Each uncounted menu is probed (`standard_option_coverage`)
    over the members a pick of each option reads (`_pick_members`), each option counted
    from the observation groups that pick serves, and an option with zero count dropped unless it is
    the slot's current value (`_counted_from_probe`). A menu left empty is dropped.
    Disabled coverage, a missing `materialise_graph`, or nothing to probe returns inputs
    unchanged. A lost read (`_LOST_PROBE_ERRORS`) also returns the original options with its
    warning (`probe_results.lost_probe`), distinguishing failure from an empty result.
    A member counts only the facets of the dataset elected once its option is bound to the
    family query `bindings`, the role keys of `entities` and `open_axes` state, else of the
    family they elect (`standard_option_coverage`). `facets_pinned`, whether the answer's identity binds
    a facet, makes every probed count an upper bound.
    """
    pending = [i for i, so in enumerate(slot_options) if _uncounted(so)]
    if not include_option_coverage or not pending:
        return slot_options, None
    try:
        role_keys = entity_role_keys(entities, open_axes=open_axes)
        query = shape_query(shape_draft, bindings, role_keys.bound, open_role_keys=role_keys.open)
        member_facts, _index_sourced = shape_member_facts(shape_draft, query)
        menus = [slot_options[i] for i in pending]
        probed = standard_option_coverage(
            identity_version=identity_version,
            shape=shape_draft,
            slot_options=menus,
            entities=entities,
            graph=graph,
            materialise_graph=materialise_graph,
            date_request=date_request,
            place_dcids=place_dcids,
            datasets=elected_datasets(member_facts),
            pick_members=_pick_members(shape_draft, bindings, menus, role_keys),
            facets_pinned=facets_pinned,
            query=query,
        )
    except _LOST_PROBE_ERRORS as exc:
        logger.warning(
            "option_coverage probe failed for shape_id=%r; returning uncovered slot_options",
            shape_draft.shape_id,
            exc_info=True,
        )
        return slot_options, lost_probe(
            exc,
            "option coverage probe",
            f" for shape {shape_draft.shape_id!r}; slot options returned without coverage.",
        ).losing("slot")
    current = {
        b.property_dcid: frozenset(b.value_dcids)
        for b in bindings
        if b.property_dcid and b.kind in ("value", "set")
    }
    enriched = list(slot_options)
    for i, so in zip(pending, probed, strict=True):
        prop = so.key.property.ref if so.key.property is not None else None
        enriched[i] = _counted_from_probe(so, current.get(prop, frozenset()))
    return [so for so in enriched if so.options], None


def _build_and_enrich_entity_options(
    shape_draft: ShapeDraft,
    role_entities: Mapping[str, list[str]],
    entities: list[Entity],
    sv_dcids: list[str],
    *,
    date_request: DateRequest | None,
    graph: EngineGraphClient,
    sdmx: EngineSdmxClient,
    include_option_coverage: bool,
    role_axis_facts: Sequence[RoleAxisFactInput] = (),
    place_dcids: list[str] | None = None,
) -> tuple[list[EntityOptions], list[EntityOptions], Warning | None]:
    """Build open-role options and return raw options, response options, and an optional warning.

    Raw options retain known dcids with dcid labels for streamed probes. Coverage enables real
    labels in response options. Disabled coverage returns empty response lists, while role facts
    and counts are available on `ResolvedSpec`. A lost label read returns raw options with its
    warning (`probe_results.lost_probe`). Empty facts return two empty lists and no warning.
    The shared call signature includes `role_entities` and `entities`. Confirmed populations
    come from `role_axis_facts`, and their party kinds from the datasets of `sv_dcids`.
    """
    raw = _entity_options_from_facts(role_axis_facts)
    if not raw:
        return [], [], None
    if not include_option_coverage:
        return raw, _entity_options_count_only(role_axis_facts), None
    try:
        return raw, _enrich_entity_options(raw, graph=graph, sv_dcids=sv_dcids), None
    except _LOST_PROBE_ERRORS as exc:
        logger.warning(
            "entity_options label probe failed for shape_id=%r; returning unlabelled entity_options",
            shape_draft.shape_id,
            exc_info=True,
        )
        return (
            raw,
            raw,
            lost_probe(
                exc,
                "entity options label probe",
                f" for shape {shape_draft.shape_id!r}; entity options returned with dcid-only "
                "labels.",
            ).losing("entity"),
        )


def _stream_slot_options_events(
    spec_id: str,
    shape_draft: ShapeDraft,
    bindings: list[SlotBindingDraft],
    slot_options: list[SlotOptions],
    *,
    identity_version: IdentityVersion,
    entities: Mapping[str, list[str]],
    open_axes: frozenset[RoleAxis],
    date_request: DateRequest | None,
    graph: EngineGraphClient,
    sdmx: EngineSdmxClient,
    materialise_graph: GraphReader | None,
    place_dcids: list[str] | None = None,
    entity_options: list[EntityOptions] | None = None,
    facet_probe: FacetProbe | None = None,
    coverage: CoverageIndex,
    deadline: float | None,
    facets_pinned: bool,
    variable_labels: Mapping[str, str],
) -> _OptionProbeResult:
    """Probe options and return trailing events and warnings after the response event.

    A lost read (`_LOST_PROBE_ERRORS`) preserves slot/entity options and adds a warning. Facet
    failures return an empty list with a warning. Other errors propagate. Empty slot entries and facet axes are
    omitted, while a nonempty slot whose candidates all have `coverage=None` emits an event. Every
    supplied entity entry emits, including one with unknown membership. Facets follow slot
    probes to reuse graph caches. Places the UN front door refused during the probes include an
    `un_system_unavailable` warning, since the answer's warnings are built before this runs.
    Its variables are named from `variable_labels`, the names of the Spec's members.
    """

    with recording_un_blocked_places() as un_blocked:
        enriched, warn = _maybe_enrich_slot_options(
            shape_draft,
            bindings,
            slot_options,
            identity_version=identity_version,
            entities=entities,
            open_axes=open_axes,
            date_request=date_request,
            graph=graph,
            materialise_graph=materialise_graph,
            place_dcids=place_dcids,
            include_option_coverage=True,
            facets_pinned=facets_pinned,
        )
        enriched_entities: list[EntityOptions] = []
        entity_warn: Warning | None = None
        if entity_options:
            try:
                # `variable_labels` is keyed by the Spec's member statistical variables.
                enriched_entities = _enrich_entity_options(
                    entity_options, graph=graph, sv_dcids=variable_labels
                )
            except _LOST_PROBE_ERRORS as exc:
                logger.warning(
                    "entity_options label probe failed for spec_id=%r; returning unlabelled "
                    "entity_options",
                    spec_id,
                    exc_info=True,
                )
                enriched_entities = entity_options
                entity_warn = lost_probe(
                    exc,
                    "entity options label probe",
                    f" for spec {spec_id!r}; entity options returned with dcid-only labels.",
                ).losing("entity")

        facet_options: list[FacetOptions] = []
        facet_warn: Warning | None = None
        if facet_probe is not None:
            facet_options, facet_warn = _maybe_build_facet_options(
                facet_probe,
                graph=graph,
                coverage=coverage,
                deadline=deadline,
            )

    events: list[_OptionEvent] = [
        SlotOptionsEvent(spec_id=spec_id, key=so.key, options=so.options, truncated=so.truncated)
        for so in enriched
        if so.options
    ]
    warns = [warn.model_copy(update={"spec_id": spec_id})] if warn is not None else []

    events.extend(
        EntityOptionsEvent(
            spec_id=spec_id,
            entity_ref=eo.entity_ref,
            role=eo.role,
            options=eo.options,
            truncated=eo.truncated,
        )
        for eo in enriched_entities
    )
    if entity_warn is not None:
        warns.append(entity_warn.model_copy(update={"spec_id": spec_id}))

    events.extend(
        FacetOptionsEvent(spec_id=spec_id, axis=fo.axis, options=fo.options, truncated=fo.truncated)
        for fo in facet_options
        if fo.options
    )
    if facet_warn is not None:
        warns.append(facet_warn.model_copy(update={"spec_id": spec_id}))
    refused = un_unavailable_warning(un_blocked, labels=variable_labels)
    if refused is not None:
        warns.append(refused.model_copy(update={"spec_id": spec_id}))

    return tuple(events), tuple(warns)


def _launch_slot_options_task(
    spec_id: str,
    shape_draft: ShapeDraft,
    bindings: list[SlotBindingDraft],
    slot_options: list[SlotOptions],
    *,
    identity_version: IdentityVersion,
    entities: Mapping[str, list[str]],
    open_axes: frozenset[RoleAxis],
    date_request: DateRequest | None,
    graph: EngineGraphClient,
    sdmx: EngineSdmxClient,
    materialise_graph: GraphReader | None,
    place_dcids: list[str] | None = None,
    entity_options: list[EntityOptions] | None = None,
    facet_probe: FacetProbe | None = None,
    coverage: CoverageIndex,
    deadline: float | None,
    facets_pinned: bool,
    variable_labels: Mapping[str, str],
) -> asyncio.Task[_OptionProbeResult]:
    """Run the probe in a worker thread and return its task without awaiting it.

    `create_owned_task` assigns abandoned-task cleanup to the request scope. `resolve_variable`
    returns while the probe runs.
    """
    return create_owned_task(
        asyncio.to_thread(
            _stream_slot_options_events,
            spec_id,
            shape_draft,
            bindings,
            slot_options,
            identity_version=identity_version,
            entities=entities,
            open_axes=open_axes,
            date_request=date_request,
            graph=graph,
            sdmx=sdmx,
            materialise_graph=materialise_graph,
            place_dcids=place_dcids,
            entity_options=entity_options,
            facet_probe=facet_probe,
            coverage=coverage,
            deadline=deadline,
            facets_pinned=facets_pinned,
            variable_labels=variable_labels,
        )
    )


class _ObservedFacets(NamedTuple):
    """`by_sv`: each `StatVar`'s candidate facets, the ones a pin's refusal is judged against.
    `windowed`: every candidate with a point inside the window, its `StatVar` and its in-window
    points. `every_unit`: under a national-currency unit pin, the same read before each
    place keeps only its facets in its currency, which the unit axis lists; None when
    no such pin narrowed the read."""

    by_sv: dict[str, list[Facet]]
    windowed: list[tuple[str, Facet, int]]
    every_unit: _ObservedFacets | None = None


def _pinned_national_currencies(pins: FacetPins) -> Mapping[str, str] | None:
    """Each place's national currency by ISO code when `pins` bind the unit to it
    (`ConversionCatalogue.national_currencies`), None for any other unit pin. With no
    conversion catalogue loaded, raises a retryable `EngineInfraError`."""
    if not isinstance(pins.bindings.get("unit"), IdentityFacetValueNationalCurrency):
        return None
    catalogue = current_conversion_catalogue()
    if catalogue is None:
        raise EngineInfraError(
            "no conversion catalogue is loaded, so each place's national currency is unread"
        )
    return catalogue.national_currencies


def _observed_facets(
    sv_dcids: Sequence[str],
    probe_entities: Mapping[str, Sequence[str]],
    *,
    years: PlanYears,
    graph: EngineGraphClient,
    coverage: CoverageIndex,
    datasets: ElectedDatasets = NO_DATASETS,
    national_currencies: Mapping[str, str] | None = None,
) -> _ObservedFacets:
    """Read each `StatVar`'s candidate facets from the source its pin refusal reads, a member
    of an index-resolved family keeping only those its elected dataset publishes
    (`datasets`), the facets a mint of the Spec can serve.

    Under a unit pinned to each place's national currency (`national_currencies`, each
    place's ISO code), each subject entity keeps only its facets in its currency, as the
    answer serves it (`facets.currency_native_matches`), and a place with no national
    currency, or a role-bearing read, which knows no place's currency, keeps none. The
    read before that narrowing is `_ObservedFacets.every_unit`.

    Subject entities (`observationAbout`) read cached graph facets per entity, the facets
    `facet_refusals.facet_refusal` judges unwindowed. Include a facet in the window if it
    has a point under `years`, and count the points every plan
    election weighs it by (`read_plan.points_in_years`).
    Role-bearing statistical variables read `dfo_data_tools.materialise.facets.candidates.role_bearing_facets` over the coverage index
    instead: the bound roles' rows within `years`, with a role the map omits left open, the
    rows the role paths' refusals judge, each containing the points served under `years`
    (`plan_series.opt_in`): with no opt-in, none of a source's partial period and none of a
    projection pair, so a facet a read serves nothing of is left out, as
    `points_in_years` counts a subject facet. Materialisation selects from the same
    candidates. No graph or SDMX request is made on that path, and a `StatVar` the index does
    not cover is left out. With no range, or `latest`, every observation counts. The one
    period a `latest` read serves each `StatVar` (`dfo_data_tools.materialise.vocabulary.window.latest_period`) does not
    narrow a facet's weight.
    """
    year_window = years if isinstance(years, TimeWindow) else None
    subject = list(probe_entities.get("observationAbout") or [])
    by_sv: dict[str, list[Facet]] = {}
    windowed: list[tuple[str, Facet, int]] = []
    if subject:
        # The unit menu lists every currency the scope admits. Lift the publisher code's
        # unit filter (`dfo_data_tools.indexes.binding.catalogue.unit_lifted_reads`) and apply the identity's unit below.
        with unit_lifted_reads():
            facets_batch = graph.observation_facets_batch(list(sv_dcids), subject, needs_dates=True)
        for sv in sv_dcids:
            by_sv[sv] = published(
                datasets,
                sv,
                (f for entity in subject for f in facets_batch.get(sv, {}).get(entity, [])),
            )
            windowed.extend(
                (sv, facet, n) for facet in by_sv[sv] if (n := points_in_years(facet, years))
            )
        if national_currencies is None:
            return _ObservedFacets(by_sv, windowed)
        own_by_sv = {
            sv: published(
                datasets,
                sv,
                (
                    f
                    for entity in subject
                    if (code := national_currencies.get(entity)) is not None
                    for f in currency_native_matches(
                        facets_batch.get(sv, {}).get(entity, []), "unit", code
                    )
                ),
            )
            for sv in sv_dcids
        }
        return _ObservedFacets(
            own_by_sv,
            [
                (sv, facet, n)
                for sv, facets in own_by_sv.items()
                for facet in facets
                if (n := points_in_years(facet, years))
            ],
            every_unit=_ObservedFacets(by_sv, windowed),
        )
    for sv, facets in role_bearing_facet_candidates_of(
        stat_vars=sv_dcids,
        role_bindings=probe_entities,
        coverage=coverage,
        first_year=year_window.start_year if year_window is not None else None,
        last_year=year_window.end_year if year_window is not None else None,
        include=opt_in(years),
    ).items():
        by_sv[sv] = published(datasets, sv, facets)
        windowed.extend((sv, facet, facet.obs_count) for facet in by_sv[sv])
    if national_currencies is None:
        return _ObservedFacets(by_sv, windowed)
    return _ObservedFacets(
        {sv: [] for sv in by_sv}, [], every_unit=_ObservedFacets(by_sv, windowed)
    )


def _facet_options(
    sv_dcids: Sequence[str],
    probe_entities: Mapping[str, Sequence[str]],
    *,
    years: PlanYears,
    graph: EngineGraphClient,
    coverage: CoverageIndex,
    pins: FacetPins = NO_PINS,
    datasets: ElectedDatasets = NO_DATASETS,
    deadline: float | None,
    axes: Sequence[FacetAxis] = get_args(FacetAxis),
) -> list[FacetOptions]:
    """List the facet values on `axes` a pin serves alongside the spec's other pins.

    `probe_entities` maps each bound role to its entities (`_observed_facets` reads it). A
    value is offered when pinning it together with `pins`' bindings on the other axes is
    not refused, `facet_refusals.pin_admitted` over every `StatVar`'s candidates, and a facet
    including it that honours those other pins has an observation inside `years`: binding a
    value with no point in the window returns `no_data` with reason `no_observations`. A
    value only some statistical variables include is withheld, since its pin is refused. The value
    replaces the existing pin on its axis, so a pinned axis lists its alternatives. Values come from `dfo_data_tools.materialise.facets.facets.facet_axis_value`, the rule a pinned ref
    matches. On a `NULL_REF_FACET_AXES` axis, facets that declare no value form one more
    option, with no `ref`, which a null identity ref pins. It is listed only beside a
    declared value, so an axis no facet declares stays omitted. Rank by summed in-window
    observation points, descending, then dcid, ascending, with the ref-less option last
    among equals. Results cap at `settings().max_options` and mark truncation. Beside a unit
    pinned to each place's national currency, the provenance and method axes read each
    place's facets in its currency alone, and the unit axis every facet
    (`_observed_facets`).
    Omit axes without values. Cached facet reads avoid duplicate graph calls. Resolve labels
    in one batch and use the dcid for unnamed nodes. Provenances join no batch: each is named
    by `refs.provenance_labels`. Source is always `observed`.
    """
    if not sv_dcids:
        return []
    narrowed = _observed_facets(
        sv_dcids,
        probe_entities,
        years=years,
        graph=graph,
        coverage=coverage,
        datasets=datasets,
        national_currencies=_pinned_national_currencies(pins),
    )
    observed_by_axis = {
        axis: (narrowed.every_unit or narrowed) if axis == "unit" else narrowed for axis in axes
    }
    axis_counts: dict[FacetAxis, dict[str | None, int]] = {axis: {} for axis in axes}
    for axis, observed in observed_by_axis.items():
        for sv, facet, n_in_window in observed.windowed:
            dcid = facet_axis_value(facet, axis)
            if (dcid is not None or axis in NULL_REF_FACET_AXES) and pins_admit_facet(
                graph, facet, pins, except_axis=axis, sv=sv, deadline=deadline
            ):
                axis_counts[axis][dcid] = axis_counts[axis].get(dcid, 0) + n_in_window
    for axis, counts in axis_counts.items():
        refused = [
            d
            for d in counts
            if not pin_admitted(
                graph, axis, d, observed_by_axis[axis].by_sv, pins, deadline=deadline
            )
        ]
        for dcid in refused:
            del counts[dcid]
        if list(counts) == [None]:
            counts.clear()

    provenance_dcids = [d for d in axis_counts.get("provenance", {}) if d is not None]
    all_dcids = list(
        dict.fromkeys(
            d
            for axis, counts in axis_counts.items()
            if axis != "provenance"
            for d in counts
            if d is not None
        )
    )
    labels = graph.node_labels_batch(all_dcids) if all_dcids else {}
    labels.update(provenance_labels(provenance_dcids, graph, deadline=deadline))

    result: list[FacetOptions] = []
    for axis in axes:
        counts = axis_counts[axis]
        if not counts:
            continue
        ranked = sorted(
            counts, key=lambda dcid, counts=counts: (-counts[dcid], dcid is None, dcid or "")
        )
        truncated = len(ranked) > settings().max_options
        value_kind: ValueKind = "source" if axis == "provenance" else "enum_value"
        options = [
            SlotOption(
                value=SlotValue(
                    ref=None
                    if dcid is None
                    else GraphRef(ref=dcid, label=facet_value_label(axis, labels.get(dcid, dcid))),
                    value_kind=value_kind,
                )
            )
            for dcid in ranked[: settings().max_options]
        ]
        result.append(
            FacetOptions(axis=axis, options=options, truncated=truncated, source="observed")
        )
    return result


def _maybe_build_facet_options(
    probe: FacetProbe,
    *,
    graph: EngineGraphClient,
    coverage: CoverageIndex,
    deadline: float | None,
) -> tuple[list[FacetOptions], Warning | None]:
    """Build facet options over `probe`, on the axes the answer lists
    (`unshown_reads.facet_menu_axes`). A lost read returns `[]` with a warning.

    Facet options come only from observed values, so a successful empty probe returns `[]`.
    """
    try:
        return (
            _facet_options(
                probe.sv_dcids,
                probe.probe_entities,
                years=probe.years,
                graph=graph,
                coverage=coverage,
                pins=probe.pins,
                datasets=probe.datasets,
                deadline=deadline,
                axes=facet_menu_axes(),
            ),
            None,
        )
    except _LOST_PROBE_ERRORS as exc:
        logger.warning(
            "facet_options build failed for sv_dcids=%r entities=%r; returning no facet_options",
            probe.sv_dcids,
            probe.probe_entities,
            exc_info=True,
        )
        lost = lost_probe(exc, "facet options build", "; facet_options was not populated.")
        return [], lost.losing("facet")


# Probe inputs follow _stream_slot_options_events' positional fields, then its
# `facets_pinned`, `variable_labels` and `date_request` from the probed Spec. A missing
# facet probe skips facets. `entity_options` includes the raw list for streamed events.
_SlotOptionsProbe = tuple[
    str,
    ShapeDraft,
    list[SlotBindingDraft],
    list[SlotOptions],
    Mapping[str, list[str]],
    frozenset[RoleAxis],
    "list[str] | None",
    "list[EntityOptions] | None",
    "FacetProbe | None",
    bool,
    Mapping[str, str],
    "DateRequest | None",
]


async def _gather_slot_options_events(
    probes: list[_SlotOptionsProbe],
    *,
    identity_version: IdentityVersion,
    graph: EngineGraphClient,
    sdmx: EngineSdmxClient,
    materialise_graph: GraphReader | None,
    coverage: CoverageIndex,
    deadline: float | None,
) -> _OptionProbeResult:
    """Run candidate probes concurrently in worker threads and combine their events and warnings.

    The candidate path returns one `RegionResult` with a single deferred task for all specs.
    """
    groups = await asyncio.gather(
        *[
            asyncio.to_thread(
                _stream_slot_options_events,
                spec_id,
                shape,
                bindings,
                raw_options,
                identity_version=identity_version,
                entities=entities,
                open_axes=open_axes,
                date_request=date_request,
                graph=graph,
                sdmx=sdmx,
                materialise_graph=materialise_graph,
                place_dcids=place_dcids,
                entity_options=entity_options,
                facet_probe=facet_probe,
                coverage=coverage,
                deadline=deadline,
                facets_pinned=facets_pinned,
                variable_labels=variable_labels,
            )
            for (
                spec_id,
                shape,
                bindings,
                raw_options,
                entities,
                open_axes,
                place_dcids,
                entity_options,
                facet_probe,
                facets_pinned,
                variable_labels,
                date_request,
            ) in probes
        ]
    )
    events = tuple(ev for group_events, _ in groups for ev in group_events)
    warns = tuple(w for _, group_warns in groups for w in group_warns)
    return events, warns
