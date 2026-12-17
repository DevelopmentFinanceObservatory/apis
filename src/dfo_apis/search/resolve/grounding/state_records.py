from __future__ import annotations

import asyncio
import copy
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field, fields, is_dataclass, replace
from enum import Enum
from functools import partial
from types import BuiltinFunctionType, FunctionType, MethodType
from typing import TYPE_CHECKING, Literal, cast

from pydantic import BaseModel

from dfo_apis.search.families.places.place import ConsultedPresence
from dfo_apis.search.families.series.facts import read_name
from dfo_apis.search.families.shape import ShapeDraft, is_role_bearing, role_names_by_axis
from dfo_apis.search.families.values.bound_values import (
    query_members,
    shape_member_facts,
    shape_population_arcs,
)
from dfo_apis.search.families.values.measure_election import (
    RoleKeys,
    identity_query,
    index_decides_membership,
    shape_query,
    shape_vocabulary,
)
from dfo_apis.search.families.values.measure_families import MeasurePartition, query_bound_values
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.models.doors.request import Operation
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import QUERY_QUALIFIER_DROPPED
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.spec.trace import ResolvedQualifier
from dfo_apis.search.models.terms.grammar import GraphRef
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.models.terms.vocab import EntityRoleKey
from dfo_apis.search.reading.matches.qualifier_lookup import normalize
from dfo_apis.search.reading.matches.qualifier_match import QualifierMatch, read_qualifiers
from dfo_apis.search.reading.words.function_words import FUNCTION_WORDS
from dfo_apis.search.render.facts.departure_fact import DepartureFact
from dfo_apis.search.resolve.grounding.materialise_step import Departed
from dfo_apis.search.resolve.places.place_context import default_scope_stat_vars
from dfo_apis.search.resolve.places.wholes.whole_totals import whole_total_warnings
from dfo_apis.search.retrieval.materialise.results import (
    Materialised,
    MaterialisedCandidates,
    NoDataDraft,
    UnsupportedDraft,
)
from dfo_apis.search.retrieval.materialise.role_resolve import role_members_served
from dfo_apis.search.retrieval.materialise.standard_members import default_scope_members
from dfo_apis.search.retrieval.plans.read_plan import minimal_constraint_svs
from dfo_apis.search.retrieval.units.departures import WarningKey, measure_not_applied, warning_key
from dfo_apis.search.runtime.degraded_reads import DegradedReads
from dfo_apis.search.scope.sources import SourceScope
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.binding.catalogue import UnUnserved
from dfo_data_tools.indexes.code_index.model.scope_conventions import RolePopulation
from dfo_data_tools.indexes.code_index.model.shared import get_index, get_measure_index
from dfo_data_tools.indexes.code_index.model.types import BroadReading, summable_axes
from dfo_data_tools.indexes.code_index.tokens import word_tokens
from dfo_data_tools.indexes.code_index.views.members import FamilyQuery
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.graph import GraphReader

if TYPE_CHECKING:
    from dfo_apis.search.reading.model_reads.exclusion_read import LeftOut
    from dfo_apis.search.resolve.election.requirements import Judgement
    from dfo_apis.search.resolve.options.place_options import PlaceOptionsPool
    from dfo_apis.search.resolve.options.population_memo import OptionsPopulationMemo
    from dfo_apis.search.scope.composite import CompositeMint
    from dfo_data_tools.indexes.series_coverage.index import CoverageIndex

__all__ = [
    "EngineOptions",
    "MintedComposite",
    "UnLeg",
    "raised_facts",
    "whole_totals_as_read",
]


# A served measure partition and its sibling partitions (`measure_families.observed_measure_family`).
type MeasureFamily = tuple[MeasurePartition | None, tuple[MeasurePartition, ...]]


@dataclass(frozen=True, slots=True, kw_only=True)
class BindingElsewhere:
    """The shapes another shape's candidate menu reads as bound elsewhere (`found`,
    `house_shapes.binding_elsewhere`), beside every input they were built from: the
    recalled shapes, the source scope, the part's pinned matches and its operations."""

    shapes: tuple[ShapeDraft, ...]
    scope: SourceScope | None
    pinned_part_matches: dict[frozenset[str], tuple[QualifierMatch, ...]]
    operations: tuple[Operation, ...]
    found: list[ShapeDraft]


@dataclass(frozen=True, slots=True, kw_only=True)
class MintedComposite:
    """A definite answer minted as the composite `mint` names (`spec_build.build_spec`):
    `read` is the identity its rows were read for, the composite's table identity with each
    population role open within its members, and `populations` the roles bound to a
    population (`identity_edit.TableRead.populations`), as a resubmit of the composite reads
    them (`resubmit.resolve_spec_resubmit`)."""

    mint: CompositeMint
    read: BaseIdentity
    populations: Mapping[str, RolePopulation]


def whole_totals_as_read(
    spec: Spec, minted: MintedComposite | None, *, coverage: CoverageIndex
) -> list[Warning]:
    """`whole_total_available` for `spec` (`whole_totals.whole_total_warnings`), read over the
    identity its rows were read for: where `spec` is the Spec minted as `minted`, the
    composite's table identity, read within its populations (`MintedComposite.read`,
    `MintedComposite.populations`), else the identity in `spec`."""
    if minted is None:
        return whole_total_warnings(
            spec, identity=spec.definition.identity, populations=None, coverage=coverage
        )
    return whole_total_warnings(
        spec, identity=minted.read, populations=minted.populations, coverage=coverage
    )


def raised_facts(departed: Iterable[Departed]) -> dict[WarningKey, DepartureFact]:
    """Each departure fact in `departed` under the key of the warning that discloses it."""
    return {warning_key(warning): fact for warning, fact in departed}


@dataclass(frozen=True, slots=True)
class AnswerMark:
    """What a part had raised and judged when a producer started on its definite answer
    (`ResolveState.mark_answer`): its warnings, departure facts, re-election warning and
    judgement. A refused answer restores them (`ResolveState.restore`), so it contributes
    no warning, departure fact or judgement."""

    warnings: tuple[Warning, ...]
    departure_facts: Mapping[WarningKey, DepartureFact]
    reelection_warning: Warning | None
    judgement: Judgement | None


@dataclass(frozen=True, slots=True, kw_only=True)
class EngineOptions:
    """Optional enrichments and clients for resolve and resubmit calls.

    Defaults preserve the baseline answer without enrichment.
    """

    # Probe each returned Spec's slot options and embed coverage (one graph call per slot).
    include_option_coverage: bool = False
    # Probe slot coverage in the background. The caller awaits the task after yielding the response.
    # Independent of include_option_coverage and leaves returned slot options unchanged.
    stream_slot_options: bool = False
    # Embed observations for definite Specs, using full small groups or a bounded latest-points preview.
    include_observations: bool = False
    # Fetch observations in the background, independently of include_observations.
    stream_observations: bool = False
    # GraphReader passed to each observations-preview call. `None` is forwarded as-is.
    materialise_graph: GraphReader | None = None
    # SdmxClient passed to observations-preview calls alongside `materialise_graph`.
    materialise_sdmx: MaterialiseSdmxClient | None = None
    # Rate table cache passed to observations-preview calls. `None` is forwarded as-is.
    rate_cache: RateTableCache | None = None
    # Request-scoped memo passed to `build_place_options_events`. `None` skips the lookup.
    population_memo: OptionsPopulationMemo | None = None
    # Request-scoped pool passed with `population_memo`. `None` skips place-option tasks.
    place_options_pool: PlaceOptionsPool | None = None
    # Monotonic deadline for graph and SDMX reads. `None` means unbounded.
    deadline: float | None = None
    # Years a resubmit's preview reads rows in, with members elected under the identity's
    # window (`fetch.build_observations`). `None` reads the plan's years. A composite's
    # component read sets the years the component serves.
    preview_years: frozenset[int] | None = None


def bound_role_dcids(
    shape: ShapeDraft, resolved_entities: Mapping[str, Sequence[str]]
) -> dict[EntityRoleKey, tuple[str, ...]]:
    """Map each bound wire role to its dcids. Subject-only shapes return `{}`.

    Unlike `open_role_axis`, this records every bound axis, including both
    origin and destination, so no-data guards can preserve query direction.
    """
    if not is_role_bearing(shape):
        return {}
    bound: dict[EntityRoleKey, tuple[str, ...]] = {}
    for axis, name in role_names_by_axis(shape).items():
        dcids = resolved_entities.get(name)
        if dcids:
            bound[axis] = tuple(dcids)
    return bound


def elected_stat_vars(
    mat_result: Materialised | MaterialisedCandidates | NoDataDraft | UnsupportedDraft | None,
    shape_draft: ShapeDraft,
    *,
    allow_shape_draft_fallback: bool = False,
) -> list[GraphRef] | None:
    """Return confirmed statistical variables from the materialise result, or `None`.

    Only role-incompatible terminals may opt into the ShapeDraft's
    confirmed-member fallback. Labels use each member's `->name` arc among the members the
    shape stands for (`shape_population_arcs`), falling back to its dcid.
    """
    sv_dcids: list[str] | None = None
    if isinstance(mat_result, (Materialised, NoDataDraft)):
        sv_dcids = mat_result.sv_dcids
    if not sv_dcids:
        # This role refusal can precede a surviving-member list. The elected shape
        # was already graph-confirmed, so it can use the terminal fallback.
        materialise_role_refusal = (
            isinstance(mat_result, NoDataDraft) and mat_result.reason == "role_incompatible"
        )
        if (
            not allow_shape_draft_fallback
            or (mat_result is not None and not materialise_role_refusal)
            or not isinstance(shape_draft, ShapeDraft)
        ):
            return None
        sv_dcids = list(shape_draft.sv_arc_facts or ())
    if not sv_dcids:
        return None
    # materialise runs only after bind sets `shape_draft`.
    arc_facts = shape_population_arcs(shape_draft)
    return [
        GraphRef(ref=dcid, label=read_name(arc_facts.get(dcid, {}), dcid) or dcid)
        for dcid in sv_dcids
    ]


def served_stat_vars(
    shape: ShapeDraft, bindings: Sequence[SlotBindingDraft], role_keys: RoleKeys
) -> list[str]:
    """The statistical variables a Datasets mint serves for the Spec `shape` grounds under `bindings` with
    its places bound under `role_keys`, in member order.

    A subject-only shape's are the members `standard_resolve` reads at their default
    place scope (`standard_members.default_scope_members`), the family the mint keeps and the
    members the resolve answers through. A role-bearing shape's are `served_members` over
    `shape_query`."""
    if not is_role_bearing(shape):
        return default_scope_members(shape, list(bindings), role_keys.bound)
    return served_members(
        shape, shape_query(shape, bindings, role_keys.bound, open_role_keys=role_keys.open)
    )


@dataclass(frozen=True)
class TakerStatVars:
    """The statistical variables of a shape taking a default scope under its bindings: those a mint serves
    for it (`served_stat_vars`), which its place context takes the scopes of, and those its
    presence read covers (`presence_stat_vars`)."""

    served: tuple[str, ...]
    covered: tuple[str, ...]


def presence_stat_vars(
    shape: ShapeDraft, bindings: Sequence[SlotBindingDraft], role_keys: RoleKeys
) -> list[str]:
    """The statistical variables a default-scope presence read covers for `shape` answered under
    `bindings` with its places bound under `role_keys`. Every reader of that presence for
    the shape reads within them: the read itself (`place_bindings.group_stat_vars`),
    the facet prewarm (`candidates.prewarm_places`), the place context and the resolve.

    For a shape that stands for members past its recall they are first the members a mint
    serves for it under `bindings` (`served_stat_vars`): a shape with a catalogue family
    (`ShapeDraft.held_family`) and one narrowed from a family's members
    (`ShapeDraft.walk_seeds`), whose members are not read. Those are the members
    `standard_resolve` reads at their scope under `bindings`, whose scopes the answer
    takes, so they come first, and a caller that consults them also passes them as `consulted`
    (`place.read_default_presence`). A reader that changes the bindings, as unbinding does,
    tops the presence up over the shape's statistical variables for the new ones (`presence_covering`).
    Then come the members included when the shape itself is recalled (`default_scope_stat_vars`,
    which refuses an index-sourced shape), which the availability check probes. A role-bearing
    shape does not take any default scope and covers none."""
    if is_role_bearing(shape):
        return []
    past_recall = shape.held_family is not None or shape.walk_seeds is not None
    return covered(shape, served_stat_vars(shape, bindings, role_keys) if past_recall else ())


def covered(shape: ShapeDraft, served: Sequence[str]) -> list[str]:
    """What `presence_stat_vars` returns for `shape`, given the statistical variables a mint serves for it
    under its bindings."""
    if is_role_bearing(shape):
        return []
    recalled = default_scope_stat_vars([shape]) if shape.walk_seeds is None else []
    past_recall = shape.held_family is not None or shape.walk_seeds is not None
    return list(dict.fromkeys([*(served if past_recall else ()), *recalled]))


def identity_served_stat_vars(identity: BaseIdentity, shape: ShapeDraft) -> list[str]:
    """The statistical variables a Datasets mint serves for a resubmitted `identity`, in member order.

    `shape` has its members exactly (`ShapeDraft.sv_arc_facts_complete`): the family the
    mint's walk resolves for the identity (`elected_role_class_shape`). `ResubmitWalk`
    runs without recalled seeds. The mint resolves an identity the code
    index decides through the index (`index_decides_membership`), so for that identity the
    index's family answers."""
    if index_decides_membership(identity):
        shape = replace(shape, sv_arc_facts_complete=False)
    return served_members(shape, identity_query(identity))


def served_members(shape: ShapeDraft, query: FamilyQuery) -> list[str]:
    """The statistical variables a Datasets mint serves for `shape` under `query`.

    The population is the one `shape_member_facts` resolves. For a query the code index
    decides, that is the elected dataset's family (`dfo_data_tools.indexes.code_index.views.members.index_family`), and
    the mint serves its antichain-minimal rows. For a shape the index does not decide, it is
    the walked family once the mint's walk settles the members, which then exactly match the shape (`elected_role_class_shape`), and the shape's members otherwise, which
    the answer flags `membership_unverified`. A shape that stands for a family the catalogue
    has a catalogue family (`ShapeDraft.held_family`) whose members are confirmed against
    the query's bound values, so its
    population is the one `query_members` confirms for the query's slots, as the walk
    would. A role-bearing population is reduced to the members the answer lists
    (`role_resolve.role_members_served`), and any other to its antichain-minimal members."""
    read = query_members if shape.held_family is not None else shape_member_facts
    member_facts, index_sourced = read(shape, query)
    if is_role_bearing(shape) and not index_sourced:
        return role_members_served(
            member_facts, query_bound_values(query), query.role_keys, query.open_role_keys
        )
    return minimal_constraint_svs(
        list(member_facts), {sv: member.read_constraints() for sv, member in member_facts.items()}
    )


# Why the presence read an alternate's default scope needs did not complete: no worker of
# the alternates' presence pool was free, the presence source failed, or it timed out.
AlternateUnevaluatedReason = Literal["no_capacity", "upstream_error", "timed_out"]


def qualifier_dropped_warning(phrase: str) -> Warning:
    """The `query_qualifier_dropped` warning for a qualifier phrase the answer does not
    apply."""
    return Warning(
        code=QUERY_QUALIFIER_DROPPED,
        severity="degraded",
        message=f'The requested qualifier "{phrase}" was not applied.',
    )


@dataclass(frozen=True)
class CodeRule:
    """An answer meets the rule when its bindings bind one of `codes`, or a descendant
    (`CodeIndex.expansion`), on `property_dcid`, and leaves it unmet when its shape's slots
    have the property (`shape_vocabulary`) and its bindings bind none of them. An answer
    whose shape lacks the property is outside it: the code is the model's judgement of the
    measure.

    A rule with `excluded` set lists codes the request text says to leave out, and reads the
    other way: an answer meets it when it binds `property_dcid` and none of its values matches
    one of `codes` or lies under one, and leaves it unmet when it binds one or leaves the
    property open. `excluded` is the run of the request's words that names the codes
    ("grants" in "excluding grants and humanitarian aid"), `None` on every other rule."""

    property_dcid: str
    codes: tuple[str, ...]
    excluded: str | None = None


@dataclass(frozen=True)
class ValueRule:
    """The values a run of the request's words names by its graph label, as (property,
    value) pairs, and the code systems of the code terms the words overlap ("primary
    education" is the text of CRS purpose 11220). An answer applies the run as
    `query_records.judge_value_requirements` decides, and an answer whose shape declares a system in `code_systems` leaves the words to its code readers."""

    values: frozenset[tuple[str, str]]
    code_systems: frozenset[str] = frozenset()
    # The values of the set the bind drafted `values` in, for a value the words name among
    # others ("health and education"). An answer applies it when it applies the set by
    # membership and a binding or some selected member has the value. Empty otherwise.
    drafted_set: frozenset[tuple[str, str]] = frozenset()


@dataclass(frozen=True)
class MeasureRule:
    """A measure value the request's words name (`match`) that the elected shape does not
    include under the bindings it was elected with. An answer meets the rule when its shape
    includes the value or a value its settled bindings bind reads it
    (`qualifier_readings.answer_reads_measure`), which binding repair can bind after
    election: activitySource GrossDomesticProduction reads "gross". Otherwise it is judged
    as `code`, the `CodeRule` on the measure axis."""

    match: QualifierMatch
    code: CodeRule


# Where a requirement was recorded: a model tie the bindings leave unresolved ("tie"), the
# elected reading's measure phrases, coverage words and query records ("bind"), a run
# naming a value by its graph label ("value"), a value the bind drafted on a slot the
# elected reading lacks ("stray"), each value of such a set of two or more ("set_value"), a
# request-named value unbinding drops ("unbinding"), a value a resubmit posts and cannot
# apply ("posted"), a phrase the request text says to leave out ("exclusion"), or a value the
# phrase names that the elected reading binds and a candidate's shape cannot include
# ("unheld").
type RequirementOrigin = Literal[
    "tie",
    "bind",
    "value",
    "stray",
    "set_value",
    "unbinding",
    "posted",
    "exclusion",
    "unheld",
]


# How an answer is judged on a requirement: by its codes (`CodeRule`), by the measure value
# its words name (`MeasureRule`), by the values its words name (`ValueRule`), as unmet on
# every answer ("unbound", a query record of the elected reading no binding covers), or on none (`None`, a term no one slot clears, which
# departs unless a refusal names it).
type RequirementRule = CodeRule | MeasureRule | ValueRule | Literal["unbound"] | None


@dataclass(frozen=True)
class Requirement:
    """A term the request identifies that every final answer is judged against
    (`requirements.judge`), recorded once in the part's ledger (`ResolveState.requirements`).
    Nothing departs when it is recorded: the judgement of the final answer decides whether
    `departure` is emitted (`requirements.with_requirement_departures`).

    `term` is what a trace and a `qualifier_not_bound` refusal name when an answer leaves it
    unmet, and its normalised text is the requirement's `phrase`. `departure` is the
    warning and `measure_not_applied` fact that disclose it when no refusal names it,
    `None` when it names nothing (a value no name exists for). A departure several
    requirements include discloses each of their phrases. `alone` then discloses this one's
    phrase without the others, for when some of them do not need any disclosure. `generic` is a
    departure naming no phrase in particular ("A requested gender value was not applied."),
    true of any of its requirements left unapplied, so it discloses those of its phrases
    that need it whatever the others. `refuses` is `False` for a value only the bind model
    read (`value_labels.named_values` leaves it out). An answer is judged on it, and one leaving
    it unapplied discloses it and stands."""

    term: ResolvedQualifier
    origin: RequirementOrigin
    rule: RequirementRule = None
    departure: Departed | None = None
    alone: Departed | None = None
    generic: Departed | None = None
    refuses: bool = True

    @property
    def phrase(self) -> str:
        return normalize(self.term.text)


@dataclass(frozen=True, slots=True)
class PartExclusions:
    """The stretches of the request that leave something out and qualify one part's measure
    (`stretches`), and the requirements its answers are judged on for them (`requirements`,
    `exclusion_requirements`)."""

    stretches: tuple[LeftOut, ...] = ()
    requirements: tuple[Requirement, ...] = ()


def exclusion_requirements(
    per_part: Sequence[Sequence[LeftOut]], *, variables: Sequence[str]
) -> list[tuple[Requirement, ...]]:
    """The requirements that judge whether a part's answer leaves out what each stretch of
    the request that leaves something out ("not net", "excluding loans") and qualifies the
    part names: one tuple per part, `per_part[i]` its stretches and `variables[i]` the measure
    it answers. Each phrase is read once, whatever parts it qualifies.

    A stretch is judged on its words alone (`LeftOut.shown`), the words its blank
    removed, so an applied scope phrase it is quoted beside judges nothing. Each run of those
    words that names codes, read in every code system as
    `match_qualifiers` and `match_qualifier_ties` read them (a tie giving each of its rows),
    gives one rule per property, `excluded` associated with the run. When every word in a run also
    occurs in the part's variable, skip the run. For example, skip "ODA" in "not net ODA" for the
    variable "ODA". A value of an axis the measure's shape includes
    (`populationType`, `measuredProperty`, `measurementQualifier`) gives the `MeasureRule`
    a positive measure term gives, so an answer meets it when it does not read the value
    (`qualifier_readings.answer_reads_measure`): "GDP not in constant prices" answered in
    current prices leaves "constant prices" out. Any other property gives a `CodeRule`.

    Only a property whose values partition what it classifies is judged: a measure axis,
    whose values are alternative readings, and a code system declared `summable`. Binding
    another value of any other system says nothing of the excluded one: DAC2a's "official
    development assistance" counts its "humanitarian aid". A phrase with a run that names
    codes of no such property cannot be shown to be left out and does not give any requirement.

    A phrase is judged only when every word of what it leaves out (`LeftOut.things`, less
    function words) lies in one of its runs that names codes. A word no code names leaves
    the phrase unjudged, and so does a phrase that names no thing: "not net fragile" judges
    no answer, for "fragile" names no code, and "excluding French standard grants" judges
    none, for leaving out every standard grant leaves out more than the French ones.

    The requirements have no departure. The door that has the phrase discloses it unless
    every answer leaves out every run (`requirements.Judgement.met_exclusions`).
    """
    if not any(per_part):
        return [() for _ in per_part]
    index, measure_index = get_index(), get_measure_index()
    shape_axes = {axis.axis for axis in measure_index.axes if axis.kind == "shape"}
    partitioned = summable_axes(index.declarations) | {axis.axis for axis in measure_index.axes}
    read: dict[LeftOut, dict[str, list[QualifierMatch]] | None] = {}

    def words(text: str) -> set[str]:
        return {token.text.casefold() for token in word_tokens(text)}

    def runs_of(exclusion: LeftOut) -> dict[str, list[QualifierMatch]] | None:
        """The runs of `exclusion` naming codes, by run, `None` when it is not judged."""
        if exclusion not in read:
            matches, ties = read_qualifiers(exclusion.shown, index, measure_index)
            runs: dict[str, list[QualifierMatch]] = {}
            for match in matches:
                runs.setdefault(match.phrase, []).append(match)
            for tie in ties:
                runs.setdefault(tie.phrase, []).extend(tie.rows)
            things = words(" ".join(exclusion.things)) - FUNCTION_WORDS
            judged = bool(things) and things <= set().union(*map(words, runs))
            read[exclusion] = runs if judged else None
        return read[exclusion]

    def requirement(phrase: str, run: str, prop: str, held: list[QualifierMatch]) -> Requirement:
        code = CodeRule(
            property_dcid=prop, codes=tuple(row.code_dcid for row in held), excluded=run
        )
        return Requirement(
            term=ResolvedQualifier(
                text=phrase,
                named=[GraphRef(ref=row.code_dcid, label=row.label) for row in held],
                slot=prop,
                disposition="unbound",
            ),
            origin="exclusion",
            rule=MeasureRule(match=held[0], code=code) if prop in shape_axes else code,
        )

    out: list[tuple[Requirement, ...]] = []
    for exclusions, variable in zip(per_part, variables, strict=True):
        asked = words(variable)
        requirements: list[Requirement] = []
        for exclusion in exclusions:
            runs = runs_of(exclusion)
            if runs is None:
                continue
            left_out = {run: rows for run, rows in runs.items() if not words(run) <= asked}
            if not all(
                any(row.code_system in partitioned for row in rows) for rows in left_out.values()
            ):
                continue
            for run, rows in left_out.items():
                by_property: dict[str, list[QualifierMatch]] = {}
                for row in rows:
                    if row.code_system not in partitioned:
                        continue
                    # A shape axis judges each value apart, as one positive measure term does.
                    key = (
                        f"{row.code_system}:{row.code_dcid}"
                        if row.code_system in shape_axes
                        else row.code_system
                    )
                    by_property.setdefault(key, []).append(row)
                requirements += [
                    requirement(exclusion.phrase, run, held[0].code_system, held)
                    for held in by_property.values()
                ]
        out.append(tuple(requirements))
    return out


def code_requirement(
    *,
    property_dcid: str,
    codes: tuple[str, ...],
    asked: str | None,
    named: Sequence[GraphRef],
    departure: Departed | None,
    origin: RequirementOrigin,
    alone: Departed | None = None,
    generic: Departed | None = None,
    refuses: bool = True,
) -> Requirement:
    """A requirement that an answer apply `codes` on `property_dcid` (`CodeRule`), named by
    `asked`, the request's words, and `named`, the code rows they read as. A value no name
    exists for (`asked` `None`) is named by its dcid. `departure`, `alone`, `generic` and
    `refuses` are the `Requirement`'s."""
    if asked is None:
        term = ResolvedQualifier(
            text=" and ".join(codes),
            named=[GraphRef(ref=code, label=code) for code in codes],
            slot=property_dcid,
            disposition="unbound",
        )
    else:
        term = ResolvedQualifier(
            text=asked, named=list(named), slot=property_dcid, disposition="unbound"
        )
    return Requirement(
        term=term,
        origin=origin,
        rule=CodeRule(property_dcid=property_dcid, codes=codes),
        departure=departure,
        alone=alone,
        generic=generic,
        refuses=refuses,
    )


def unapplied_departure(phrase: str, *, asked: str, property_dcid: str | None) -> Departed:
    """The `query_qualifier_dropped` warning for `phrase` and the `measure_not_applied` fact
    it discloses for the request's words `asked`, cleared by the slot of `property_dcid`."""
    return (
        qualifier_dropped_warning(phrase),
        measure_not_applied(asked=asked, property_dcid=property_dcid),
    )


def unjudged_requirement(
    phrase: str, *, asked: str, property_dcid: str | None, origin: RequirementOrigin
) -> Requirement:
    """A term no answer is judged on (rule `None`): it departs `measure_not_applied` for
    the request's words `asked`, cleared by the slot of `property_dcid`, unless a refusal
    names `phrase`."""
    return Requirement(
        term=ResolvedQualifier(text=asked, named=[], disposition="unbound"),
        origin=origin,
        departure=unapplied_departure(phrase, asked=asked, property_dcid=property_dcid),
    )


def with_requirement(
    requirements: tuple[Requirement, ...], requirement: Requirement
) -> tuple[Requirement, ...]:
    """`requirements` with `requirement` added, once: a phase that runs again over the
    same state records the same requirement again."""
    return requirements if requirement in requirements else (*requirements, requirement)


def for_shape[T](
    by_vocabulary: Mapping[frozenset[str], tuple[T, ...]], shape: ShapeDraft
) -> tuple[T, ...]:
    """`shape`'s entry of a map keyed by vocabulary (`shape_vocabulary`), empty when the
    query was not read in its vocabulary."""
    return by_vocabulary.get(shape_vocabulary(shape), ())


def merge_lists[T](lists: Iterable[Iterable[T]]) -> tuple[T, ...]:
    """The union of `lists` in first-seen order, each item as often as the one list that
    repeats it most. Two vocabularies' lists of one query share their common matches, and a
    match the variable and the query text both name appears twice in each, so the union
    reads as one list would."""
    merged: list[T] = []
    for items in lists:
        seen: dict[T, int] = {}
        for item in items:
            seen[item] = seen.get(item, 0) + 1
            if seen[item] > merged.count(item):
                merged.append(item)
    return tuple(merged)


@dataclass(frozen=True, slots=True)
class UnPool:
    """What the UN leg gives (`phase_intake._un_shapes`): the UN pool's shapes, why the part
    has none to fill a gap with (`None` when it need not), and what the leg's reads could
    not serve, the UN places they named that the UN front door refuses and their failed UN
    reads (`unserved`), and the reads they swallowed (`lost`). Those reads describe the UN
    pool alone, so they join the part's records only when the pool reaches a menu: on the
    UN pass (`pipeline.fill_gap`), or merged onto ours (`phase_intake._merge_un_pool`)."""

    shapes: list[ShapeDraft]
    missed: str | None = None
    unserved: UnUnserved = field(default_factory=UnUnserved)
    lost: DegradedReads = field(default_factory=DegradedReads)


@dataclass(frozen=True, slots=True)
class UnLeg:
    """The UN System Data Commons' resolve and the derivation of its shapes, running as one
    task beside our pass (`phase_intake._un_shapes`), and the monotonic time the wait for
    it ends: `SEARCH_UN_FIRST_PASS_WAIT_S` past the start of our derivation."""

    task: asyncio.Task[UnPool]
    ends: float


@dataclass(slots=True)
class CountriesListings:
    """The listings of Earth's countries a pass started
    (`place_bindings._start_countries_listing`), shared across forks of the pass (`SHARED_ON_FORK`), so a stand-in's replayed election takes the listing the
    elected shape's election started and Earth is listed once a pass. `on_loop` is the
    listing a default-scope presence read awaits. `on_alternates_pool` is the one a
    role-bearing elected shape's alternates' presence read waits for, which `on_loop`
    wraps when it started that way."""

    on_loop: asyncio.Future[ConsultedPresence] | None = None
    on_alternates_pool: Future[ConsultedPresence] | None = None


@dataclass(frozen=True, slots=True)
class SlotDefaultDisclosure:
    """What one declared default that fired states (`phase_election.settle_shape`): its
    `slot_defaulted` warnings, the normalised dropped phrases it answers, whose
    entry-level warning those replace, and the broad reading it is, if any
    (`bind_repair.apply_broad_readings`), whose broader value applies the words of its
    narrow one (`query_records.judge_value_requirements`), and whether a `when_named`
    word the question states fired it (`bind_repair.FiredDefault.trigger`)."""

    warnings: tuple[Warning, ...] = ()
    phrases: frozenset[str] = frozenset()
    reading: BroadReading | None = None
    fired_on_word: bool = False


# The fields of `ResolveState` shared by reference across forks: the request's clients and
# catalogue, its caches, pools and memos of reads keyed by what they read, and the
# pre-election snapshot, which nothing writes, with the entry the settle memo is keyed to.
# A pass and every fork of it read and add to these alike, so a fork shares them
# by reference (`ResolveState.fork`).
SHARED_ON_FORK = frozenset(
    {
        "admission",
        "binder",
        "binding_elsewhere",
        "countries_listings",
        "coverage",
        "emit",
        "graph",
        "llm",
        "materialise_graph",
        "materialise_sdmx",
        "place_options_pool",
        "population_memo",
        "pre_election",
        "alternate_settles_entry",
        "rate_cache",
        "request_catalogue",
        "resolver",
        "role_class_walks",
        "sdmx",
        "shape_held_codes",
    }
)


# The fields of `ResolveState` a fork starts empty: memos whose entries close over the state
# that built them, as each alternate judge reads its state's settlings
# (`alternate_plans.guard_judge`). The fork builds this memo on first use.
EMPTIED_ON_FORK = frozenset({"alternate_judges"})


# The fields of `ResolveState` a part keeps when it adopts a fork's reading
# (`ResolveState.adopt`): the pass's step timings, which already include the fork's phases,
# and its `replayed_index`, which pins only the fork's election, so a later
# election of the part ranks its menu as usual.
KEPT_ON_ADOPT = frozenset({"timing", "replayed_index"})


# The fields of `SHARED_ON_FORK` a part takes from a fork it adopts (`ResolveState.adopt`):
# the pre-election snapshot the fork took when its election began, and the entry its
# alternates' settlings were made on (`alternate_settles_entry`), which the settle memo the
# part takes with it was keyed to.
TAKEN_ON_ADOPT = frozenset({"pre_election", "alternate_settles_entry"})


# Values a fork shares by reference wherever they sit, as no reader mutates them: scalars,
# strings, enum members, classes, functions, frozensets, default-scope presence reads, which
# a top-up replaces (`ConsultedPresence.read_more`), and the errors a failed read left,
# which a later phase raises as they are. A function closing over the part, as the label
# memo does (`ResolveState.opposite_labels`), reads through the request's one graph client.
_IMMUTABLE_TYPES: tuple[type, ...] = (
    type(None),
    bool,
    int,
    float,
    str,
    bytes,
    Enum,
    type,
    frozenset,
    FunctionType,
    BuiltinFunctionType,
    MethodType,
    partial,
    ConsultedPresence,
    BaseException,
)


# Pending reads a fork shares by reference wherever they sit: one read serves the pass and
# every fork that awaits it.
_PENDING_TYPES: tuple[type, ...] = (Future, asyncio.Future)


def forked_value(value: object, memo: dict[int, object], where: str) -> object:
    """`value` as a fork contains it: shared when immutable or a pending read; a list, dict or
    set copied with each item forked. A mutable dataclass or pydantic model copied with
    each field forked; a frozen one, or a tuple whose items are all shared, shared. `memo`
    maps each copied object's id to its copy, so an object referenced by two fields is one copy in
    the fork, as they refer to one object in the original. Raises `TypeError` naming `where` for a
    value of any other type, so a field of a type nobody decided on fails loudly."""
    if isinstance(value, _IMMUTABLE_TYPES + _PENDING_TYPES):
        return value
    if (copied := memo.get(id(value))) is not None:
        return copied
    if isinstance(value, tuple):
        items = [forked_value(item, memo, where) for item in value]
        if all(a is b for a, b in zip(items, value, strict=True)):
            return value
        forked: object = (
            type(value)(*items)  # ty: ignore[invalid-argument-type]  # a named tuple's fields
            if hasattr(value, "_fields")
            else tuple(items)
        )
    elif isinstance(value, list):
        forked = [forked_value(item, memo, f"{where}[]") for item in value]
    elif isinstance(value, dict):
        mapping = cast(dict[object, object], copy.copy(value))
        for key, item in value.items():
            mapping[key] = forked_value(item, memo, f"{where}[]")
        forked = mapping
    elif isinstance(value, set):
        forked = set(value)
    elif isinstance(value, BaseModel):
        if value.model_config.get("frozen"):
            return value
        forked = value.model_copy(
            update={
                name: forked_value(getattr(value, name), memo, f"{where}.{name}")
                for name in type(value).model_fields
            }
        )
    elif is_dataclass(value):
        if type(value).__dataclass_params__.frozen:  # ty: ignore[missing-attribute]
            return value
        forked = copy.copy(value)
        for item in fields(value):
            setattr(
                forked,
                item.name,
                forked_value(getattr(value, item.name), memo, f"{where}.{item.name}"),
            )
    else:
        raise TypeError(
            f"ResolveState.fork cannot copy {where}: {type(value).__qualname__} is neither "
            "immutable, a pending read, a container, a dataclass nor a pydantic model; "
            "name its field in _SHARED_ON_FORK or teach _forked the type"
        )
    memo[id(value)] = forked
    return forked
