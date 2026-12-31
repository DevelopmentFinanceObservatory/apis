"""Per-variable resolution outcomes and leaf result types for region resolvers."""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Literal, cast

from dfo_apis.search.binding.source_code import SourceCodeRefusal
from dfo_apis.search.families.places.place import is_worldwide_scope
from dfo_apis.search.families.series.member_facts import MemberFacts
from dfo_apis.search.families.series_declarations import declared_side
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.measure_election import (
    OptionServedFact,
)
from dfo_apis.search.families.values.measure_families import (
    MeasurePartition,
    OpenAxisFact,
)
from dfo_apis.search.models.outcomes import (
    NoDataDenominator,
    UnitAlternative,
)
from dfo_apis.search.models.parts.asked import (
    AskedExclusion,
    AskedReading,
    PartAsked,
)
from dfo_apis.search.models.parts.assumption import (
    Assumption,
)
from dfo_apis.search.models.parts.departure import WHERE_REF
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import (
    ALTERNATES_UNEVALUATED,
    ELECTED_SHAPE_NO_DATA,
    INCOMPLETE_READ_CODES,
    QUERY_QUALIFIER_DROPPED,
    UN_SYSTEM_UNAVAILABLE,
)
from dfo_apis.search.models.request import (
    Operation,
    ParsedPart,
    PartOrigin,
    ResubmitIdentityEntry,
)
from dfo_apis.search.models.response import (
    Unsupported,
)
from dfo_apis.search.models.spec.options import (
    SlotOptions,
)
from dfo_apis.search.models.spec.scope import (
    PartScope,
)
from dfo_apis.search.models.spec.spec import (
    NearestRealSpec,
    Spec,
)
from dfo_apis.search.models.spec.trace import (
    ResolvedQualifier,
)
from dfo_apis.search.models.terms.grammar import (
    GraphRef,
)
from dfo_apis.search.models.terms.identity import IdentityShapeSchema
from dfo_apis.search.models.terms.vocab import (
    EntityRoleKey,
    NoDataGate,
    NoDataReason,
    Ordering,
    StatusLiteral,
)
from dfo_apis.search.reading.words.role_sets import GivingRole, Receiver, givers_noun
from dfo_apis.search.reading.words.role_text import every_member_axis, every_member_breakdown
from dfo_apis.search.render.facts.departure_fact import DepartureFact, StatedDirection
from dfo_apis.search.render.parts.assumptions import NameCorrection
from dfo_apis.search.render.parts.departures import givers_not_marked_text
from dfo_apis.search.render.parts.no_data import (
    OtherPartyRatio,
    UnfilteredRatio,
    UnlistedPopulation,
)
from dfo_apis.search.retrieval.materialise.results import MemberPopulation
from dfo_apis.search.retrieval.units.departures import (
    NO_ENTITY_WORDS,
    FactsByWarning,
    WarningKey,
    breakdown_not_applied,
    givers_not_marked,
    served_datasets,
    warning_key,
)
from dfo_apis.search.scope.sources import AmbiguousSource, SourceRefusal, SourceScope
from dfo_data_tools.datacommons.graph.wire.facets import Facet
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import ANY_DATASET
from dfo_data_tools.platform.vocabulary.declared_roles import axis_noun
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
    axis_for_role,
)
from dfo_data_tools.platform.wire.problem import Cause
from search.engine.events import PlaceOptionsEvent
from search.engine.region.facet_probe import FacetProbe
from search.engine.region.probe_results import (
    _ObsProbeResult,
    _OptionProbeResult,
)
from search.engine.spec_build import RoleAxisFactInput

if TYPE_CHECKING:
    from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
    from dfo_apis.search.retrieval.plans.coverage import CoverageForm
    from dfo_apis.search.retrieval.plans.plan_kinds import ReadPlan
    from dfo_apis.search.runtime.degraded_reads import DegradedReads
    from dfo_apis.search.runtime.errors import RateGap
    from search.engine.region.observations.dispatch import PreviewRead
    from search.engine.region.option_coverage import RoleServedFilter
    from search.engine.region.promote_relaunch import PromoteRelaunch
    from search.engine.region.scope_decision import ScopeDecision

FacetPredicate = Callable[[Facet], bool]
"""Test whether a facet passes one axis's filter, including computed filters.

Defined here so `RegionResult` can type it without importing filtering modules.
"""


@dataclass(frozen=True)
class FacetAxisFilter:
    """A facet-axis predicate: whether a facet's value on the axis satisfies the request's
    binding (`region.facets.facet_admitted`)."""

    predicate: FacetPredicate


@dataclass(frozen=True)
class AmbiguousEntityCandidate:
    """One graph node that could match an ambiguous query wording.

    `group_node` is set when the candidate is a group's node and the part asks for the
    wording's members: a pin on a group's node cannot ask for its members, so the
    candidate's option posts `group_name`, the group's registered name that resolves to it
    alone. A group node with no such name (`group_name` `None`) has no option.
    `group_name` is `None` on every other candidate."""

    dcid: str
    name: str
    kind: str
    group_node: bool = False
    group_name: str | None = None


@dataclass(frozen=True)
class AmbiguousEntity:
    """Query wording with multiple graph candidates.

    `role` is the flow axis this group asks the wording on, or `None` when the door gave
    it none. A wording on both flow ends is one group per end.
    """

    text: str
    candidates: tuple[AmbiguousEntityCandidate, ...]
    role: RoleAxis | None = None


@dataclass(frozen=True)
class RoleNotAdmittedEntity:
    """Resolved entity that no surviving shape can assign to a declared role. A place set
    is named by its node, and one with no node by its first member."""

    text: str
    dcid: str
    # `None` for a set with no node whose members do not share any stated type.
    graph_type: str | None
    # A whole population asked member by member that no shape lists exactly
    # (`phase_intake._prune_shapes_by_listing`): its side and the classes it leaves out.
    unlisted: UnlistedPopulation | None = None


NO_DATA_REASONS: Final[frozenset[NoDataReason]] = frozenset(
    {"no_observations", "no_matching_slice"}
)
"""The reasons that say a matched series has no data for the question."""


@dataclass(frozen=True)
class RegionResult:
    """Outcome for one variable, including its Specs and response diagnostics.

    Specs include pipeline traces. `timing_by_step` records per-step latency.
    Same-shape merges combine regions and union their statistical variables.
    """

    variable_text: str | None
    status: StatusLiteral
    specs: tuple[Spec, ...]  # definite: 1, candidates: 2+, no_data/unsupported: 0
    no_data_reason: NoDataReason | None
    warnings: tuple[Warning, ...]
    timing_by_step: dict[str, int]
    earliest_index: int = 0
    # Details for recognised qualifiers with unsupported application rules.
    # Unsupported results return HTTP 200 without a Spec, no-data reason, or warning.
    unsupported: Unsupported | None = None
    # Specs found by relaxation, each with its relaxation record.
    nearest_real: tuple[NearestRealSpec, ...] | None = None
    # (STANDARD-only) elected Spec with no observation at the resolved place.
    # Contains one Spec and differs from `nearest_real`.
    flagged_match: tuple[Spec, ...] | None = None
    # The dataset a no-data outcome's run settled on (`ResolveState.settled_dataset`),
    # which the restatement of a part that names no source names (`interpreted.answered_provenance`).
    # `None` when the run settled on none, and on every other outcome.
    settled_dataset: str | None = None
    # Failed quality-gate code, independent of which near-match field is populated.
    gate: NoDataGate | None = None
    # Unelected data-bearing variable, present only for `only_alternate_has_data`.
    alternate_match: Spec | None = None
    # Confirmed statistical variables for the elected shape on no-data outcomes.
    # Matches `flagged_match` on no-member gates. Differs for `only_alternate_has_data`.
    elected_stat_vars: list[GraphRef] | None = None
    # Input entity names the answer could not place, in input order: on a refusal of the
    # entity check (`phase_intake._phase_check_entities`), every name that resolved to no
    # single node, ambiguous ones included, for `role_not_resolved` those whose flow
    # direction the query does not tell (`place_roles.untold_direction_names`), and for
    # `role_incompatible` at that check each whole population directed to the other side
    # (`ResolveState.whole_misdirected`). Empty otherwise.
    unresolved_entity_names: tuple[str, ...] = ()
    # The same `role_not_resolved` names grouped by the place each names, one tuple per
    # untold place set in query order (`place_roles.untold_direction_groups`), so the
    # refusal's sentence counts places. Empty for every other outcome.
    untold_groups: tuple[tuple[str, ...], ...] = ()
    # The graph's label for each place of `untold_groups`, parallel to it
    # (`place_roles.untold_direction_labels`), to distinguish places written alike. `None`
    # for a text that resolved to no place. Empty for every other outcome.
    untold_labels: tuple[str | None, ...] = ()
    # Query qualifiers without a final binding, including terms absent from the
    # index vocabulary. Populated only for `qualifier_not_bound`. Full records
    # live on `flagged_match.resolved.trace.query_qualifiers`.
    unbound_qualifiers: tuple[ResolvedQualifier, ...] = ()
    # The sources a `qualifier_not_bound` outcome could not bind, each as an unbound record
    # under its label: the sources the part's scope names or leaves out, or the datasets
    # that alone publish the elected shape. Kept apart from the category terms in
    # `unbound_qualifiers` so the sentence names them as sources.
    unbound_sources: tuple[ResolvedQualifier, ...] = ()
    # The source scope a no-data outcome was produced under (`ResolveState.scope`), set by
    # `pipeline.resolve_variable` on every no-data result of a part with source mentions, so
    # the outcome names the sources that limited it. `None` on every other result.
    source_scope: SourceScope | None = None
    # The places a refusal of names offers instead, each as its dcid and name, by the refused
    # name (`suggested_places.with_suggested_places`). Empty for every other outcome.
    suggested_places: Mapping[str, tuple[tuple[str, str], ...]] = field(default_factory=dict)
    # Ambiguous query wordings and their candidates, on a refusal of the entity check,
    # whatever reason it elects. The wire includes them only for `entity_ambiguous`.
    ambiguous_entities: tuple[AmbiguousEntity, ...] = ()
    # The source wordings a `source_not_resolved` or `source_ambiguous` outcome rests on, in
    # mention order (`source_scope.SourceRefusal.terms`), and the publisher code a
    # `source_code_*` outcome rests on. Empty for every other outcome.
    source_terms: tuple[str, ...] = ()
    # Each ambiguous source wording with the sources it could name, populated only for
    # `source_ambiguous`, and the publisher code with the sources that list it for
    # `source_code_ambiguous`.
    ambiguous_sources: tuple[AmbiguousSource, ...] = ()
    # The refusal a `source_code_*` outcome rests on, whose cause, sources and shared codes
    # its sentence names. `None` for every other outcome.
    source_code_refusal: SourceCodeRefusal | None = None
    # Entity names that resolved to exactly one graph node, with that node's dcid,
    # populated only for `entity_ambiguous`. Each of the part's options pins them.
    resolved_entity_dcids: Mapping[str, str] = field(default_factory=dict)
    # Whether no measure matched the part's words: shape derivation came back empty
    # (`phase_intake`), or the binder or source scope declined every
    # shape recall offered (`phase_rank_bind._declined_terminal`, `_refusal_before_bind`).
    # `_refusal_before_bind` sets it on a `variable_not_resolved` refusal alone. Entity checks,
    # the admission prune, readings refused on their roles, form or codes, a binder fault, a
    # shape elected and then refused, and every result built outside those exits leave it
    # unset.
    no_measure_matched: bool = False
    # Whether a later pass that could have given the part another answer did not finish: the
    # UN pass (`pipeline._fill_gap`), on a part with no data or one whose answer its binder
    # doubted, or the pass over the later datasets (`pipeline._default_after_others`), on a
    # part with no data. It ran out of time, or lost its pool or a read to a failure that may
    # pass (`errors.may_answer_later`). `pipeline.resolve_variable` answers a part with no data
    # through `unfinished_search_result`. Also set where the answer rests on a lost read, and on
    # a refusal read at the places of an unsettled default scope (`stating_lost_reads`), whose
    # reason stands. It makes the part `partial` in a version 2 answer.
    search_unfinished: bool = False
    # Whether our binder and the UN binder both rated "none of the shapes" above their pick
    # (`BindResult.none_first`), so an answer is only the closest measure found. Assembly states
    # it as the part's `closest_match` (`assemble.closest_only_fact`), from the Spec the part
    # shows, so a part whose Spec a same-shape merge widened keeps its own doubt.
    closest_only: bool = False
    # Whether the part has no data and a later pass that could have answered it failed,
    # whatever the failure, so no answer may say that no other dataset serves the part.
    source_unsearched: bool = False
    # Whether a `timed_out` refusal rests on a data source that did not answer
    # (`source_unanswered_result`) or on an error (`fanout._unanswered_leg`), so its sentence
    # says that the search did not finish. False on a part the request's
    # own time limit cut short.
    source_unanswered: bool = False
    # Whether the part, on a text naming sources alone (`ResolveState.sources_alone`), rests
    # only on measures the request's words for its tables do not name
    # (`phase_election.elected_measure_unnamed`), whatever its outcome: "Kenya census"
    # elects the population count as the closest available measure. A result with specs
    # rests on them, so one reading the words name clears it; a refusal rests on the
    # election its pass settled or the stand-in it adopted. The entry door reads it with
    # `no_measure_matched` to answer such a text as a catalogue question
    # (`read_as_catalogue`). Set by `pipeline._run_phases` from the result the
    # pass returns (`_with_pass_facts`); a UN pass that did not finish clears it, as it
    # clears `no_measure_matched`.
    elected_measure_unnamed: bool = False
    # Resolved entities without an admitted role in resolution order, populated
    # only for `entity_role_not_admitted`, less the givers of `unmarked_givers`.
    role_not_admitted_entities: tuple[RoleNotAdmittedEntity, ...] = ()
    # The givers the part asks for by a role word ("donors"), naming no place, on a series
    # that declares no role (`with_dropped_open_roles`). Set only for
    # `entity_role_not_admitted`.
    unmarked_givers: str | None = None
    # Open wire role (`origin` or `destination`) on `no_observations` outcomes
    # from role-bearing shapes, even when scope discovery did not find any members, and on a
    # `role_incompatible` refusal of misdirected whole populations the side they sit on
    # (`phase_intake._misdirected_side`). The renderer names this axis. Subject-only shapes
    # and other outcomes use `None`.
    no_data_role_axis: EntityRoleKey | None = None
    # The answer a refusal raised on behalf of a candidate is about, as its shape, its
    # bindings and the records of the words it leaves unread (`_Candidate.uncovered`): the
    # candidates door answers with that candidate's refusal. `None` for a refusal about the
    # elected reading. A refusal that judged no answer is judged on it
    # (`phase_shared.settle_unjudged_refusal`).
    refused_answer: (
        tuple[ShapeDraft, tuple[SlotBindingDraft, ...], tuple[ResolvedQualifier, ...] | None] | None
    ) = None
    # Stripped, case-folded qualifier spans forced into bindings by this region, answered
    # by a slot default it warns about, or asking for every member of a flow role its
    # answer leaves unbound (`every_member_phrases`). Same-shape merges union the sets.
    # The entry door uses them to retain or drop `QUERY_QUALIFIER_DROPPED` warnings
    # across the request.
    admitted_qualifier_phrases: frozenset[str] = frozenset()
    # Requested exclusions that every answer of this region applies
    # (`requirements.Judgement.met_exclusions`), as the request wrote them. The entry door
    # drops a phrase's warning on the parts whose regions contain it.
    met_exclusions: frozenset[str] = frozenset()
    # The request-wide `QUERY_QUALIFIER_DROPPED` warnings whose phrase this region leaves
    # unapplied (`dataset_entries`, `dataset_resubmit`). The envelope states such a
    # warning only while no region admits its phrase. The part's departures read these
    # alongside region and envelope warnings, so a phrase a sibling part applied still
    # departs on this one. No part states them.
    unapplied_qualifier_warnings: tuple[Warning, ...] = ()
    # The flow axes those every-member phrases name (`"all donors"` names the origin),
    # which the part's assumptions read as asked (`render.assumptions.assumptions_for`).
    # Outside the identity and its hash. Same-shape merges union the sets.
    every_member_axes: frozenset[RoleAxis] = frozenset()
    # The entity names the query's reader wrote in place of the words the request typed for
    # them (`parser_parts.parser_name_corrections`), request-wide; the part states those its Spec
    # binds (`render.assumptions.assumptions_for`). Outside the identity and its hash. A
    # same-shape merge keeps the first member's, which every member shares. Empty unless a
    # raw_text query was read.
    name_corrections: tuple[NameCorrection, ...] = ()
    # Why a no_data outcome fired (models.NoData's `cause`), populated
    # only for no_data_reason=="rate_coverage_gap".
    cause: Cause | None = None
    # What the conversion tables lack for a refused unit request
    # (`convertibility.rate_gap`). None where unknown and on other outcomes.
    rate_gap: RateGap | None = None
    # Capped currencies a `unit_not_resolved` refusal offers. Empty for every other
    # outcome and for a refusal with no candidates.
    unit_alternatives: tuple[UnitAlternative, ...] = ()
    # The readings of a `role_not_resolved` refusal's unstated directions, each mapping
    # every request text of every set whose direction the question leaves untold to one
    # flow axis (`place_roles.direction_readings`). Empty for every other outcome, past
    # `dfo_apis.search.models.request.MAX_DIRECTION_READINGS` readings, and when no reading contains data.
    role_assignments: tuple[Mapping[str, RoleAxis], ...] = ()
    # The denominator the question named and the one the flagged match divides by, set on a
    # `denominator_not_available` refusal after election. `None` on every other outcome.
    denominator: NoDataDenominator | None = None
    # What is held in place of the ratio the question asks for, on a
    # `denominator_not_available` refusal before election whose measure is held only over the
    # other party's total, or whose filter no such ratio carries
    # (`phase_rank_bind._held_instead_refusal`). `None` on every other outcome.
    held_instead: OtherPartyRatio | UnfilteredRatio | None = None
    # The providers whose OECD headline the data holds, on a `qualifier_not_bound` refusal of
    # "headline" that names a multilateral organisation
    # (`headline_word.providers_with_the_headline`): donors named beside it, or the DAC
    # countries' total. Empty on every other outcome.
    headline_providers: tuple[str, ...] = ()
    # The `year_unavailable` fact for data available at the place outside the requested
    # years (`departures.window_gap_fact`). It records the requested and available spans.
    # It sits outside `departure_facts` because it has no associated warning.
    window_gap_fact: DepartureFact | None = None
    # The departures of an answer that no warning discloses: the direction a definite one
    # reads a place named without one on, the one direction that contains data
    # (`departures.direction_inferred`).
    inferred_facts: tuple[DepartureFact, ...] = ()
    # The `whole_total_unpublished` and `official_donors_read` facts of each Spec, by
    # `spec_id`: the whole populations a text names whose side the Spec's dataset reads as
    # unnamed (`whole_totals.whole_total_unpublished_facts`), and the provider side its dataset
    # reads as its official providers (`whole_totals.official_donors_facts`). No warning
    # discloses them.
    unpublished_whole_facts: Mapping[str, tuple[DepartureFact, ...]] = field(default_factory=dict)
    # The providers whose rows of each Spec's variables the coverage build left out, by
    # `spec_id`, for the Specs that leave some out (`whole_totals.withheld_donors`), which a
    # rebuilt part's recorded populations are read against (`asked.restored_question`).
    withheld_donors: Mapping[str, frozenset[str]] = field(default_factory=dict)
    # This region's LLM token usage. A same-shape merge keeps the first
    # member's value. Request-wide totals are aggregated separately.
    llm_usage: dict | None = None
    # True when the candidate budget drops an eligible distinct shape before
    # materialisation. Excludes retrieval top-K and score-floor filtering.
    # Candidate assembly combines this with its cap for `truncated`.
    candidate_budget_truncated: bool = False
    # The ordering a dataset resubmit posted back with a candidate set, which its part
    # states. A candidate set the status rule builds is `intent_rank`: the elected reading
    # first, then its rivals in menu order. Assembly keeps the specs' order either way.
    candidate_ordering_override: Ordering | None = None
    # The assumptions a dataset resubmit identity entry echoed back
    # (`ResubmitIdentityEntry.assumptions`). A definite part restates assumptions that still apply
    # (`render.assumptions.assumptions_for`). None when the entry echoes none and on every
    # other door.
    assumption_echo: tuple[Assumption, ...] | None = None
    # The measure-axis values the request named, as (axis, value dcid) pairs: those the
    # question's words name (`ResolveState.measure_query_matches`) and those the stated or
    # included measure-basis entry binds (`engine.asked.basis_values`). The part's `asked`
    # classifies each identity value against them as named or elected
    # (`engine.asked.part_asked`), each part from its region's set, a part a same-shape
    # merge serves included. Outside the identity and its hash. Empty on the
    # dataset_resubmit door, whose part reads every posted value as named
    # (`posted_identity`).
    named_measure: frozenset[tuple[str, str]] = frozenset()
    # The first answer a dataset_resubmit identity entry switched this part from
    # (`ResubmitIdentityEntry.origin`), echoed onto its part while its answer is one of that
    # origin's offers (`sources.wire.keeps_origin`). None on every other door, on an entry
    # that posts none, and on one whose edit leaves the origin's offers.
    origin: PartOrigin | None = None
    # What a dataset_resubmit identity entry's part that is its origin keeps of the
    # `asked` its entry echoes (`ResubmitIdentityEntry.asked`, else its origin's): the
    # excluded datasets, the exclusions, each measure value's kind, and the window the door
    # read (`dataset_resubmit._part_origin`, `engine.asked.carried_asked`). Its part's `asked` reads them
    # (`engine.asked.part_asked`). None on every other door and part.
    carried_asked: PartAsked | None = None
    # The identity entry a dataset_resubmit door answered this part from, which a no_data
    # answer posts again as its entry (`Part.entry`), so the part stays editable. None on
    # every other door and entry kind.
    posted_entry: ResubmitIdentityEntry | None = None
    # The member provenances the part's source mentions exclude (`SourceScope.excluded`), or
    # those a dataset resubmit entry echoes (`ResubmitIdentityEntry.excluded_sources`), on
    # every result of the part. A scope rebuilt over its answer reads them
    # (`PartFacts.excluded`), its part echoes them (`DefinitePart.excluded_sources`), and a
    # same-shape merge joins only members that agree on them.
    excluded_sources: frozenset[str] = frozenset()
    # How the part was counted (`ResolvedSpec.scope_choices`), set on a definite result
    # whose request posted scope entries or whose binders settled a scope axis. Its definite
    # part attaches it to its Spec. A part folded into a same-shape merge does not.
    scope_choices: PartScope | None = None
    # The scope a fresh pass's definite answer states (`phase_answer.finished_scope`), which
    # each producer of one, `phase_answer._assemble_definite_answer` and
    # `candidate_collapse._assemble_definite`, includes from the check it makes before the
    # answer launches anything, and which `pipeline._with_scope_choices` states as
    # `scope_choices`, and the merged scope a same-shape merge decides
    # (`same_shape._collapse_group`), from which its folded parts build their
    # `stated_choice_not_applied` warnings. None on every other result and door.
    scope_decision: ScopeDecision | None = None
    # The assumptions each reading of a dataset resubmit candidates entry echoed back
    # (`ResubmitCandidate.assumptions`), keyed by the rebuilt reading's spec_id. Its
    # candidates part reads each reading with its echo (`render.assumptions.assumptions_for`).
    # a reading absent here echoed none. Empty on every other door.
    reading_assumption_echoes: Mapping[str, tuple[Assumption, ...]] = field(default_factory=dict)
    # What each reading of a dataset resubmit candidates entry keeps of the `asked` its
    # candidate echoed (`ResubmitCandidate.asked`, `engine.asked.carried_asked`), keyed by
    # the rebuilt reading's spec_id, which its pick entry reads
    # (`CandidatesPart.reading_entries`). Empty on every other result.
    reading_carried_asked: Mapping[str, PartAsked] = field(default_factory=dict)
    # The exclusions of the question that left organisations out as a source only, which
    # the raw-text door, or the parsed door from a request's query, read for this part
    # (`exclusions.OrganisationExclusion.asked`) and its `asked.exclusions` records. Empty
    # on every other door, whose parts keep their echo's.
    asked_exclusions: tuple[AskedExclusion, ...] = ()
    # The words of each excluding mention of the part's scope that removed nothing from its
    # answer (`source_choice.idle_exclusion_words`), which its `asked.exclusions` records
    # under the answer's spec_id. Empty where none was idle.
    idle_exclusions: tuple[str, ...] = ()
    # The words of the question some declared dataset notes (`question_noted_words`), which
    # its `asked.question` records, and the note each dataset a reading is served from
    # declares on them, which the result's warnings state (`pipeline._stating_noted_words`).
    # Empty on a refusal, which states no note.
    noted_words: tuple[str, ...] = ()
    noted_warnings: tuple[Warning, ...] = ()
    # The parties in each whole population the part names (`"all donors"`), by the
    # text (`ResolveState.whole_named`), which its `asked.question` records. Empty on the
    # dataset_resubmit door.
    whole_named: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    # The `direction_inferred` departure of a definite answer, with the places and declaring
    # datasets a rebuilt part restates it from (`StatedDirection`), which its `asked.question`
    # records. None where the answer states none.
    stated_direction: StatedDirection | None = None
    # The flow sides the question named something on, set on a part the dataset_resubmit
    # door rebuilt from its `asked.question` (`engine.asked.rebuilt_question`): a side read
    # whole that is absent here states that nothing was named on it. None on a question
    # door, whose part reads that from its words (`departures.spec_departure_facts`).
    named_sides: frozenset[RoleAxis] | None = None
    # Unawaited coverage probe for streamed slot options, sent after `response`.
    # It leaves `specs[].slot_options` and the buffered response unchanged.
    # Its events and warnings feed the terminal `done` event.
    slot_options_task: asyncio.Task[_OptionProbeResult] | None = None
    # What this region's facet options are judged over: its statistical variables, probe entities,
    # preview window and facet pins. Set on every definite result. A same-shape merge
    # builds the merged spec's probe from its members' and derives its options from it.
    facet_probe: FacetProbe | None = None
    # Relaunch a slot-options probe with a merged spec id and facet probe.
    # It captures the same shape, bindings, and graph clients as the original.
    # Only the event-loop thread may call it because it creates an asyncio task.
    slot_options_relaunch: (
        Callable[
            [str, list[SlotOptions], FacetProbe | None],
            asyncio.Task[_OptionProbeResult],
        ]
        | None
    ) = None
    # Unawaited observation fetch, streamed after the response with slot options.
    # Scheduled only with `stream_observations` and `include_observations`. Its
    # (events, warnings) result shares the slot-options await loop.
    observations_task: asyncio.Task[_ObsProbeResult] | None = None
    # Relaunch the fetch under a merged spec id. The observed `StatVar`/entity
    # pair stays unchanged. Reconciliation detects stale tasks by object identity.
    observations_relaunch: Callable[[str], asyncio.Task[_ObsProbeResult]] | None = None
    # Unawaited peers/children prefetch, streamed after the response. It needs
    # `stream_slot_options=True`, a materialise graph reader, and the finalised identity.
    # It is independent of slot-option coverage.
    # `[]` means the task ran without an observationAbout place. `None` marks
    # an unscheduled task.
    place_options_task: asyncio.Task[list[PlaceOptionsEvent]] | None = None
    # Launch for the region's current Spec, a merged one included; the task reads that
    # Spec's identity (`place_options.place_options_task`). The closure captures the same
    # graph and materialise clients.
    place_options_relaunch: Callable[[Spec], asyncio.Task[list[PlaceOptionsEvent]]] | None = None
    # What a resubmitted definite part's three relaunch closures read, apart from the
    # request's clients (`promote_relaunch.bind_relaunches`). The response cache's memo
    # stores the region without closures and binds them again for the request it serves.
    # None off the resubmit's definite path.
    promote_relaunch: PromoteRelaunch | None = None
    # What the definite answer's observation preview reads, apart from the request's
    # clients (`dispatch.PreviewRead`): the buffered read, the streamed task and the part
    # memo's rebound relaunch all read it. Set on a fresh or resubmitted definite answer, a
    # lone candidate survivor and a same-shape merge whose read plan the merge rebuilds,
    # which reads that plan (`same_shape._with_merged_preview`). None elsewhere.
    preview_read: PreviewRead | None = None
    # Role-to-entity lists probed by resubmit resolution: the identity's dcids on
    # each role. Populated on definite resubmit results.
    observation_entities: dict[str, list[str]] | None = None
    # Resubmit filters for source, method, and unit facets, applied before
    # facet selection. `None` means no bound axis or a non-resubmit result.
    facet_filter: Mapping[str, FacetAxisFilter] | None = None
    # Parsed inputs that would reproduce this region. `None` marks an unavailable
    # echo. Resubmit regions have no phrase inputs. Same-shape merges preserve it,
    # while part assembly reads restatement from each original region.
    restatement: ParsedPart | None = None
    # A resolved leg's inputs as one parsed part, set whether or not `restatement`
    # echoes them. `NoData.options` are built from it. The parsed doors set it to the
    # posted part. `None` when `ParsedPart` bounds reject the inputs, on soft-deadline
    # placeholders, and on resubmit identity, candidate and placeholder regions.
    parsed_form: ParsedPart | None = None
    # Whether the pass that produced this result may have waited on the binder's answer:
    # False only where the terminal came from the door's source and publisher-code refusals
    # (`source_refusal_result`, `source_code_refusal_result`, `empty_scope_result`) or from a
    # phase that runs before the first binder call (`pipeline._BINDER_FREE_PHASES`). Such a
    # refusal is decided by reads, so its parsed form resolves to it again with no model call
    # (`sources.wire._part_entry`).
    binder_awaited: bool = True
    # The roles the places of a `unit_not_resolved` refusal were bound on when its unit text
    # was read (`unit.bind.bind_unit_text`), which a rebuilt part reads its currencies under
    # again. Empty for every other outcome.
    unit_bound_roles: frozenset[EntityRoleKey] = frozenset()
    # A dataset_resubmit placeholder's part rebuilt with no place read: a stub, or a choice
    # its posted facts restate (`entry.placeholder_replay.choice_region`). Its part states
    # no entity refs (`Part.entity_refs` empty), since it binds no place.
    refs_unread: bool = False
    # The leg's part is compared with the others (`ParsedPart.separate`), so the fold
    # (`same_shape.fold_key`) keeps it its part.
    separate: bool = False
    # The region answers the Spec a dataset_resubmit identity entry posted, whose identity
    # names the figure it answers.
    posted_identity: bool = False
    # Operations the question asks for over this region's data, echoed onto its
    # part. Like restatement, part assembly reads them from each original region.
    operations: tuple[Operation, ...] = ()
    # The roles the shape that built the answering Spec declares, set where a definite or
    # candidates result is assembled: the definite Spec's shape, and the first candidate's
    # for a candidate set. `with_runnable_operations` reads it to tell which flow axes the
    # answer's data includes. None on every other result.
    answered_roles: tuple[str, ...] | None = None
    # Every candidate's `answered_roles`, in candidate order, on a candidate set the
    # pipeline assembles, so `every_member_phrases` judges every answer. None on every
    # other result.
    candidate_answered_roles: tuple[tuple[str, ...], ...] | None = None
    # Served measure partition and sibling partitions. Same-shape merges need
    # these to mint new identities after member materialisations are gone.
    measure_partition: MeasurePartition | None = None
    measure_siblings: tuple[MeasurePartition, ...] = ()
    # Open constraint axes and values asserted by served statistical variables. Same-shape
    # merges combine all members' values and undeclared counts. Empty when no
    # definite member declares an open constraint.
    open_axis_facts: tuple[OpenAxisFact, ...] = ()
    # For each counted slot menu, the observation groups a
    # binding of each option would serve (`option_coverage.option_axis_facts`).
    # A same-shape merge counts the merged menus from the union of these. Empty when no
    # menu was counted.
    option_axis_facts: tuple[OptionServedFact, ...] = ()
    # The in-memory served test this region's measure alternatives were counted with
    # (`option_coverage.measure_served_counter`), and the members its Spec serves and the
    # read plan whose rows it states, which its unit conversion offer reads
    # (`unit.conversion.with_unit_conversion`). A same-shape merge recounts the merged
    # alternatives over the union of the members' tests and offers conversions over the
    # union of their members and plans. None and empty off the definite path. The test is
    # also None for a subject-place family.
    served_filter: RoleServedFilter | None = None
    served_members: tuple[MemberFacts, ...] = ()
    served_plans: tuple[ReadPlan, ...] = ()
    # The form the Spec states its plan's coverage in (`retrieval.coverage.CoverageForm`),
    # which a same-shape merge states the merged plan's coverage in
    # (`same_shape._merged_counts`). None off the definite path and for a carrier that
    # keeps its coverage.
    coverage_form: CoverageForm | None = None
    # Whether `served_plans` were narrowed to the units a unit request elected over this
    # answer's group (`facets.FacetAdmission.elected_units`). A same-shape merge then
    # rebuilds no plan, since a resolve of the merged identity elects over the merged group.
    units_elected: bool = False
    # Each open directional role's member population behind this region's Spec, the
    # input its `ResolvedSpec.role_axis_facts` were counted from. A same-shape merge
    # counts the merged answer's members from the union of these, since the wire
    # facts include counts and overlapping populations cannot be summed. Empty when no
    # role axis is open or the builder recorded none.
    role_axis_facts: tuple[RoleAxisFactInput, ...] = ()
    # Bindings-admitted population behind this region's statistical variables. Same-shape
    # merges recompute the merged Spec's member count and digest from all
    # members because their materialisations are gone. `None` on non-definite
    # results or when population measurement was skipped.
    member_population: MemberPopulation | None = None
    # Whether the answer swallowed a read that failed or ran past its deadline and stands on
    # less than it would have read (`degraded_reads`): a member walk that settled nothing, a
    # named group dropped, the dates the unit gate could not read, the withheld-registry
    # re-read, a decision that consulted an unsettled default scope
    # (`place.ConsultedPresence`), an alternate's presence read, or a UN pass that did not
    # finish on a part without data (`unfinished_search_result`). Also set on the `no_data` placeholder of a leg whose error the
    # fan-out swallowed. Every door reports such a leg as degraded
    # (`DoneEvent.degraded_leg`), so neither cache layer stores the response, and the part
    # memo stores no such region.
    degraded: bool = False
    # The `time.monotonic()` instant this region's reads, its trailing streams included, run
    # to: the request deadline, or the later full-read bound when a resubmit's member walk
    # read the whole filtered set (`promote_reread._elected_members`). `None` when the region
    # was built without a deadline.
    reads_deadline: float | None = None
    # The departure facts raised beside this region's warnings, each under its warning's
    # key (`departures.FactsByWarning`). Part assembly keeps a fact only if it keeps
    # the warning.
    departure_facts: FactsByWarning = field(default_factory=dict)
    # The request's words for each name the answer states. They cover each entity name
    # extraction gave ("EU institutions" for "European Union") when the raw-text door supplies
    # them (`with_entity_words`), and each group the answer labels as the graph does, under
    # the name the request gave it (`place_roles.group_request_names`). The part's departures
    # and no-data frame quote a name in these words. A name absent here is quoted as given.
    # `None` on a door that has no words for any entity (a resubmit), whose departures
    # then quote none.
    entity_words: Mapping[str, str] | None = field(default_factory=dict)
    # The reading of a set the question named that each group label of `entity_words` names
    # (`place_roles.group_request_names`), keyed by that label. A label naming a whole
    # population has none. The question record gives it (`AskedQuestion.entity_readings`).
    entity_readings: Mapping[str, AskedReading] = field(default_factory=dict)
    # The words resolution read beside each entity name, where they differ from it
    # (`surface_resolution.resolve_names`): the query's words where they occur in it on the
    # raw-text door, a posted row's text beside its name on the parsed door. A choice posts
    # an ambiguous name's row with these words as its text, so the parsed door settles it
    # as this region did. A name absent here resolved as itself.
    entity_surfaces: Mapping[str, str] = field(default_factory=dict)
    # Whether the part was read from a question, which asks for a flow side's members in
    # its words (`"by donor"`), where a client posts `open_roles`. A side read whole states
    # its way back to the members in that form.
    members_in_words: bool = False
    # The places the answer binds for each entity text of the part, by that text
    # (`place_roles.bound_entity_refs`), read once the part's places have settled. A text
    # absent here binds none: an ambiguous or unresolved one, a group or a set read as its
    # members in a part refused before its places are bound, and every text of a
    # soft-deadline placeholder.
    entity_refs: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    # The flow sides a whole population the part asks for member by member opens
    # (`ResolveState.whole_listed`). The leg warns for each one the answer drops as it
    # does for its open roles (`with_dropped_open_roles`).
    listed_axes: frozenset[RoleAxis] = frozenset()

    @property
    def spec(self) -> Spec:
        """Convenience for the definite path (status == 'definite')."""
        return self.specs[0]

    def words_of(self, name: str) -> str:
        """The request's words for the entity `name` (`entity_words`), else `name`: what
        a refusal, option label or mention quotes for it."""
        return (self.entity_words or {}).get(name, name)

    @property
    def alternates_left_out(self) -> bool:
        """Whether the answer states `alternates_unevaluated`: an alternate was left
        unevaluated because its presence read did not complete."""
        return any(warning.code == ALTERNATES_UNEVALUATED for warning in self.warnings)


logger = logging.getLogger(__name__)


def unserved_scope_refusal(region: RegionResult) -> RegionResult | None:
    """The no_data `facet_not_available` answer that replaces `region` where `region` is a
    definite answer whose scope compiles to an identity other than its Spec, whose choices
    describe that identity's rows (`assemble.with_scope_choices`). None otherwise.

    The refusal is a producer's fault, logged at ERROR with both spec_ids. It is marked
    `degraded`, so the door reports a degraded leg and no cache stores the response, and
    it includes none of `region`'s trailing tasks or relaunches, so nothing streams under
    the refused spec_id once the caller cancels `region`'s tasks
    (`deadline.cancel_trailing_tasks`)."""
    scope = region.scope_choices
    if (
        region.status != "definite"
        or scope is None
        or scope.compiled.spec_id == region.spec.spec_id
    ):
        return None
    logger.error(
        "the answer %s states a scope compiling %s; the part fails closed and is not cached",
        region.spec.spec_id,
        scope.compiled.spec_id,
        extra={"spec_id": region.spec.spec_id, "compiled_spec_id": scope.compiled.spec_id},
    )
    return RegionResult(
        variable_text=region.variable_text,
        status="no_data",
        specs=(),
        no_data_reason="facet_not_available",
        warnings=(),
        timing_by_step=dict(region.timing_by_step),
        earliest_index=region.earliest_index,
        llm_usage=region.llm_usage,
        restatement=region.restatement,
        parsed_form=region.parsed_form,
        separate=region.separate,
        operations=region.operations,
        entity_words=region.entity_words,
        entity_readings=region.entity_readings,
        entity_refs=region.entity_refs,
        admitted_qualifier_phrases=region.admitted_qualifier_phrases,
        unapplied_qualifier_warnings=region.unapplied_qualifier_warnings,
        name_corrections=region.name_corrections,
        origin=region.origin,
        posted_entry=region.posted_entry,
        degraded=True,
    )


def offers_next_step(region: RegionResult) -> bool:
    """Whether the `no_data` answer `region` gives the reader something to act on: a choice
    (the direction of a place, a currency, what is held in place of a ratio), a reading with
    data (`alternate_match`, `nearest_real`, other years of the matched series), or a matched
    series refused for a reason other than its having no data (`NO_DATA_REASONS`)."""
    return bool(
        region.untold_groups
        or region.unit_alternatives
        or region.held_instead
        or region.alternate_match
        or region.nearest_real
        or region.window_gap_fact
        or (region.flagged_match and region.no_data_reason not in NO_DATA_REASONS)
    )


# The refusals that rest on what the graph has at the places of a default scope, so a scope with
# more places can answer the part: no data there, no facet there that serves the bound ones, and no
# rate for the currencies of the facets there. Every other reason is decided on the request's
# words, the shapes' properties, or a recipe or denominator the graph declares.
_READ_AT_PLACES: frozenset[NoDataReason] = frozenset(
    {"no_observations", "facet_not_available", "rate_coverage_gap"}
)


def stating_lost_reads(region: RegionResult, lost: DegradedReads) -> RegionResult:
    """`region` marked `degraded` when its record `lost` is, and `search_unfinished` when a
    later request may answer otherwise: the answer rests on a lost read
    (`DegradedReads.unfinished`), or it is a refusal read at the places of a default scope
    (`_READ_AT_PLACES`) that fell back to countries for this request alone
    (`DegradedReads.unsettled`)."""
    if not lost.degraded:
        return region
    fell_back = (
        bool(lost.unsettled)
        and region.status == "no_data"
        and region.no_data_reason in _READ_AT_PLACES
    )
    return dataclasses.replace(
        region,
        degraded=True,
        search_unfinished=region.search_unfinished or bool(lost.unfinished) or fell_back,
    )


def unfinished_search_result(region: RegionResult, *, later_years: bool = False) -> RegionResult:
    """The answer of a part whose `no_data` answer `region` an unfinished pass might have
    filled (`RegionResult.search_unfinished`). A refusal the reader can act on
    (`offers_next_step`) stands with its reason and warnings, marked `degraded`, and any
    other answers `source_unanswered_result`. `later_years` says that the unfinished pass
    was over datasets that publish the years the matched series lacks. The series' other
    years are then no reason for the refusal to stand, and one that stands still states
    them."""
    offered = dataclasses.replace(region, window_gap_fact=None) if later_years else region
    if offers_next_step(offered):
        return dataclasses.replace(region, degraded=True)
    return source_unanswered_result(region)


def source_unanswered_result(region: RegionResult) -> RegionResult:
    """The `timed_out` answer that replaces `region`, a `no_data` answer that a data source
    which did not answer might have filled (`RegionResult.search_unfinished`).

    It includes none of `region`'s refusal: its reason, its match without data and the
    warnings about that match would tell the reader to change a question that the same words
    may answer when asked again. It is marked `degraded`, so every door reports a degraded leg and no
    cache stores it. The caller cancels `region`'s trailing tasks
    (`deadline.cancel_trailing_tasks`)."""
    return RegionResult(
        variable_text=region.variable_text,
        status="no_data",
        specs=(),
        no_data_reason="timed_out",
        warnings=tuple(
            warning
            for warning in region.warnings
            if warning.spec_id is None and warning.code != ELECTED_SHAPE_NO_DATA
        ),
        timing_by_step=dict(region.timing_by_step),
        earliest_index=region.earliest_index,
        llm_usage=region.llm_usage,
        operations=region.operations,
        separate=region.separate,
        entity_words=region.entity_words,
        entity_readings=region.entity_readings,
        entity_surfaces=region.entity_surfaces,
        entity_refs=region.entity_refs,
        name_corrections=region.name_corrections,
        admitted_qualifier_phrases=region.admitted_qualifier_phrases,
        unapplied_qualifier_warnings=region.unapplied_qualifier_warnings,
        whole_named=region.whole_named,
        source_unanswered=True,
        degraded=True,
    )


def any_degraded(regions: Iterable[RegionResult]) -> bool:
    """Whether any of `regions` stands on less than a later request may read, the
    `DoneEvent.degraded_leg` of every door."""
    return any(region.degraded for region in regions)


def without_relaunches(region: RegionResult) -> RegionResult:
    """`region` with no relaunch closure and no task, as the memo stores it."""
    assert (
        region.slot_options_task is None
        and region.place_options_task is None
        and region.observations_task is None
    ), "a resubmit region is stored before its trailing tasks launch"
    return dataclasses.replace(
        region,
        slot_options_relaunch=None,
        place_options_relaunch=None,
        observations_relaunch=None,
    )


def read_as_catalogue(regions: Iterable[RegionResult]) -> bool:
    """Whether every one of `regions`, the parts of a request whose text names sources
    alone, reads as a catalogue question: it refused `no_data` finding no measure in its
    words (`RegionResult.no_measure_matched`) or rests only on measures the request's words
    for its tables do not name (`RegionResult.elected_measure_unnamed`), on a leg that read
    all it meant to (`RegionResult.degraded` unset)."""
    return all(
        (
            (region.status == "no_data" and region.no_measure_matched)
            or region.elected_measure_unnamed
        )
        and not region.degraded
        for region in regions
    )


def source_refusal_result(
    variable_text: str, refusal: SourceRefusal, *, timing_by_step: Mapping[str, int]
) -> RegionResult:
    """The no-data result of a part whose source words resolved to no source or to several
    (`source_scope.SourceRefusal`), which runs no step of the pipeline."""
    return RegionResult(
        variable_text=variable_text,
        status="no_data",
        specs=(),
        no_data_reason=refusal.reason,
        warnings=(),
        timing_by_step=dict(timing_by_step),
        binder_awaited=False,
        source_terms=refusal.terms,
        ambiguous_sources=refusal.ambiguous,
    )


def source_code_refusal_result(
    variable_text: str,
    refusal: SourceCodeRefusal,
    *,
    timing_by_step: Mapping[str, int],
    warnings: tuple[Warning, ...] = (),
    llm_usage: dict | None = None,
) -> RegionResult:
    """The no-data result of a part whose publisher code names no `StatVar` it can answer from
    (`source_code.SourceCodeRefusal`): the code is the outcome's source term, and an
    ambiguous code's sources are its candidates."""
    ambiguous = (
        (AmbiguousSource(text=refusal.code, candidates=refusal.sources),)
        if refusal.reason == "source_code_ambiguous"
        else ()
    )
    return RegionResult(
        variable_text=variable_text,
        status="no_data",
        specs=(),
        no_data_reason=refusal.reason,
        warnings=warnings,
        timing_by_step=dict(timing_by_step),
        binder_awaited=False,
        llm_usage=llm_usage,
        source_terms=(refusal.code,),
        ambiguous_sources=ambiguous,
        source_code_refusal=refusal,
    )


def empty_scope_result(
    variable_text: str, scope: SourceScope, *, timing_by_step: Mapping[str, int]
) -> RegionResult:
    """The no-data result of a part whose source mentions allow no provenance, which runs
    no step of the pipeline: ``qualifier_not_bound`` under `scope`, so the outcome names
    the sources the part named, else those it excluded (`conjoin._unbound_terms`)."""
    return RegionResult(
        variable_text=variable_text,
        status="no_data",
        specs=(),
        no_data_reason="qualifier_not_bound",
        warnings=(),
        timing_by_step=dict(timing_by_step),
        binder_awaited=False,
        source_scope=scope,
    )


def answered_roles(shape: ShapeDraft) -> tuple[str, ...]:
    """Return the roles a Spec built from `shape` answers under
    (`RegionResult.answered_roles`)."""
    return shape.declared_roles or ("observationAbout",)


def with_runnable_operations(region: RegionResult, operations: Sequence[Operation]) -> RegionResult:
    """Return `region` including the `operations` its data can run, and a warning for each
    one it cannot.

    Every door stamps a part's operations through this function. An operation over a flow
    axis opens that axis (`fanout._stream_one_variable`), so a family with a by-creditor
    twin elects the twin, whose answer declares the role and keeps the operation, and its
    identity states the axis in `open_roles`. The operation is unrunnable on a role-bearing
    answer that declares no role on that axis (`RegionResult.answered_roles`): a
    recipient-only family breaks down by recipient, so a rank over creditors has
    nothing to rank. The operation leaves the part, and the part warns
    `query_qualifier_dropped`, recording a `breakdown_not_applied` departure under that
    warning. A subject-only answer, and a result that answers nothing,
    keep every operation.
    """
    roles = tuple(role for role in region.answered_roles or () if role != "observationAbout")
    if not roles:
        return dataclasses.replace(region, operations=tuple(operations))
    axes = {axis_for_role(role) for role in roles}
    unrunnable = [
        operation
        for operation in operations
        if operation.over in ("origin", "destination") and operation.over not in axes
    ]
    warnings = list(region.warnings)
    departure_facts = dict(region.departure_facts)
    for operation in unrunnable:
        warning = _unrunnable_warning(operation)
        # A parsed entry of a resubmit is stamped by the fan-out and again by its door.
        if warning not in warnings:
            warnings.append(warning)
        departure_facts[warning_key(warning)] = breakdown_not_applied(
            cast(RoleAxis, operation.over), asked=operation.phrase
        )
    return dataclasses.replace(
        region,
        operations=tuple(operation for operation in operations if operation not in unrunnable),
        warnings=tuple(warnings),
        departure_facts=departure_facts,
    )


def marks_no_side(region: RegionResult) -> bool:
    """Whether every reading `region` answers with declares no flow role, only the place its
    figures are about."""
    answers = region.candidate_answered_roles or (region.answered_roles or (),)
    return bool(region.specs) and all(answer == ("observationAbout",) for answer in answers)


def with_dropped_open_roles(
    region: RegionResult,
    open_axes: Collection[RoleAxis],
    *,
    giving_role: GivingRole | None = None,
    every_place: bool = False,
    each_giver: bool = False,
    by_giver: bool = False,
    by_receiver: Receiver | None = None,
) -> RegionResult:
    """Return `region` warning `query_qualifier_dropped` for each of `open_axes`, the part's
    open roles and the sides opened by a whole population requested member by member
    (`RegionResult.listed_axes`), that its answer drops.

    A place the part names without `role_text` takes the axis place binding gives it, and a
    bound axis wins over an open one (`place_roles.PlaceRoles.open_axes`), so the answer
    has data for that place in place of the requested breakdown. A role-bearing answer that
    declares no role on an open axis (`RegionResult.answered_roles`) is the total over it,
    as for an operation over that axis (`with_runnable_operations`): the part warns and
    records a `breakdown_not_applied` departure, once per axis, so an axis a dropped
    operation already departs on raises nothing more. A subject-only answer declares no role
    on any axis. Where the part asks for givers (`giving_role`, `InterpretedPart.giving_role`),
    that answer covers places that are none of them, so it warns and departs for the word: "GDP
    of the donors", "government debt of Kenya by creditor". It refuses (`_givers_refusal`) where
    the part asks for each of them (`each_giver`, "GDP by donor") and names no place, its own or
    `every_place` (`InterpretedPart.every_place`), unless the index declares no table's subjects
    (`_declares_subjects`) or the places of some of what `region` reads are the givers
    (`places_give`). An answer whose places all are does neither, and one that is a single
    total over them (`_one_total`) warns as a dropped open role where the part asks giver by
    giver (`by_giver`), since the total answers "climate finance from all donors". So does one
    total asked for receiver by receiver (`by_receiver`, "climate finance by recipient"), by
    "country" only where the part opens that side or the places receive (`_places_sit_on`). A side opened for recipients
    raises nothing else there: the places of "which countries receive the most remittances" are
    the ones asked for. A candidate set departs or refuses only where every
    candidate declares no role. A result that answers nothing warns only for a bound axis. An
    axis every Spec binding it reads as a group's members (`_reads_members`) delivers the
    requested breakdown without a warning.
    """
    bound = {key for spec in region.specs for key in spec.definition.identity.entities}
    bound_alone = {
        key
        for spec in region.specs
        for key in spec.definition.identity.entities
        if not _reads_members(spec, key)
    }
    roles = tuple(role for role in region.answered_roles or () if role != "observationAbout")
    declared = {axis_for_role(role) for role in roles}
    departed = {
        fact.over
        for fact in region.departure_facts.values()
        if fact.code == "breakdown_not_applied"
    }
    warnings = list(region.warnings)
    departure_facts = dict(region.departure_facts)
    for axis in sorted(open_axes):
        if axis in bound_alone:
            warnings.append(_bound_open_role_warning(axis))
        elif axis in bound:
            continue
        elif roles and axis not in declared and axis not in departed:
            warning = _undeclared_open_role_warning(axis)
            warnings.append(warning)
            departure_facts[warning_key(warning)] = breakdown_not_applied(axis, asked=None)
    giving: set[GivingPlaces] = (
        {places_give(spec, giving_role) for spec in region.specs}
        if giving_role is not None and marks_no_side(region)
        else set()
    )
    if giving_role is not None and giving - {"all"}:
        places = {
            dcid
            for spec in region.specs
            for dcids in spec.definition.identity.entities.values()
            for dcid in dcids
        }
        alone = each_giver and not places and not every_place
        if alone and giving == {"none"} and _declares_subjects():
            return _givers_refusal(region, giving_role)
        # Every place is several, though the Spec lists none.
        fact = givers_not_marked(giving_role, places=len(places) or (2 if every_place else 0))
        warning = Warning(
            code=QUERY_QUALIFIER_DROPPED, severity="degraded", message=givers_not_marked_text(fact)
        )
        warnings.append(warning)
        departure_facts[warning_key(warning)] = fact
    elif by_giver and giving and all(map(_one_total, region.specs)):
        _note_one_total(region, "origin", warnings=warnings, facts=departure_facts)
    if (
        by_receiver is not None
        and "destination" not in departed
        and marks_no_side(region)
        and all(map(_one_total, region.specs))
        and (
            by_receiver == "recipient"
            or "destination" in open_axes
            or _all_sit_on(region, "destination")
        )
    ):
        _note_one_total(region, "destination", warnings=warnings, facts=departure_facts)
    return dataclasses.replace(region, warnings=tuple(warnings), departure_facts=departure_facts)


def _note_one_total(
    region: RegionResult,
    axis: RoleAxis,
    *,
    warnings: list[Warning],
    facts: dict[WarningKey, DepartureFact],
) -> None:
    """Add to `warnings` and `facts` that `region`, whose series declare no flow role, answers
    with a total where its part asked for a breakdown over `axis`. The place slot clears the
    departure where a group's total answers and the series' places are on that side. A series
    read for the World by default has no other place (`place_scope.DefaultPlaceScope`), one asked
    for the World by name may have none, and the places of another side break nothing down, so
    there no edit clears it."""
    nameable = all(map(_group_total, region.specs)) and (
        axis == "origin" or _all_sit_on(region, axis)
    )
    warning = _undeclared_open_role_warning(axis, nameable=nameable)
    warnings.append(warning)
    facts[warning_key(warning)] = dataclasses.replace(
        breakdown_not_applied(axis, asked=None), binding_ref=WHERE_REF if nameable else None
    )


def _group_total(spec: Spec) -> bool:
    """Whether `spec` reads a group's published total."""
    return any(group.total is not None for group in (spec.resolved.entity_groups or {}).values())


def _one_total(spec: Spec) -> bool:
    """Whether `spec`, whose series declare no flow role, answers with one figure over many
    places: the World's or a group's published total."""
    if _group_total(spec):
        return True
    scope = spec.resolved.scope
    named = [dcid for dcids in spec.definition.identity.entities.values() for dcid in dcids]
    return is_worldwide_scope([member.ref for member in scope.members] if scope else named)


def _declares_subjects() -> bool:
    """Whether the bound index was exported with `DatasetDeclaration.subject_axis`. Without it
    no table says that its places give, so a refusal would withhold DAC1's GNI of the donors."""
    return any(row.subject_axis is not None for row in get_index().datasets.values())


type GivingPlaces = Literal["all", "some", "none"]


def places_give(spec: Spec, role: GivingRole) -> GivingPlaces:
    """How much of `spec`, whose series declare no flow role, is about places that are `role`s.
    Only donors, or providers, are declared so, and "origin" asks for no other giver. They are
    declared by each dataset it is served from (`DatasetDeclaration.subject_axis`: DAC1's GNI is
    the donors'), by its UN series (`declared_side`: climate finance provided), or by a group it
    reads that a dataset publishes as a provider ("DAC countries")."""
    if role not in ("donor", "provider", "origin"):
        return "none"
    index = get_index()
    groups = (spec.resolved.entity_groups or {}).values()
    totals = [index.totals_by_group.get(group.ref or group.group_id or "") for group in groups]
    if totals and all(
        total is not None and total.publishes("origin", ANY_DATASET) for total in totals
    ):
        return "all"
    return _places_sit_on(spec, "origin")


def _all_sit_on(region: RegionResult, axis: RoleAxis) -> bool:
    return all(_places_sit_on(spec, axis) == "all" for spec in region.specs)


def _places_sit_on(spec: Spec, axis: RoleAxis) -> GivingPlaces:
    """How much of `spec`, whose series declare no flow role, is about places its UN series or
    the datasets it is served from declare on `axis`."""
    index = get_index()
    shape = spec.definition.identity.shape
    if isinstance(shape, IdentityShapeSchema) and declared_side(shape.population_type) == axis:
        return "all"
    served = [index.datasets.get(dataset) for dataset in served_datasets(spec)]
    sitting = [row is not None and row.subject_axis == axis for row in served]
    return "none" if not any(sitting) else "all" if all(sitting) else "some"


_UNFINISHED_SEARCH_MESSAGE = (
    "a read behind this search did not finish, so trying again may find data for the question."
)


def _givers_refusal(region: RegionResult, giving_role: GivingRole) -> RegionResult:
    """The refusal of a part that asks for `giving_role` alone, in place of `region`, whose
    series does not mark which places are. It keeps what `region` says of a read that did not
    finish, so no cache stores it and no door says that nothing else serves the part. The caller
    cancels `region`'s trailing tasks (`deadline.cancel_trailing_tasks`). Each kept warning says
    so of the search, since the answer its own words describe is gone; a failed UN read names
    what it did not read."""
    return RegionResult(
        variable_text=region.variable_text,
        status="no_data",
        specs=(),
        no_data_reason="entity_role_not_admitted",
        warnings=tuple(
            warning.model_copy(
                update={"spec_id": None}
                if warning.code == UN_SYSTEM_UNAVAILABLE
                else {"spec_id": None, "message": _UNFINISHED_SEARCH_MESSAGE}
            )
            for warning in region.warnings
            if warning.code in INCOMPLETE_READ_CODES
        ),
        search_unfinished=region.search_unfinished,
        source_unsearched=region.source_unsearched,
        admitted_qualifier_phrases=region.admitted_qualifier_phrases,
        timing_by_step=region.timing_by_step,
        earliest_index=region.earliest_index,
        operations=region.operations,
        separate=region.separate,
        degraded=region.degraded or region.search_unfinished,
        llm_usage=region.llm_usage,
        unmarked_givers=givers_noun(giving_role),
    )


def _reads_members(spec: Spec, role: str) -> bool:
    """Whether `spec` binds `role` as a named group's members (`EntityGroup`) and serves
    each member separately. A published total or whole population serves an aggregate."""
    group = (spec.resolved.entity_groups or {}).get(role)
    return group is not None and group.total is None and not group.whole_of


def every_member_phrases(
    region: RegionResult, phrases: Sequence[str], *, query: str
) -> dict[str, RoleAxis]:
    """The `phrases`, stripped and casefolded, that ask for every member of a flow axis
    (`role_text.every_member_axis`, reading prepositions in `query`) and that `region`'s
    answer meets, each mapped to that axis.

    A role-bearing answer (`RegionResult.answered_roles`) that binds no entity on the axis
    covers every member on it: a breakdown where it declares a role there, and
    the total over them where it declares none. An "all" phrase is met by either. An
    "each" or "every" phrase asks for the breakdown (`role_text.every_member_breakdown`),
    so only an answer declaring a role on the axis meets it, as for an open role
    (`with_dropped_open_roles`). A candidate set meets a phrase only when every candidate
    does (`RegionResult.candidate_answered_roles`). A subject-only answer and a result
    with no Spec meet none, so their phrases stay dropped.
    """
    if not region.specs:
        return {}
    answers = region.candidate_answered_roles or (region.answered_roles or (),)
    declared_by_answer = [
        {axis_for_role(role) for role in roles if role != "observationAbout"} for roles in answers
    ]
    if not all(declared_by_answer):
        return {}
    declared_by_all = set.intersection(*declared_by_answer)
    bound = {key for spec in region.specs for key in spec.definition.identity.entities}
    return {
        phrase.strip().casefold(): axis
        for phrase in phrases
        if (axis := every_member_axis(phrase, query=query)) is not None
        and axis not in bound
        and (axis in declared_by_all or not every_member_breakdown(phrase))
    }


def _bound_open_role_warning(axis: RoleAxis) -> Warning:
    """The `query_qualifier_dropped` warning for an open role a named place binds."""
    noun = axis_noun(axis)
    return Warning(
        code=QUERY_QUALIFIER_DROPPED,
        severity="degraded",
        message=(
            f"The requested breakdown over every {noun} was not applied: the part names "
            f"a {noun}, and the answer is for that {noun}."
        ),
    )


def _undeclared_open_role_warning(axis: RoleAxis, *, nameable: bool = True) -> Warning:
    """The `query_qualifier_dropped` warning for an open role the answer declares no role
    on. `nameable` is whether a place named on that side gives a breakdown."""
    noun = axis_noun(axis)
    offer = f", and a breakdown by {noun} needs a named {noun}" if nameable else ""
    return Warning(
        code=QUERY_QUALIFIER_DROPPED,
        severity="degraded",
        message=(
            f"The requested breakdown over every {noun} was not applied: the answer is the "
            f"total over every {noun}{offer}."
        ),
    )


def with_departure_facts(region: RegionResult, facts: FactsByWarning) -> RegionResult:
    """Return `region` with `facts`, the departures raised beside warnings that
    reach its part from outside it, such as the envelope's. Where both raised a fact beside
    one warning, the region's fact wins, since it was raised beside the binding it names."""
    if not facts:
        return region
    return dataclasses.replace(region, departure_facts={**facts, **region.departure_facts})


def _unrunnable_warning(operation: Operation) -> Warning:
    """The `query_qualifier_dropped` warning for an operation the answer cannot run."""
    noun = axis_noun(cast(RoleAxis, operation.over))
    return Warning(
        code=QUERY_QUALIFIER_DROPPED,
        severity="degraded",
        message=(
            f'The requested "{operation.phrase}" was not applied: the answer is the total '
            f"over every {noun}, and a breakdown by {noun} needs a named {noun}."
        ),
    )


def with_entity_words(
    region: RegionResult,
    words: Mapping[str, str],
    *,
    surfaces: Mapping[str, str] = NO_ENTITY_WORDS,
) -> RegionResult:
    """Return `region` with `words`, the request's words for each entity name
    (`RegionResult.entity_words`), and `surfaces`, the words resolution read beside each name
    (`RegionResult.entity_surfaces`). A group label `region` already maps to the request's
    name for the group maps on to that name's words."""
    if not words and not surfaces:
        return region
    by_label = {label: words.get(name, name) for label, name in (region.entity_words or {}).items()}
    return dataclasses.replace(
        region,
        entity_words={**words, **by_label},
        entity_surfaces={**region.entity_surfaces, **surfaces},
    )
