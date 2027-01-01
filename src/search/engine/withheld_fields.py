"""What stays of an answer shown without the figures of its dataset, field by field.

`FIELDS` lists every field of an answer's parts, of the Specs in them and of the events of its
stream, and says of each whether it stays, is emptied or is rebuilt without the data. A field
stays when it holds what the reader asked, the definition that reading bound, a name, a source,
a licence or a state, or a count that follows from the definition alone. `without_data` builds
the shown copy from the table and raises on a field the table does not list, so a field added to
a model is shown only once someone has ruled on it.

A part that keeps its figures can still state one of another dataset, such as the years of an
equivalent source. The table therefore says of every number whose it is (`Whose`), and
`without_others` empties those of a withdrawn dataset wherever a model names it, and those of a
dataset that can have a source row an operator named (`withheld_previews.can_have_one`).
"""

from __future__ import annotations

import copy
import logging
import traceback
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from functools import cache, partial
from typing import Any, Final, Protocol, TypeAliasType, cast, get_args

from pydantic import BaseModel

from dfo_apis.search.families.dataset_content import lookup_names
from dfo_apis.search.models import outcomes, request, response
from dfo_apis.search.models.parts import asked, assumption, departure, envelope
from dfo_apis.search.models.spec import (
    coverage,
    options,
    resolved_facts,
    scope,
    spec,
    trace,
)
from dfo_apis.search.models.terms import definition, entity, grammar, identity, statvar
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.models.terms.vocab import DepartureCode
from dfo_apis.search.reading import frame
from dfo_apis.search.reading.words import extracted_date
from dfo_data_tools.platform.telemetry.cloud_logging import log_event
from dfo_data_tools.platform.wire import problem
from search.engine import events
from search.engine.withheld_previews import NO_ROWS, Rows, can_have_one

logger = logging.getLogger(__name__)

_WORLD: Final = "Earth"
"""The one member of a worldwide total's scope."""

DEPARTURES: Final[Mapping[DepartureCode, bool]] = {
    "closest_match": True,
    "measure_not_applied": True,
    "answer_unconfirmed": True,
    # Names the codes the figures add.
    "codes_summed": False,
    "operation_not_applied": True,
    "breakdown_not_applied": True,
    # Count the members without values, name the years served, or say what the values are.
    "entity_unavailable": False,
    "member_unavailable": False,
    "year_unavailable": False,
    "modelled_values": False,
    "group_read_as_members": False,
    "whole_total_read": True,
    "whole_total_unpublished": True,
    # Counts the private donors left out.
    "official_donors_read": False,
    "direction_discarded": True,
    "organisation_read_as_source": True,
    "direction_inferred": True,
    "organisation_read_as_party": True,
    "core_contribution_read": True,
    # States the last year of the dataset it did not answer from.
    "dataset_defaulted": False,
    "scope_limited": True,
}
"""Whether a part shown without figures keeps a departure of each code: one that says how the
question was read stays, and one that states a count, a year, the kind of value or what a read of the
data found goes."""

WARNINGS: Final[Mapping[str, bool]] = {
    "alternates_unevaluated": True,
    "artifact_pair_stale": True,
    "availability_probe_failed": True,
    "bilateral_reading_unavailable": True,
    "binding_folded": True,
    "candidates_collapsed_definite": True,
    "candidates_collapsed_no_data": True,
    # Counts the variables served.
    "catalogue_index_drift": False,
    "child_places_clamped": True,
    "conjunction_cross_shape": True,
    "conjunction_part_ambiguous": True,
    "conjunction_part_no_data": True,
    "constraint_filter_fell_back": True,
    # Name the currencies and years the converted figures leave out.
    "currency_unmapped_omitted": False,
    "date_coverage_partial": False,
    "default_not_declared": True,
    "deflator_missing_omitted": False,
    "deflator_projected": False,
    "degenerate_binding_detected": True,
    "denominator_unverified": True,
    "direction_discarded": True,
    # Says another series holds data.
    "elected_shape_no_data": False,
    "entity_label_unresolved": True,
    "entity_role_disabled": True,
    "exchange_rate_currency_unsettled": True,
    "exchange_rate_direction": True,
    # Counts the places read.
    "family_total_absent": False,
    # Counts the series the answer leaves out.
    "members_absent_from_graph": False,
    "membership_unverified": True,
    "multi_recipient_truncated": True,
    "near_neighbor_ambiguous": True,
    "near_neighbor_pool_widened": True,
    # State the outcome of a read of the data.
    "observations_bulk_fetch_failed": False,
    "observations_converted_scope_unsupported": False,
    "observations_no_dispatchable_facet": False,
    "observations_no_matching_source": False,
    "observations_omitted": False,
    "observations_preview_too_large": False,
    "observations_probe_failed": False,
    "observations_scope_partial": False,
    "observations_series_truncated": False,
    "observations_timed_out": False,
    "observations_windowed_scope_unsupported": False,
    "observations_withdrawn": True,
    "option_coverage_probe_failed": True,
    "option_coverage_timed_out": True,
    "organisation_read_as_party": True,
    "organisation_read_as_source": True,
    "origin_catalogue_stale": True,
    "part_restated": True,
    "place_constraint_seam_off": True,
    "place_scope_defaulted": True,
    "query_qualifier_dropped": True,
    "redundant_binding_dropped": True,
    "retrieval_score_weak": True,
    "role_declaration_unverified": True,
    # Counts the parties with data.
    "role_scope_defaulted": False,
    "role_text_not_recognised": True,
    "skills_index_incomplete": True,
    "skills_index_unavailable": True,
    "skills_not_matchable": True,
    # Says the default holds no data.
    "slot_default_not_applied": False,
    "slot_defaulted": True,
    "standard_probe_places_clamped": True,
    "starved_axis_binding_restored": True,
    "stated_choice_not_applied": True,
    "time_text_not_parsed": True,
    "time_window_defaulted": True,
    "un_system_unavailable": True,
    "unit_conversion_unavailable": True,
    "variable_text_entity_like": True,
    "variables_clamped": True,
    # Says another reading holds data.
    "whole_total_available": False,
    "withdrawal_check_failed": True,
    # Says what a read of the data found.
    "withheld_by_registry": False,
}
"""Whether an answer shown without figures keeps a warning of each code, by the rule of
`DEPARTURES`. A code the table does not list goes."""


class UnruledField(LookupError):
    """A model or field that `FIELDS` does not rule on. Its message holds their names alone, so
    it can be logged."""


class _Given(Enum):
    GIVEN = "given"


GIVEN: Final = _Given.GIVEN
"""The value of a field that the caller of `without_data` supplies, because it depends on more
than the model that holds it: which Specs are withheld, and why."""

type Rebuild = Callable[[Any], object]


class Whose(Enum):
    """The dataset a number, a year or a count was read from."""

    OWN = "the dataset of the Spec or part that holds the model"
    OTHER = "a dataset the model names (`Row.datasets`), which can be another than the part's"
    PICK = "the dataset a pick of the option that holds the model reads (`withheld_options.Picks`)"
    UNNAMED = "can be another dataset than the part's, and the model does not say which"
    HOLDER = "whichever the field holding the model speaks of"
    NONE = "no dataset: the question, the definition, the code index or the service"


@dataclass(frozen=True, slots=True)
class Row:
    """What becomes of each field of one model, its private attributes included.

    `stays` keeps the value, and the models in it follow their own rows. `emptied` replaces it by
    the neutral value named. `rebuilt` replaces it by what a function makes of the model, or by
    what the caller gives (`GIVEN`), and the models in the function's result follow their rows.

    `figures` says whose each number of the model is. `datasets` gives what the datasets
    its `Whose.OTHER` fields were read from are looked up by, and nothing when the model does not
    know them. `identity` gives the definition of that dataset, None when the model does not state
    it. A row has none where `Picks` compares the dataset with the named source rows.
    `of_the_answer` says whether the dataset is one the answer beside the model reads, which then
    states every variable it serves (`ResolvedSpec.served_variables`)."""

    stays: frozenset[str]
    emptied: Mapping[str, object] = field(default_factory=dict)
    rebuilt: Mapping[str, Rebuild | _Given] = field(default_factory=dict)
    figures: Mapping[str, Whose] = field(default_factory=dict)
    datasets: Callable[[Any], Collection[str]] | None = None
    identity: Callable[[Any], BaseIdentity | None] | None = None
    of_the_answer: Callable[[Any], bool] | None = None


def _row(
    stays: str = "",
    *,
    emptied: Mapping[str, object] | None = None,
    rebuilt: Mapping[str, Rebuild | _Given] | None = None,
    own: str = "",
    other: str = "",
    pick: str = "",
    unnamed: str = "",
    holder: str = "",
    none: str = "",
    datasets: Callable[[Any], Collection[str]] | None = None,
    identity: Callable[[Any], BaseIdentity | None] | None = None,
    of_the_answer: Callable[[Any], bool] | None = None,
) -> Row:
    named = {
        Whose.OWN: own,
        Whose.OTHER: other,
        Whose.PICK: pick,
        Whose.UNNAMED: unnamed,
        Whose.HOLDER: holder,
        Whose.NONE: none,
    }
    figures = {name: whose for whose, names in named.items() for name in names.split()}
    if identity is not None:
        datasets = partial(_names_stated, identity)
    return Row(
        frozenset(stays.split()),
        emptied or {},
        rebuilt or {},
        figures,
        datasets,
        identity,
        of_the_answer,
    )


def _names_stated(
    identity: Callable[[Any], BaseIdentity | None], model: BaseModel
) -> Collection[str]:
    """What the dataset whose definition `identity` finds in `model` is looked up by, and nothing,
    so that its figures leave, when the model does not state it."""
    stated = identity(model)
    return [] if stated is None else _named_by(stated)


def _named_by(identity: BaseIdentity) -> Collection[str]:
    """What the dataset of `identity` is looked up by among the withdrawn ones, and nothing when
    that cannot be told."""
    try:
        return lookup_names(identity)
    except Exception as exc:
        log_failure(exc, "named_dataset_without_figures")
        return []


def states_data(code: str) -> bool:
    """Whether a warning of `code` states a count, a year or the outcome of a read of the data."""
    return not WARNINGS.get(code, False)


def kept_departures(departures: Sequence[departure.Departure]) -> list[departure.Departure]:
    """The departures a part shown without figures states (`DEPARTURES`)."""
    return [item for item in departures if DEPARTURES.get(item.code, False)]


def _label(option: scope.Option) -> str:
    """The label without the years it states."""
    return option.undated or option.label


def _worldwide(resolved: spec.ResolvedSpec) -> resolved_facts.ResolvedScope | None:
    """A worldwide total says so. Every other scope lists the members holding data."""
    held = resolved.scope
    return held if held and [member.ref for member in held.members] == [_WORLD] else None


def _licence(resolved: spec.ResolvedSpec) -> resolved_facts.DownloadFacts | None:
    """The licence is the source's, whatever the data holds."""
    download = resolved.download
    return download if download is not None and download.licence is not None else None


def _agreed(resolved: spec.ResolvedSpec) -> list[resolved_facts.OpenConstraintAxisFact] | None:
    """A value every member shares words the measure ("female"). The other facts are counts."""
    facts = resolved.open_axis_facts
    return None if facts is None else [fact for fact in facts if not fact.varies]


def _own_codes(stat_vars: statvar.ResolvedStatVars) -> list[statvar.SourceCode]:
    """The source's code of the one series the definition names. A code left of several series
    says which of them held data."""
    return stat_vars.source_codes if stat_vars.served_count == 1 else []


def _undated(
    offered: options.SlotOptions
    | events.SlotOptionsEvent
    | events.EntityOptionsEvent
    | events.FacetOptionsEvent
    | events.PlaceOptionsEvent
    | options.EntityOptions
    | options.FacetOptions,
) -> list[options.SlotOption]:
    """The options less every span of years, which the data gives."""
    return [option for option in offered.options if option.value.time_window is None]


def _elected(refusal: outcomes.NoData) -> int | None:
    """That a reading was elected, without how many series: a refusal that follows a read of the
    data counts the members that had a value. 0 states no count, and None that no reading was
    elected."""
    return None if refusal.elected_count is None else 0


def _kept_entry_warnings(entry: request.ResubmitPlaceholderEntry) -> list[envelope.Warning]:
    return [warning for warning in entry.warnings if not states_data(warning.code)]


def _bare(
    stated: coverage.CoverageExact | coverage.CoverageBreadth | coverage.CoverageBare,
) -> coverage.CoverageBare:
    """Whether there is data, without its counts and years."""
    return coverage.CoverageBare(has_data=stated.has_data)


_PART: Final = (
    "variable_text separate timing_ms restatement entity_refs operations assumptions origin entry"
    " status"
)
_WORDED: Final[Mapping[str, Rebuild | _Given]] = {
    "warnings": GIVEN,
    "departures": lambda part: kept_departures(part.departures),
}
_SENTENCE: Final[Mapping[str, Rebuild | _Given]] = {
    "rendered_sentence": GIVEN,
    "sentence_plan": GIVEN,
}
_OFFERED: Final[Mapping[str, Rebuild | _Given]] = {"options": _undated}
_ANSWER_ROW: Final = "schema_version query_echo route kind"

FIELDS: Final[Mapping[type[BaseModel], Row | Callable[[Any], BaseModel]]] = {
    # The answer and its parts.
    response.Resolution: _row(
        f"{_ANSWER_ROW} skills", rebuilt={"diagnostics": GIVEN, "parts": GIVEN, **_SENTENCE}
    ),
    response.CatalogueAnswer: _row(f"{_ANSWER_ROW} diagnostics scope"),
    response.DeclinedAnswer: _row(f"{_ANSWER_ROW} diagnostics scope reason"),
    response.Scope: _row("place sources"),
    response.ScopeSource: _row("ref label kind"),
    response.StudioRoute: _row("target mode probability", none="probability"),
    response.Skill: _row("id name description content_version"),
    envelope.QueryEcho: _row("entry_path raw_query normalized_query extract_skipped"),
    envelope.Diagnostics: _row(
        "engine_build trace_id timing_ms llm_usage timed_out",
        rebuilt={"warnings": GIVEN},
        none="llm_usage",
    ),
    envelope.Timing: _row("total by_step", none="total by_step"),
    envelope.Warning: _row("code severity message spec_id params _lost_menu", own="params"),
    response.DefinitePart: _row(
        f"{_PART} asked sources excluded_sources search_unfinished",
        # The Spec holds a definite part's sentence.
        emptied={"rendered_sentence": None, "sentence_plan": None},
        rebuilt={"spec": GIVEN, **_WORDED},
    ),
    response.CandidatesPart: _row(
        f"{_PART} reading_assumptions reading_entries search_unfinished",
        rebuilt={"candidates": GIVEN, **_WORDED, **_SENTENCE},
    ),
    response.NoDataPart: _row(
        f"{_PART} sources", rebuilt={"no_data": GIVEN, **_WORDED, **_SENTENCE}
    ),
    # It holds no Spec, so nothing in it is read from a dataset.
    response.UnsupportedPart: _row(
        f"{_PART} warnings departures rendered_sentence sentence_plan unsupported"
    ),
    response.Unsupported: _row("code pointer detail cause definition"),
    response.EntityRefs: _row("text refs"),
    response.PartSource: _row(
        "key label kind current status reason measure_label measure_differs caveats request"
        " identity spec_id served",
        emptied={"years": None, "series": None},
        other="years series",
        identity=lambda source: source.served,
        of_the_answer=lambda source: source.current,
    ),
    outcomes.CandidateSet: _row(
        "ordering max_candidates truncated", rebuilt={"specs": GIVEN}, none="max_candidates"
    ),
    outcomes.NoData: _row(
        "reason cause category message gate entity_terms ambiguous_entities source_terms"
        " ambiguous_sources unit_alternatives unbound_qualifiers denominator options"
        " rate_gap search_unfinished source_unsearched",
        rebuilt={
            "nearest_real": GIVEN,
            "flagged_match": GIVEN,
            "alternate_match": GIVEN,
            "elected_count": _elected,
        },
        own="elected_count",
        # The years are the conversion tables', which no dataset's figures say.
        none="rate_gap",
    ),
    outcomes.AmbiguousEntityGroup: _row("text candidates"),
    outcomes.AmbiguousEntityCandidate: _row("ref label kind"),
    outcomes.AmbiguousSourceGroup: _row("text candidates"),
    outcomes.AmbiguousSourceCandidate: _row("ref label kind"),
    outcomes.UnitAlternative: _row("currency label"),
    outcomes.NoDataDenominator: _row("asked found"),
    outcomes.NoDataOption: _row("mentions label data_query entity_choice", none="entity_choice"),
    departure.Departure: _row(
        "code binding_ref asked shown text undated total by_conversion", unnamed="text"
    ),
    departure.SideTotal: _row("role refs year", pick="year"),
    assumption.Assumption: _row("kind binding_ref text refs asked"),
    # What the reader asked, and the requests that ask it again.
    request.ParsedInput: _row(
        "kind target_kind analysis entities parts raw_query user_message carried_entries"
    ),
    request.ParsedPart: _row(
        "variable_text entities time_text unit_text sources source_text provenance source_code"
        " operations open_roles separate dates unit quantity qualifiers breakdowns purpose_codes"
    ),
    request.ParsedEntity: _row("text name role_text dcid members excluded"),
    request.SourceMention: _row("text ref polarity"),
    request.Operation: _row("verb phrase over target_year", none="target_year"),
    request.ParsedDate: _row("kind start end years", none="start end years"),
    request.ParsedUnit: _row("currency prices base_year", none="base_year"),
    request.ParsedQuantity: _row("form base scale", none="scale"),
    request.PartOrigin: _row("identity entity_groups assumptions asked publishers offers"),
    request.OriginPublisher: _row("ref label"),
    request.DatasetResubmitInput: _row("kind entries raw_query"),
    request.ResubmitIdentityEntry: _row(
        "entry_kind variable_text identity entity_groups separate operations assumptions origin"
        " asked excluded_sources scope_entries whole"
    ),
    request.WholeRequest: _row("axis option_id"),
    request.ResubmitCandidatesEntry: _row(
        "entry_kind variable_text ordering truncated candidates excluded_sources separate"
        " operations"
    ),
    request.ResubmitCandidate: _row("identity entity_groups assumptions asked"),
    request.ResubmitPlaceholderEntry: _row(
        "entry_kind variable_text status reason code separate operations origin excluded_sources"
        " restatement form bound_roles direction_readings untold_groups",
        rebuilt={"warnings": _kept_entry_warnings},
    ),
    request.ResubmitParsedEntry: _row("entry_kind part"),
    asked.PartAsked: _row("measure window excluded_datasets exclusions warnings question"),
    asked.AskedMeasure: _row("axis value kind"),
    asked.AskedExclusion: _row("phrase organisations idle_measure"),
    asked.AskedOrganisation: _row("name parties"),
    # `ReadingWarningCode` admits only codes about the reading of the question.
    asked.AskedWarning: _row("code on severity message measure"),
    asked.AskedQuestion: _row(
        "members_in_words entity_words entity_readings stated_scope named_sides whole_sides"
        " dataset named_sets whole_named undirected noted_words"
    ),
    asked.AskedReading: _row("reading ref total group_id"),
    asked.AskedSide: _row("axis entities"),
    asked.AskedSet: _row("role group members named_alone"),
    asked.AskedPopulation: _row("words parties"),
    asked.AskedDirection: _row("words places axis read_by listed_by listed_label"),
    # The definition, whose hash is the dataset's id. A composite answering "latest" can hold the
    # year it elected here, which cannot go without changing the id.
    definition.SpecDefinition: _row("schema_version spec_id identity"),
    # `family` and `party_totals` are fields at identity version 2 alone. They name the
    # family of variables the definition reads, and say whether it keeps the group totals of its
    # open party roles.
    identity.BaseIdentity: _row(
        "identity_version family party_totals shape slots entities requested_window facets"
        " open_roles"
    ),
    identity.IdentityShapeSchema: _row(
        "kind population_type measured_property stat_type measurement_qualifier"
        " measurement_denominator"
    ),
    identity.IdentityShapeDenominatorRef: _row("ref"),
    identity.IdentityShapeDenominatorUnresolved: _row("unresolved"),
    identity.IdentityShapePin: _row("kind id"),
    identity.IdentitySlot: _row("property binding"),
    identity.IdentityBindingValue: _row("state ref"),
    identity.IdentityBindingSet: _row("state refs"),
    identity.IdentityBindingUnbound: _row("state"),
    # At identity version 2 alone.
    identity.IdentityBindingAbsent: _row("state"),
    identity.IdentityBindingExact: _row("state ref"),
    identity.IdentityWindowAll: _row("include kind"),
    identity.IdentityWindowLatest: _row("include kind"),
    identity.IdentityWindowRange: _row(
        "include kind start_year end_year", none="start_year end_year"
    ),
    identity.IdentityFacetValueRequest: _row("state request"),
    identity.IdentityUnitRequest: _row("currency prices base_year", none="base_year"),
    identity.IdentityCurrencyRole: _row("role"),
    identity.IdentityFacetValueAbsent: _row("state ref"),
    identity.IdentityFacetValueNationalCurrency: _row("state national_currency"),
    entity.EntityGroup: _row(
        # The code index says what a group's published total counts beside its members.
        "ref label entity_type total group_id members whole_of holds_multilaterals side_classes"
        " left_out sum_differs"
    ),
    entity.ResolvedEntity: _row(
        "ref label entity_type role party_kind party_class multilateral confidence"
    ),
    # The resolved Spec.
    spec.Spec: _row("spec_id definition", rebuilt={"resolved": GIVEN}),
    spec.NearestRealSpec: _row("spec_id definition relaxation", rebuilt={"resolved": GIVEN}),
    spec.Relaxation: _row("axis property_dcid dropped_value_dcids"),
    spec.ResolvedSpec: _row(
        "shape inapplicable_slots unresolved_slots stat_vars entities entity_groups coverage"
        " coverage_stamp facets slot_options entity_options facet_options trace confidence basis"
        " skills alternative_measures measure_label measure_label_axes measure_axis_values"
        " concept_label published_tables related_group related_measures role_axis_facts"
        " unit_conversion price_bases scope_choices _named_sets _named_alone _group_totals"
        " _sentence_facts _measure_label_named_values _unit_lexicon_version"
        " _declaration_version _built_shape_label",
        emptied={
            "headline": None,
            "years_with_data": None,
            "available_at_place": None,
            "bound_axis_facts": None,
            "_unserved_entities": (),
            "_unserved_members": (),
            "_data_years": None,
            "_shared_year": None,
            "_components": (),
            "_held_members": frozenset(),
            "_served_variables": None,
            "_continued": False,
            "_component_continued": (),
            "_component_held_back": (),
            "_members": None,
        },
        rebuilt={
            "slots": GIVEN,
            "observations": GIVEN,
            "equivalent_readings": GIVEN,
            "download": _licence,
            "scope": _worldwide,
            "open_axis_facts": _agreed,
            **_SENTENCE,
        },
        own="coverage headline observations years_with_data",
    ),
    grammar.Shape: _row(
        # `member_count` is the size of the definition's family.
        "shape_id label population_type measured_property stat_type measurement_qualifier"
        " measurement_denominator measurement_denominator_unresolved slot_keys member_count"
        " member_digest refine_supported data_commons upstream",
        none="member_count",
    ),
    grammar.GraphRef: _row("ref label"),
    grammar.SlotKey: _row("axis property label"),
    grammar.DataCommonsRef: _row("id label"),
    grammar.ShapeUpstream: _row("source data_commons"),
    grammar.SourceRef: _row("ref label"),
    grammar.ProvenanceRef: _row("ref label source data_commons documentation"),
    grammar.Slot: _row("key binding expansion summable", own="binding"),
    grammar.BindingValue: _row("kind value", holder="value"),
    grammar.SlotValue: _row("ref value_kind time_window literal", holder="time_window"),
    grammar.TimeWindow: _row("start_year end_year include", holder="start_year end_year"),
    grammar.BindingSet: _row("kind values set_ref", holder="values"),
    grammar.BindingUnbound: _row("kind"),
    grammar.Expansion: _row("added"),
    grammar.SentenceToken: _row(
        "kind text axis segment property_dcid role entity_choice binding_ref entity_refs states"
        " distinguishes part_index",
        none="entity_choice part_index",
    ),
    statvar.ResolvedStatVars: _row(
        # `served_count` follows from the definition. `member_count` counts the members with
        # data, and the wire requires it: a floor of 0 states none. `per_series_members` names
        # the series that hold data.
        "served_count sums_components splices_components sums_one_component",
        emptied={
            "member_count": 0,
            "member_count_exact": False,
            "data_date_range": None,
            "per_series_members": None,
        },
        rebuilt={"source_codes": _own_codes},
        own="data_date_range member_count served_count",
    ),
    statvar.SourceCode: _row("provenance code exact"),
    coverage.CoverageExact: _bare,
    coverage.CoverageBreadth: _bare,
    coverage.CoverageBare: _bare,
    resolved_facts.DownloadFacts: _row(
        "licence",
        emptied={"rows": None, "rows_exact": False, "series": None, "window": None},
        own="rows series window",
    ),
    resolved_facts.DownloadLicence: _row("label"),
    resolved_facts.ResolvedScope: _row("axis members unsettled"),
    resolved_facts.ResolvedFacet: _row(
        "basis ref label currency source data_commons documentation account selection refs prices"
        # Whether the engine narrowed the unit itself, and whether the request asks for the
        # declared unit: how the question was read, with no figure.
        " stated_prices request_basis chosen_by_engine asked_as_declared"
    ),
    resolved_facts.SpecAlternativeMeasure: _row(
        "definition label axis measure_axis_values",
        emptied={"served_rows": None, "served_rows_exact": None},
        other="served_rows served_rows_exact",
        identity=lambda measure: measure.definition.identity,
    ),
    resolved_facts.MeasureAxisValue: _row("axis value"),
    resolved_facts.RelatedMeasure: _row("stat_var definition"),
    resolved_facts.OpenConstraintAxisFact: _row(
        # `distinct_count` is 1 beside the shared value and 0 without one.
        "property varies value distinct_count",
        emptied={"undeclared_count": 0, "values": []},
        own="distinct_count undeclared_count values",
    ),
    resolved_facts.RoleAxisFact: _row(
        "role holds_multilaterals",
        emptied={"member_count": None, "residual_count": None, "members_available": False},
        own="member_count residual_count",
    ),
    resolved_facts.UnitConversion: _row(
        # `default_base_year` is the service's setting. Each currency states the served years it
        # converts.
        "default_base_year role_currencies deflation_basis default_year_lacks",
        emptied={"currencies": []},
        own="currencies",
        none="default_base_year",
    ),
    resolved_facts.PriceBasisRoute: _row("prices via"),
    options.SlotOptions: _row("key truncated source", rebuilt=_OFFERED),
    options.EntityOptions: _row("entity_ref role truncated source", rebuilt=_OFFERED),
    options.FacetOptions: _row("axis truncated source", rebuilt=_OFFERED),
    options.SlotOption: _row(
        "value coverage relation parent party_kind",
        emptied={
            "member_count": None,
            "served_rows": None,
            "served_rows_exact": None,
            "counted": False,
        },
        own="value",
        pick="coverage served_rows counted",
        none="member_count",
    ),
    trace.ResolutionTrace: _row(
        "resolved_entities resolved_sources slot_filters query_qualifiers requested_window"
        " capability_version stated_form",
        # Name the series that hold data, and the tables a conversion read.
        emptied={"default_reading": None, "conversion": None},
        own="conversion default_reading",
        none="requested_window",
    ),
    trace.ResolvedFilter: _row("key binding_kind refs provenance"),
    trace.ResolvedQualifier: _row(
        "text named slot disposition start end evidence operation selected held_by",
        none="start end",
    ),
    scope.PartScope: _row(
        "id base rule_version entries dropped_entries choices compiled ledger derived"
    ),
    scope.Entry: _row("axis option_id provenance concept origin"),
    scope.TextOrigin: _row("kind text start end", none="start end"),
    scope.ChoiceOrigin: _row("kind choice_id"),
    scope.DroppedEntry: _row("entry code cause"),
    scope.ScopeChoice: _row("id axis rule provenance active options"),
    scope.Option: _row(
        "option_id binding availability",
        emptied={"undated": None},
        rebuilt={"label": _label},
        pick="label",
    ),
    scope.SlotBinding: _row("kind slot state refs", emptied={"window": None}, pick="window"),
    scope.EntitiesBinding: _row("kind role add"),
    scope.ShapeBinding: _row("kind measured_property netting_basis provenance"),
    scope.ProviderBinding: _row("kind scope provenance", emptied={"window": None}, pick="window"),
    scope.SideBinding: _row("kind role refs"),
    scope.OptionAvailability: _row("status code detail", emptied={"years": None}, pick="years"),
    scope.CompiledScope: _row("spec_id identity components"),
    scope.Component: _row(
        "role provenance identity",
        emptied={"periods": None, "content_version": None, "stat_vars": None},
        other="periods content_version stat_vars",
        identity=lambda component: component.identity,
        of_the_answer=lambda _: True,
    ),
    scope.LedgerStep: _row("axis prior applied revision", none="revision"),
    scope.DerivedWhole: _row(
        "axis kind part whole alternatives rebind",
        emptied={"years": None, "members": None},
        # Both figures serve the years.
        other="years members",
        datasets=lambda derived: [derived.part.spec_id, derived.whole.spec_id],
    ),
    scope.DerivedSide: _row("spec_id option_id provider populations"),
    # The stream. The events before the `response` state the question and the reading of it.
    events.RouteEvent: _row("kind target mode probability trace_id", none="probability"),
    events.StepEvent: _row("kind variable_index step ran ms", none="variable_index ms"),
    events.InterpretationEvent: _row(
        "kind variables entities dates expected_results part_texts", none="expected_results"
    ),
    extracted_date.ExtractedDate: _row(
        "kind start end relative trailing_years", none="trailing_years"
    ),
    events.FrameEvent: _row(
        "kind variable_index frame denominators_on_offer", none="variable_index"
    ),
    frame.Frame: _row(
        "variable places window unit sources operations open_roles price_basis measure"
        " normalisation unresolved"
    ),
    frame.Stated: _row("value stated_by"),
    frame.FramePlace: _row("name stated_by direction direction_stated reading pin dcids"),
    frame.FrameMeasure: _row("codes measure_class stat_type dropped slot_defaults"),
    frame.VocabularyCodes: _row("vocabulary codes"),
    frame.SlotDefault: _row("property value stated_by"),
    frame.FrameNormalisation: _row("form denominator"),
    frame.Unresolved: _row("kind subject readings"),
    events.ShapeEvent: _row(
        "kind provisional variable_index shape_id label slot_keys sentence_plan slot_options"
        " refine_supported",
        none="variable_index",
    ),
    events.SentenceEvent: _row(
        "kind variable_index spec_id",
        rebuilt={"sentence_plan": GIVEN, "slots": GIVEN},
        none="variable_index",
    ),
    events.ResponseEvent: _row("kind", rebuilt={"response": GIVEN}),
    events.SlotOptionsEvent: _row("kind spec_id key truncated", rebuilt=_OFFERED),
    events.EntityOptionsEvent: _row("kind spec_id entity_ref role truncated", rebuilt=_OFFERED),
    events.PlaceOptionsEvent: _row(
        "kind spec_id role scope anchor_ref truncated", rebuilt=_OFFERED
    ),
    events.FacetOptionsEvent: _row("kind spec_id axis truncated sources", rebuilt=_OFFERED),
    events.PartSources: _row("part_index sources", none="part_index"),
    events.ObservationsEvent: _row(
        "kind spec_id _degraded",
        emptied={"headline": None},
        rebuilt={"observations": GIVEN},
        own="headline observations",
    ),
    events.DoneEvent: _row(
        "kind elapsed_ms timed_out degraded_leg trace_id telemetry",
        rebuilt={"warnings": GIVEN, "late_departures": GIVEN},
        none="elapsed_ms",
    ),
    events.DoneTelemetry: _row("llm_usage", none="llm_usage"),
    events.LateDepartures: _row(
        "part_index spec_id",
        rebuilt={"departures": lambda late: kept_departures(late.departures)},
        none="part_index",
    ),
    events.ErrorEvent: _row(
        "type title status detail code pointer alternatives truncated issues cause constraint_id"
        " ceiling_kind count cap limit_name retry_mode trace_id capability_version retryable kind",
        none="status count cap",
    ),
    problem.Alternative: _row("ref label"),
    problem.ProblemIssue: _row("pointer member axis alternatives truncated code detail"),
    problem.Cause: _row("code entities truncated"),
}
"""What becomes of each field of each model an answer or its stream can hold. A model whose row
is a function is replaced whole by what it returns."""


def row_of(model: type[BaseModel]) -> Row | Callable[[Any], BaseModel]:
    """The row of `model`, a generic model's by its unparametrised class.

    Raises:
        UnruledField: the table does not list `model`.
    """
    origin = model.__pydantic_generic_metadata__["origin"] or model
    row = FIELDS.get(origin)
    if row is None:
        raise UnruledField(f"{origin.__name__} has no row in withheld_fields.FIELDS")
    return row


def _shown(value: object) -> object:
    """`value` with every model in it as its row shows it, or `value` itself when none changes."""
    if isinstance(value, BaseModel):
        return without_data(value)
    if isinstance(value, Mapping):
        shown = {key: _shown(item) for key, item in value.items()}
        return shown if any(shown[key] is not value[key] for key in value) else value
    if isinstance(value, list | tuple):
        items = [_shown(item) for item in value]
        if all(new is old for new, old in zip(items, value, strict=True)):
            return value
        return items if isinstance(value, list) else tuple(items)
    return value


def without_data[M: BaseModel](model: M, **given: object) -> M:
    """`model` with every field as its row in `FIELDS` says, and `model` itself when nothing
    changes. `given` holds the fields the row leaves to the caller (`GIVEN`), as they are to be
    shown.

    Raises:
        UnruledField: the table does not list `model`, one of its fields or a model in it, or
            `given` does not hold the fields the row leaves to the caller.
    """
    row = row_of(type(model))
    if not isinstance(row, Row):
        shown = row(model)
        # Models of one union stand for each other in the field that holds them.
        return model if shown == model else cast("M", shown)
    wanted = {name for name, rule in row.rebuilt.items() if rule is GIVEN}
    if given.keys() != wanted:
        raise UnruledField(f"{type(model).__name__} takes {sorted(wanted)}, not {sorted(given)}")
    update: dict[str, object] = {}
    for name in (*type(model).model_fields, *type(model).__private_attributes__):
        held = getattr(model, name)
        if name in given:
            if given[name] is not held:
                update[name] = given[name]
            continue
        if name in row.stays:
            value = held if name.startswith("_") else _shown(held)
        elif name in row.emptied:
            value = copy.copy(row.emptied[name])
        elif name in row.rebuilt:
            value = _shown(cast("Rebuild", row.rebuilt[name])(model))
        else:
            raise UnruledField(f"{type(model).__name__}.{name} is not in withheld_fields.FIELDS")
        if value is not held and value != held:
            update[name] = value
    if not update:
        return model
    shown = model.model_copy(
        update={name: value for name, value in update.items() if not name.startswith("_")}
    )
    for name, value in update.items():
        if name.startswith("_"):
            setattr(shown, name, value)
    return shown


def models_in(annotation: object) -> Iterator[type[BaseModel]]:
    """Every model a field annotated `annotation` can hold itself, less those inside them."""
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        yield annotation
    if isinstance(annotation, TypeAliasType):
        yield from models_in(annotation.__value__)
    for argument in get_args(annotation):
        yield from models_in(argument)


@cache
def _speaks_of_others(model: type[BaseModel]) -> bool:
    """Whether `model`, or a model inside it, has a figure of a dataset it names."""
    unread, seen = [model], set()
    while unread:
        held = unread.pop()
        origin = held.__pydantic_generic_metadata__["origin"] or held
        row = FIELDS.get(origin)
        if held in seen or not isinstance(row, Row):
            continue
        if row.datasets is not None:
            return True
        seen.add(held)
        unread += [m for info in held.model_fields.values() for m in models_in(info.annotation)]
    return False


@cache
def _ways_to_others(model: type[BaseModel]) -> tuple[str, ...]:
    """The fields of `model` that can hold a figure of a dataset named inside them."""
    return tuple(
        name
        for name, info in model.model_fields.items()
        if any(_speaks_of_others(inner) for inner in models_in(info.annotation))
    )


def _withdrawn(
    value: BaseModel,
    row: Row,
    withdrawn: frozenset[str] | None,
    rows: Rows,
    served: Collection[str] | None,
) -> bool:
    """Whether the dataset that `value`, a model of `row`, names is one of `withdrawn` or can have
    a source row of `rows`, or cannot be told. `served` are the variables of the answer that
    `value` stands beside."""
    if withdrawn is None:
        return True
    if rows and row.identity is not None:
        identity = row.identity(value)
        own = row.of_the_answer is not None and row.of_the_answer(value)
        if identity is None or can_have_one(identity, served if own else None, rows):
            return True
    if not withdrawn or row.datasets is None:
        return False
    named = row.datasets(value)
    return not named or not withdrawn.isdisjoint(named)


class Offers(Protocol):
    """What the options of an answer state of the datasets a pick of them reads
    (`withheld_options.Picks`)."""

    def shown[S: spec.Spec](
        self, held: S, withdrawn: frozenset[str] | None, rows: Rows, /
    ) -> S: ...


def without_others[T](
    value: T,
    withdrawn: frozenset[str] | None,
    picks: Offers | None = None,
    rows: Rows = NO_ROWS,
    *,
    served: Collection[str] | None = None,
) -> T:
    """`value` with no figure of a dataset that a model in it names and that is one of `withdrawn`
    or can have a source row of `rows`, or of any dataset it names when `withdrawn` is None, and
    `value` itself when nothing changes. The model keeps its names. One that does not know its
    dataset loses the figures too, unless nothing is withdrawn. `picks` does the same for the
    options of each Spec in it. `served` are the variables of the answer that `value` stands
    beside, None where they are not known."""
    if withdrawn == frozenset() and not rows:
        return value
    if isinstance(value, Mapping):
        held = {
            key: without_others(item, withdrawn, picks, rows, served=served)
            for key, item in value.items()
        }
        return cast("T", held) if any(held[key] is not value[key] for key in value) else value
    if isinstance(value, list | tuple):
        items = [without_others(item, withdrawn, picks, rows, served=served) for item in value]
        if all(new is old for new, old in zip(items, value, strict=True)):
            return value
        return cast("T", items if isinstance(value, list) else tuple(items))
    if not isinstance(value, BaseModel):
        return value
    answer = value.spec if isinstance(value, response.DefinitePart) else value
    if isinstance(answer, spec.Spec):
        served = answer.resolved.served_variables
    update: dict[str, object] = {}
    row = row_of(type(value))
    if isinstance(row, Row) and row.datasets is not None:
        stated = {
            name: row.emptied[name]
            for name, whose in row.figures.items()
            if whose is Whose.OTHER and getattr(value, name) != row.emptied[name]
        }
        if stated and _withdrawn(value, row, withdrawn, rows, served):
            update |= stated
    for name in _ways_to_others(type(value)):
        held = getattr(value, name)
        shown = without_others(held, withdrawn, picks, rows, served=served)
        if shown is not held:
            update[name] = shown
    shown = value.model_copy(update=update) if update else value
    if picks is not None and isinstance(shown, spec.Spec):
        shown = picks.shown(shown, withdrawn, rows)
    return shown


def log_failure(exc: Exception, shown: str, *, options: int | None = None) -> None:
    """Log where `exc` was raised and its class, as the event an alert counts, with how many
    `options` it left without figures. Its message can quote the answer, so only the field
    table's own is logged (`UnruledField`)."""
    at = traceback.extract_tb(exc.__traceback__)[-1]
    log_event(
        logger,
        logging.ERROR,
        "withholding_failed",
        shown=shown,
        error=type(exc).__name__,
        at=f"{at.name}:{at.lineno}",
        unruled=str(exc) if isinstance(exc, UnruledField) else None,
        options=options,
    )


__all__ = [
    "DEPARTURES",
    "FIELDS",
    "GIVEN",
    "WARNINGS",
    "Offers",
    "Row",
    "UnruledField",
    "Whose",
    "kept_departures",
    "log_failure",
    "models_in",
    "row_of",
    "states_data",
    "without_data",
    "without_others",
]
