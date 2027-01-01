from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializationInfo,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    computed_field,
    field_validator,
    model_serializer,
)
from pydantic.json_schema import SkipJsonSchema

from dfo_apis.search.models.outcomes import CandidateSet, NoData
from dfo_apis.search.models.parts.asked import PartAsked
from dfo_apis.search.models.parts.assumption import Assumption
from dfo_apis.search.models.parts.departure import Departure, departures_in_precedence_order
from dfo_apis.search.models.parts.envelope import Diagnostics, QueryEcho, Timing, Warning
from dfo_apis.search.models.request import (
    MAX_EXCLUDED_SOURCES,
    OPERATIONS_DESCRIPTION,
    Operation,
    ParsedPart,
    is_false,
    is_none,
)
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.terms.base import ROW_IDENTITY, StrictModel
from dfo_apis.search.models.terms.grammar import GraphRef, SentenceToken
from dfo_apis.search.models.terms.identity import BaseIdentity, WireIdentity
from dfo_apis.search.models.terms.vocab import (
    SCHEMA_VERSION,
    DeclinedReason,
    SourceGreyReason,
    SourceKind,
    SourceRefKind,
    SourceStatus,
    StatusLiteral,
    require_schema_version_int,
)
from dfo_data_tools.platform.wire.problem import Cause


class EntityRefs(StrictModel):
    """The graph nodes one entity row of a part's restatement binds in the answer."""

    text: str = Field(
        description=(
            "the entity text, equal to restatement.entities[i].text, where i is this "
            "entry's position in Part.entity_refs"
        )
    )
    refs: list[str] = Field(
        description=(
            "the refs the part's answer binds for `text`: a place gives its node; a "
            "group, continent or subregion bound as itself gives its own node, or the "
            "total its dataset publishes for it (G7 bound as GroupOfSeven); one bound as "
            "its members gives the set's own ref first (its node, else that total, else "
            "its registry id) and then the members, sorted. In a part refused before its "
            "places were bound, a text that resolved to one node gives that node, and a "
            "group or a set read as its members gives []. [] for an ambiguous text and one "
            "that resolved to no node or a node the answer does not bind"
        )
    )


def _is_empty(value: list[object] | dict[str, object]) -> bool:
    return not value


class PartSourceYears(StrictModel):
    """The first and last year a source holds for a part's question."""

    first: int = Field(description="the first year it holds within the question's window")
    last: int = Field(description="the last year it holds within the question's window")


_WIRE_IDENTITY: TypeAdapter[BaseIdentity] = TypeAdapter(WireIdentity)


class PartSource(StrictModel):
    """One source of a part's answer: a dataset the code index declares to publish the
    quantity the part's answer shows, or another publisher of the answer's
    StatVars. One entry of DefinitePart.sources or NoDataPart.sources."""

    key: str = Field(
        description=(
            "the source's ref, unique within the list: the "
            "declared dataset's ref for an equivalent row, such as "
            "dataset/InternationalAidTransparencyInitiative, and the provenance ref for a "
            "same_series row"
        )
    )
    label: str = Field(
        description="the source's display name, such as 'International Aid Transparency Initiative'"
    )
    kind: SourceKind = Field(
        description=(
            "'equivalent' for a dataset the code index "
            "declares to publish the quantity of the part's answer, whose "
            "StatVars can differ; 'same_series' for another publisher of the answer's own "
            "StatVars, from the Spec's facet_options entry with axis 'provenance'"
        )
    )
    current: bool = Field(
        description=(
            "true on the row the part's answer reads: its own dataset, else its own "
            "publisher. At most one row is current"
        )
    )
    status: SourceStatus = Field(
        description=(
            "'offered' when the source can answer the question; 'greyed' when the "
            "source cannot answer the question, with the reason in `reason`"
        )
    )
    reason: SourceGreyReason | None = Field(
        default=None,
        exclude_if=is_none,
        description=(
            "why a row is greyed: source_excluded (the answer's "
            "asked.excluded_datasets hold the dataset), role_not_published (no figure on a "
            "side the "
            "answer binds a place or party on, or on a side its question asked to break "
            "down by member, as 'by recipient' asks), no_counterpart (a bound code reads as a "
            "concept the dataset declares absent), not_declared (a bound code reads as no "
            "concept declared for the dataset), measure_not_published (the question named a "
            "measure value the dataset does not publish), facet_not_available (the "
            "answer's facet pins, a unit, method or provenance, admit none of the "
            "dataset's series of the request), no_data (no series of the request in the "
            "coverage snapshot) or mint_failed (the row failed to build). Left out on an "
            "offered row"
        ),
    )
    measure_label: str | None = Field(
        default=None,
        exclude_if=is_none,
        description=(
            "the measure an answer from this row shows, as the answered "
            "Spec.resolved.measure_label names it, such as 'gross disbursements'; on a "
            "same_series row, the answer's own. Left out on a greyed row. Clients must not "
            "parse it"
        ),
    )
    measure_differs: bool = Field(
        default=False,
        description=(
            "true when the row's measure is not the answer's: the dataset publishes no "
            "figure on a measure the answer's measure election chose, and its own election "
            "chose another, such as gross disbursements beside net ODA. False on a "
            "same_series row"
        ),
    )
    years: PartSourceYears | None = Field(
        default=None,
        exclude_if=is_none,
        description=(
            "the first and last year the coverage snapshot holds for the row's request "
            "within the question's window, counting the series its facet pins admit, or for "
            "a composite the years its components serve. Left out on a greyed row and on a "
            "same_series row"
        ),
    )
    series: int | None = Field(
        default=None,
        exclude_if=is_none,
        description=(
            "the series the coverage snapshot holds for the row's request in the last of "
            "those years, the series the answer's headline counts, a composite's over every "
            "component serving that year. Left out where the snapshot does not count them, "
            "on a greyed row and on a same_series row"
        ),
    )
    caveats: list[str] = Field(
        default_factory=list,
        exclude_if=_is_empty,
        description=(
            "machine codes for how the row's figures differ from the answer's beyond the "
            "measure: the codes the code index declares for the dataset on the quantity, "
            "such as overlapping_reporters, and concept_narrower, concept_broader or "
            "concept_overlapping where a translated code, or the dataset's whole table, "
            "covers less, more or other than the answer's. Left out when empty"
        ),
    )
    identity: SkipJsonSchema[WireIdentity | None] = Field(
        default=None,
        exclude=True,
        description=(
            "the identity this source answers the part with, "
            "set on every offered row. "
            "Only the engine sets it, and a dump carries it only under the "
            "`ROW_IDENTITY_CONTEXT` serialisation context"
        ),
    )
    spec_id: SkipJsonSchema[str | None] = Field(
        default=None,
        exclude=True,
        description=(
            "the spec_id of the Spec this row answers, whose `years` and `series` it states, "
            "set on every offered equivalent row. It differs from the id of `identity` where "
            "that asks a composite for its latest year. Only the engine sets it, and a dump "
            "carries it as it carries `identity`. No answer sends it"
        ),
    )
    served: SkipJsonSchema[WireIdentity | None] = Field(
        default=None,
        exclude=True,
        description=(
            "the identity of the Spec this row answers, the one `spec_id` is the id of. Only the "
            "engine sets it, beside `spec_id`, and a dump carries it as it carries `identity`"
        ),
    )

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo):
        # Left unannotated because pydantic publishes a wrap serialiser's return annotation as
        # the model's serialisation schema. The v1 wire leaves `identity`, `spec_id` and `served`
        # out. A caller that reads them passes `ROW_IDENTITY_CONTEXT`.
        data = handler(self)
        if not (info.context and info.context.get(ROW_IDENTITY)):
            return data
        if self.spec_id is not None:
            data["spec_id"] = self.spec_id
        for name in ("identity", "served"):
            if (stated := getattr(self, name)) is not None:
                data[name] = _WIRE_IDENTITY.dump_python(
                    stated,
                    mode="json" if info.mode_is_json() else "python",
                    exclude_none=info.exclude_none,
                )
        return data


class _PartBase(StrictModel):
    """Fields every part variant carries, whatever its status."""

    variable_text: str | None = Field(
        default=None,
        description=(
            "the variable text this part answers, in the order asked. This part's "
            "position in Resolution.parts is its variable_index. Null only "
            "when the whole posted query was empty or whitespace-only (raw_text "
            "door), which refuses variable_not_resolved before extraction runs and "
            "so has no text to name."
        ),
    )
    separate: bool = Field(
        default=False,
        exclude_if=is_false,
        description=(
            "true when this part was asked beside the others to be compared with them. "
            "Two parts marked separate that "
            "resolve to one reading carry the same spec_id and stay two parts. False, the "
            "default, is omitted"
        ),
    )
    warnings: list[Warning] = Field(
        default_factory=list,
        description=(
            "this part's own run-health signals. A part folded into an earlier part's "
            "spec (see DefinitePart.spec) carries binding_folded, plus "
            "stated_choice_not_applied for each stated entry the merged spec's "
            "scope_choices.dropped_entries lists. The merged "
            "spec's own resolved warnings live only on the first part that carries it. "
            "An unfolded part carries the warnings raised while resolving this part, "
            "plus observations_omitted on a candidates part when response_options."
            "include_observations was set."
        ),
    )
    timing_ms: Timing | None = Field(
        default=None,
        description=(
            "this part's own latency breakdown, where by_step names only the phases "
            "this part ran and total sums them, leaving out the shape_* stages nested "
            "inside shape. Excludes the shared, once-per-request "
            "steps (e.g. extract), which diagnostics.timing_ms.by_step carries once "
            "for the whole request; distinct too from diagnostics.timing_ms.total, "
            "the whole request's wall-clock elapsed time."
        ),
    )
    rendered_sentence: str | None = Field(
        default=None,
        description=(
            "a human-readable string. For candidates, a header naming how many readings "
            "there are ('3 readings.'), then each shown candidate's heading and a byline "
            "led by the source and span that set it apart; for no_data, a heading in "
            "the same claim form naming the entity, measure, and counterpart that were "
            "checked. Either ends with the text of this part's departures, in order, "
            "and a candidates part's then closes with its assumptions clause. "
            "For a definite part this stays null or omitted: the confirmation sentence "
            "(heading and byline) lives at spec.resolved.rendered_sentence, and its "
            "departures reach the envelope's composed sentence."
        ),
    )
    sentence_plan: list[SentenceToken] | None = Field(
        default=None,
        description=(
            "the ordered token form of rendered_sentence, present whenever it is. "
            "For a definite part this stays null or omitted. spec.resolved.sentence_plan "
            "carries the confirmation sentence's own plan instead."
        ),
    )
    restatement: ParsedPart | None = Field(
        default=None,
        description=(
            "the ParsedPart that reproduces this part's own resolution inputs -- the "
            "same entities, resolved time window, unit text, and source text the "
            "engine actually used to resolve this one leg -- so a client holding this "
            "part alone can copy it straight into a fresh ParsedInput.parts entry and "
            "re-resolve it faithfully, without flattening it into the whole query's "
            "variable_text the way variable_text alone would. Canonical, not verbatim: "
            "for a raw_text part, time_text is the equivalent phrase this door's own "
            "time grammar recognises (e.g. '2015 to 2020'), not the user's original "
            "words, since the engine's date extraction keeps only the structured "
            "window and discards the phrasing. Null whenever this part has no faithful "
            "echo to give, as on a described dataset, which has no phrase. Also null when "
            "this leg's entity was bound to a directional role axis "
            "(origin/destination) and no door-supplied role named that axis, since "
            "an echo without the axis would resubmit the request with that entity "
            "reversed. Also null when one of this leg's own inputs does not fit "
            "ParsedPart's own field caps, since a truncated echo would misrepresent "
            "what was actually resolved."
        ),
    )
    entity_refs: list[EntityRefs] = Field(
        default_factory=list,
        description=(
            "the binding of each entity of `restatement`, one per restatement.entities "
            "row, in row order, so a client can tell which node a text such as 'G7' "
            "bound. Kept off `restatement`, which states "
            "the question's words alone. The binding is the one the answer reads: for a candidates part, "
            "the elected reading's; for a part folded into an earlier part's spec, its "
            "own. [] when `restatement` is null or names no entity"
        ),
    )
    operations: list[Operation] = Field(default_factory=list, description=OPERATIONS_DESCRIPTION)
    departures: list[Departure] = Field(
        default_factory=list,
        description=(
            "every way this part's answer differs from what its request asked, "
            "ordered by how much each changes the number: closest_match, "
            "measure_not_applied, answer_unconfirmed, codes_summed, operation_not_applied, breakdown_not_applied, "
            "entity_unavailable, member_unavailable, year_unavailable, modelled_values, "
            "group_read_as_members, whole_total_read, whole_total_unpublished, "
            "direction_discarded, organisation_read_as_source, "
            "direction_inferred, organisation_read_as_party, core_contribution_read, "
            "dataset_defaulted, scope_limited. Search no longer emits organisation_read_as_source "
            "or organisation_read_as_party. [] when the answer is what was asked. A "
            "client that renders its own sentence reads them here; each one's text "
            "also closes the sentence that carries this part (see Departure.text). "
            "A warning on the same part reports run health and stays separate"
        ),
    )

    assumptions: list[Assumption] = Field(
        default_factory=list,
        description=(
            "every value the engine filled that the request did not ask for, in clause "
            "order. Declared defaults come first, in the order of the Spec's "
            "trace.slot_filters, then open roles, then the place scope. A declared "
            "default is a slot the request left open that its code system's or shape's "
            "declared default fixed, named by the bound code's full label. An open role "
            "is a flow role no request word asked for, read across every entity on it "
            "with data. It is either a role the role scope default filled "
            "(resolved.scope on that axis), whatever its member count, served as one "
            "series per member where the shape declares the role, or a role the heading "
            "states with no entity of its own ('from 164 providers', 'owed to all "
            "creditors'), served as the total over its members. A role the identity "
            "binds in entities or lists in open_roles, that one of the part's "
            "operations runs over ('top 5 donors'), or that the request's words asked "
            "every member of ('all donors'), is asked. The place scope is a request "
            "that named no place, read across every place with data. Every door fills "
            "assumptions. A definite part reads them from its Spec, a candidates part "
            "carries the items every list in CandidatesPart.reading_assumptions holds "
            "alike, text included, and no_data and unsupported parts carry []. The "
            "sentence that carries this part closes with them as one "
            "segment='assumption' clause "
            "('Assumed: official development assistance; every provider.'), after its "
            "departures. [] when the answer fills nothing"
        ),
    )

    @field_validator("departures")
    @classmethod
    def _departures_in_precedence_order(cls, value: list[Departure]) -> list[Departure]:
        return departures_in_precedence_order(value)


class _AnsweredPart(_PartBase):
    """Fields of a part that answers with data."""

    search_unfinished: SkipJsonSchema[bool] = Field(
        default=False,
        exclude=True,
        description=(
            "whether a read or a search that might have changed this answer was lost, and may "
            "finish when the question is asked again. Only the engine sets it, "
            "and a dump carries it only under the `ROW_IDENTITY_CONTEXT` serialisation context"
        ),
    )

    @model_serializer(mode="wrap")
    def _serialize(self, handler: SerializerFunctionWrapHandler, info: SerializationInfo):
        # Left unannotated for the reason `PartSource._serialize` gives.
        data = handler(self)
        if self.search_unfinished and info.context and info.context.get(ROW_IDENTITY):
            data["search_unfinished"] = True
        return data


class DefinitePart(_AnsweredPart):
    """One unambiguous answer was resolved for this part."""

    status: Literal["definite"] = Field(description="one answer was resolved")
    spec: Spec = Field(
        description=(
            "the resolved Spec answering this part. Parts whose specs share a spec_id "
            "are one reading of the data, the same series, entities and years. A later "
            "part that folds into an earlier part's spec carries binding_folded. A part "
            "posted with separate: true never folds and keeps its own part, so two "
            "separate parts can carry one spec_id by request. Parts sharing a spec_id can "
            "differ in assumptions, so a client never dedupes parts by spec_id"
        )
    )
    asked: PartAsked | None = Field(
        default=None,
        exclude_if=is_none,
        description=(
            "what the request asked of the answer's measure and window: each measure-axis "
            "value the identity holds, named by the request or elected, and whether the "
            "request named its years, asked for the latest year or named no date. Outside "
            "the identity and its spec_id, so two parts with one spec_id can differ here. "
            "Every definite part the engine builds carries it. On a described dataset "
            "every value reads as named, since its identity binds each"
        ),
    )
    sources: list[PartSource] = Field(
        default_factory=list,
        exclude_if=_is_empty,
        description=(
            "the sources of this answer, minted from it with no model call: one equivalent row "
            "per dataset the code index declares to publish its quantity, in the datasets' "
            "serving order, its own included, then one same_series row per other "
            "publisher of the answer's StatVars that no equivalent row names. Empty where the "
            "answer pins a StatVar or measures no declared "
            "quantity and its Spec lists no other publisher. Left out when empty"
        ),
    )
    excluded_sources: list[str] = Field(
        default_factory=list,
        exclude_if=_is_empty,
        max_length=MAX_EXCLUDED_SOURCES,
        description=(
            "the provenances this part's sources exclude that a declared composite reads "
            "as a component table, sorted. A scope option binding such a composite is "
            "unavailable with source_excluded. "
            "Left out when empty"
        ),
    )


class CandidatesPart(_AnsweredPart):
    """This part's variable was genuinely ambiguous; two or more distinct specs compete."""

    status: Literal["candidates"] = Field(
        description="this part's variable was genuinely ambiguous"
    )
    candidates: CandidateSet = Field(description="2..N competing Specs")
    reading_assumptions: dict[str, list[Assumption]] = Field(
        default_factory=dict,
        description=(
            "each shown reading's own assumptions, keyed by its Spec's spec_id "
            "(candidates.specs[].spec_id). Each list is the one a definite part "
            "answering that Spec for this part's request carries, read with the part's "
            "operations and the axes the request's words asked every member of. The "
            "part's own assumptions are the items every list here holds alike, text "
            "included, so an open role one reading reads, or an item two readings word "
            "differently ('every provider' against 'every creditor'), is stated here "
            "alone. [] for a "
            "reading that assumes nothing"
        ),
    )


class NoDataPart(_PartBase):
    """Nothing could be returned for this part."""

    status: Literal["no_data"] = Field(description="nothing to return")
    no_data: NoData = Field(description="the reason")
    sources: list[PartSource] = Field(
        default_factory=list,
        exclude_if=_is_empty,
        description=(
            "on a no_observations refusal whose elected series is in no_data.flagged_match, "
            "the equivalent rows DefinitePart.sources lists, minted from the flagged "
            "series. Left out when empty"
        ),
    )
    form: SkipJsonSchema[ParsedPart | None] = Field(
        default=None,
        exclude_if=is_none,
        description=(
            "the part's resolution inputs, on a refusal decided before the binder and on a "
            "unit or direction choice, whose names an answer states where `restatement` is "
            "null. Only the engine sets it"
        ),
    )


class Unsupported(StrictModel):
    """The request was valid and fully understood, but not supported.

    Fires for a text-door condition the request grammar or this deployment
    cannot honour: the unit binder recognises but cannot represent a unit
    phrase at all -- PPP terms, per-capita, a percent/share unit, or a scale
    word (million/billion/thousand) -- code unit_request_unsupported, or a
    recognised facet axis this deployment cannot bind (code
    facet_binding_unsupported). A unit phrase the request form COULD
    represent, but that this text failed to parse cleanly (two conflicting
    currencies, price bases, or base years in one ask; an incomplete "base
    year" cue with no year value), is a different outcome entirely: it lands
    no_data with reason unit_not_resolved, never here. Distinct from every
    refusal: the request was never malformed or unresolvable, so this is a
    200, not a problem-details body.
    """

    code: str = Field(description="the reason, a code from the platform registry")
    pointer: str = Field(
        description=(
            "a JSON Pointer into `definition` (not the request body) naming the "
            "binding at fault -- a text-door request has no structured body to "
            "point into"
        )
    )
    detail: str = Field(description="human-readable explanation")
    cause: Cause | None = Field(
        default=None,
        description=(
            "why this refusal fired, present only for code=recipe_not_declared "
            "(the structured door's same-named ProblemDetails extension); "
            "omitted on every other code"
        ),
    )
    definition: dict[str, object] = Field(
        description=(
            "the canonical definition as interpreted -- {schema_version, "
            "identity: {identity_version, shape, slots, entities, facets, "
            "requested_window}} -- without spec_id, since this was never a "
            "resolvable construction"
        )
    )


class UnsupportedPart(_PartBase):
    """This part's variable was valid and understood, but not supported."""

    status: Literal["unsupported"] = Field(description="valid, understood, not supported")
    unsupported: Unsupported = Field(description="the reason and definition")


Part = Annotated[
    DefinitePart | CandidatesPart | NoDataPart | UnsupportedPart,
    Field(discriminator="status"),
]


class Skill(StrictModel):
    """One skill's front matter on the wire, keyed by id in
    Resolution.skills. Mirrors dfo_data_tools.indexes.skills_index.types.SkillFrontMatter's four
    members -- the search API's own wire model, not that dataclass itself,
    so it carries its own field descriptions the way every other response
    model does.
    """

    id: str = Field(description="the skill's stable id; the key this entry is filed under")
    name: str = Field(description="the skill's declared name")
    description: str = Field(description="the skill's declared description")
    content_version: str = Field(
        description=(
            "sha256: over the skill's manifest, SKILL.md then its references in path "
            "order, so any edit to any file in the bundle changes it"
        ),
    )


def _kind_required(schema: dict[str, Any]) -> None:
    """List `kind` as required in a response kind's JSON schema, since every serialised
    response includes its discriminator while the constructor keeps its default."""
    required = schema.setdefault("required", [])
    if "kind" not in required:
        required.append("kind")


class StudioRoute(StrictModel):
    """The engine's decision to send a raw_text question to Studio (`RawTextInput.studio_routing`)."""

    target: Literal["studio"] = Field(default="studio", description="the surface routed to")
    mode: Literal["auto", "offer"] = Field(
        description=(
            "'auto' when the question needs analysis (the response is a declined answer "
            "with reason 'requires_analysis', and the client moves the question to Studio), "
            "'offer' when it may (the run answers as usual and the client offers Studio "
            "beside the answer)"
        )
    )
    probability: float | None = Field(
        ge=0.0,
        le=1.0,
        description=(
            "the router's probability that the question belongs in Studio, present only "
            "when one exists; a route read by the parser service or its fallback, offer or "
            "auto, carries none"
        ),
    )


class _AnswerBase(BaseModel):
    """Fields every resolve response carries, whatever its kind."""

    schema_version: Literal[1] = Field(
        default=SCHEMA_VERSION,
        description="contract schema version; exactly 1 for v1. Required on every response.",
    )
    _validate_schema_version = field_validator("schema_version", mode="before")(
        require_schema_version_int
    )
    query_echo: QueryEcho = Field(description="what the response was understood to be answering")
    diagnostics: Diagnostics = Field(description="run health, warnings, timing, build stamp")
    route: StudioRoute | None = Field(
        default=None,
        description=(
            "where the engine routed the question, present only on a raw_text request that "
            "set `studio_routing` and whose question the router sent to Studio, and on a "
            "parsed request whose `analysis` routes it (`ParsedInput.analysis`)"
        ),
    )


class ScopeSource(GraphRef):
    """A data source a catalogue or declined answer was scoped to: its dcid, its origin
    catalogue label and the kind of node the dcid names."""

    model_config = ConfigDict(extra="forbid", title="AnswerScopeSource")

    label: str = Field(description="plain-language display name, read from the origin catalogue")
    kind: SourceRefKind = Field(
        description=(
            "the kind of node `ref` names, in the Graph API's node kinds: 'source' for "
            "a publishing organisation, 'dataset' for a Dataset, 'provenance' for one "
            "import"
        )
    )


def _no_sources(sources: list[ScopeSource]) -> bool:
    return not sources


class Scope(StrictModel):
    """What a catalogue or declined answer was scoped to. Titled apart from the
    datasets API's own `Scope`, which the composed app's OpenAPI also publishes."""

    model_config = ConfigDict(extra="forbid", title="AnswerScope")

    place: GraphRef | None = Field(
        default=None,
        description=(
            "the country the question named, when the engine confirmed it as a "
            "country; null when the question named no place or named one that is "
            "not a confirmed country"
        ),
    )
    sources: list[ScopeSource] = Field(
        default_factory=list,
        exclude_if=_no_sources,
        description=(
            "the data sources the question named, in query order, each the origin "
            "catalogue's publishing Source, Dataset or provenance its words name: "
            "'Kenya Census' in 'Kenya Census data'. GET /v2/graph/node/detail?id={ref} "
            "serves a Dataset's or provenance's documentation. Absent when the question "
            "named none"
        ),
    )


class Resolution(_AnswerBase):
    """A resolve response that resolved the question into data: one part per
    variable asked, in query order, each a complete outcome carrying its own
    status and payload.

    A single-variable query is one part, so `status` reads that one part's
    status directly. A query in which extraction found no variable is also
    one part, whose `variable_text` is the whole query text.

    `status` below is a computed field that rides in every serialised
    response body without being a settable input, so this class stays a
    plain `BaseModel`, which allows unknown fields. `StrictModel` forbids them,
    which would make `Resolution.model_validate` reject its own `model_dump()`
    output, breaking every round-trip a client or this codebase does on a
    fetched response body. A posted `status` is ignored and recomputed.

    Usage::

        resp = RESOLVE_RESPONSE_ADAPTER.validate_python(obj)
        if resp.kind == "resolution":
            resp.status          # "definite" | "candidates" | "no_data" | "unsupported" | "mixed"
            resp.parts[0].status  # this part's own status
    """

    model_config = ConfigDict(json_schema_extra=_kind_required)

    kind: Literal["resolution"] = Field(
        default="resolution",
        description="discriminator for a response that resolved the question into data",
    )
    parts: Annotated[list[Part], Field(min_length=1)] = Field(
        description="one entry per variable asked, in query order"
    )
    rendered_sentence: str | None = Field(
        default=None,
        description=(
            "the envelope-level confirmation sentence describing the whole query, "
            "composed across every part's own sentence in query order. When every "
            "contributing part is definite, their headings join into one sentence. A "
            "qualifier axis (where, when, or source, each a wire value of axis, "
            "plus origin, identified by role=='origin' instead since SentenceAxis "
            "has no 'origin' member) whose bound value agrees across every "
            "contributing part is stated once after the joined phrases, a possessive "
            "lead every part shares opens the sentence once, and the byline follows "
            "once. A qualifier that differs stays inline in each part's own phrase. "
            "The response falls back to one sentence per part, each part's own text "
            "left exactly as that part rendered it, when a part is still resolving, "
            "when the parts' bylines differ, or when a differing qualifier's "
            "connective opens with a comma (a period range). A part still resolving "
            "contributes up to three tokens of its own: an optional prefix text "
            "token, its own variable_text as an editable slot, and a text token "
            "stating the outcome. A lone part that is not definite composes to "
            "exactly that part's own sentence. After the headings and bylines, each "
            "part's departures follow in part order as segment='departure' tokens "
            "carrying that part's part_index. This is the one sentence that writes "
            "out a definite part's departures. The parts' assumptions close the "
            "sentence as segment='assumption' tokens. A joined sentence takes one "
            "clause, each item carrying the part_index of its part and an item two "
            "parts share carrying none. A sentence written part by part takes each "
            "part's own clause after its departures. There, a part whose sentence and "
            "clause both repeat an earlier part's is stated once with it, that sentence "
            "and clause carrying no part_index, followed by each part's own departures, "
            "and a part whose clause differs keeps its own sentence. On a mixed "
            "resolution with at least one definite part, the sentence opens "
            "'Answered N of M parts.', where N counts the definite parts, folded ones "
            "included, and M is len(parts)."
        ),
    )
    sentence_plan: list[SentenceToken] | None = Field(
        default=None,
        description=(
            "the ordered token form of rendered_sentence, present under the same "
            "condition; null or omitted otherwise. Composed the same way "
            "rendered_sentence is, from every part's own sentence_plan -- see "
            "SentenceToken.part_index for how a client recovers which parts[i] each "
            "variable phrase and attached qualifier belongs to, and which tokens are "
            "shared skeleton (an inter-phrase connective, a hoisted shared qualifier, "
            "the terminal '.', or the shared ' ' the per-part fallback puts between "
            "two sentences) rather than any "
            "one part's own. On a mixed resolution with at least one definite part, the "
            "plan opens with two segment='coverage' tokens carrying no part_index, "
            "'Answered N of M parts.' and ' '. A mixed resolution with no definite "
            "part has no opener."
        ),
    )
    skills: dict[str, Skill] | None = Field(
        default=None,
        description=(
            "every skill named by any Spec.resolved.skills across this response's "
            "parts, keyed by id -- each id any Spec carries is a key here, and each "
            "key's front matter is carried once regardless of how many Specs name "
            "it. Present under response_options.include_skills; null when the "
            "option is off, {} when it is on and no Spec matched anything."
        ),
    )

    @computed_field(  # type: ignore[prop-decorator]
        description=(
            "the parts' shared status when every part agrees, or 'mixed' when two or "
            "more parts differ; derived from parts, never independently settable"
        )
    )
    @property
    def status(self) -> Literal[StatusLiteral, "mixed"]:
        statuses = {part.status for part in self.parts}
        return next(iter(statuses)) if len(statuses) == 1 else "mixed"


class CatalogueAnswer(_AnswerBase):
    """A resolve response to a question that asks what DFO holds and names
    neither an indicator nor a subject, such as "what data do you have?". It
    carries the country the question named, when the resolver confirms one."""

    model_config = ConfigDict(extra="forbid", json_schema_extra=_kind_required)

    kind: Literal["catalogue"] = Field(
        default="catalogue",
        description="discriminator for a response to a question about what DFO holds",
    )
    scope: Scope = Field(description="the place the question named, when it named a country")


class DeclinedAnswer(_AnswerBase):
    """A resolve response to a question search does not answer."""

    model_config = ConfigDict(extra="forbid", json_schema_extra=_kind_required)

    kind: Literal["declined"] = Field(
        default="declined",
        description="discriminator for a response to a question search does not answer",
    )
    reason: DeclinedReason = Field(
        description=(
            "why search declined: 'out_of_scope' when no part of the question "
            "asks for a published statistic about a place, a population or a "
            "financial flow; 'requires_analysis' when the subject is in scope but "
            "the question asks for an argument and names no data to show"
        )
    )
    scope: Scope = Field(description="the place the question named, when it named a country")


ResolveResponse = Annotated[
    Resolution | CatalogueAnswer | DeclinedAnswer,
    Field(discriminator="kind"),
]
"""One resolve response, discriminated on `kind`: a `Resolution` carries parts
and a computed `status`; a `CatalogueAnswer` and a `DeclinedAnswer` carry a
scope and no parts."""

RESOLVE_RESPONSE_ADAPTER: TypeAdapter[ResolveResponse] = TypeAdapter(ResolveResponse)
"""Validates and serialises a `ResolveResponse` and publishes its JSON schema."""
