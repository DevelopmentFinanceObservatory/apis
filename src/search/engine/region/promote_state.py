"""Per-call state for the standard-promote phase sequence.

Phase modules import this leaf module to avoid importing the sequence driver."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, cast

from dfo_apis.search.families.places.place import ConsultedPresence
from dfo_apis.search.families.series.facts import FiveTuple
from dfo_apis.search.families.shape import ShapeDraft
from dfo_apis.search.families.values.bound_values import (
    RoleClassWalks,
)
from dfo_apis.search.families.values.measure_election import (
    OptionServedFact,
)
from dfo_apis.search.families.values.measure_families import (
    MeasurePartition,
    OpenAxisFact,
)
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.families.values.walked_members import (
    WalkedMembers,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.request import (
    ResubmitIdentityPayload,
)
from dfo_apis.search.models.spec.coverage import (
    Coverage,
    Headline,
)
from dfo_apis.search.models.spec.observations import (
    SpecObservations,
)
from dfo_apis.search.models.spec.options import (
    EntityOptions,
    SlotOptions,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.entity import (
    Entity,
)
from dfo_apis.search.models.terms.grammar import (
    ProvenanceRef,
    Shape,
    Slot,
)
from dfo_apis.search.models.terms.statvar import (
    StatVar,
)
from dfo_apis.search.models.terms.vocab import (
    FacetBasis,
)
from dfo_apis.search.reading.words.dates import DateRequest
from dfo_apis.search.reading.words.unit_text import RequestBasis
from dfo_apis.search.render.facts.departure_fact import DepartureFact
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.clients.sdmx import EngineSdmxClient
from dfo_apis.search.retrieval.materialise.results import (
    Materialised,
    MaterialisedCandidates,
    NoDataDraft,
    UnsupportedDraft,
)
from dfo_apis.search.retrieval.plans.plan_kinds import ReadPlan
from dfo_apis.search.retrieval.units.departures import WarningKey, warning_key
from dfo_apis.stores.specs.issued import IdentityVersion
from dfo_data_tools.datacommons.sdmx.client import SdmxClient as MaterialiseSdmxClient
from dfo_data_tools.indexes.code_index.model.five_tuples import IndexFamily
from dfo_data_tools.indexes.series_coverage.shared import CoverageSnapshot
from dfo_data_tools.materialise.facets.selection import FacetSelection
from dfo_data_tools.materialise.rates.rate_tables import RateTableCache
from dfo_data_tools.materialise.reads.graph import GraphReader
from search.engine.region.convertibility import UnitCoverage
from search.engine.region.place_context import PlaceContext
from search.engine.region.result import FacetAxisFilter
from search.engine.spec_build import RoleAxisFactInput

if TYPE_CHECKING:
    # TYPE_CHECKING avoids the runtime cycle through options.population and resubmit_promote.
    from dfo_apis.search.families.series.member_facts import MemberFacts
    from dfo_apis.search.scope.composite import CompositeMint
    from dfo_apis.stores.specs.definition_plan import DefinitionPlan
    from search.engine.options.population_memo import OptionsPopulationMemo
    from search.engine.region.option_coverage import RoleServedFilter

    # region.place_options sits downstream of the exact same cycle (see
    # region/resubmit_promote.py's _relaunch_place_options closure for
    # the full chain), so PlaceOptionsPool is deferred here for the same
    # reason.
    from search.engine.region.place_options import PlaceOptionsPool
    from search.engine.region.related_read import PendingRelated
    from search.engine.region.requirements import Judgement
    from search.engine.region.state import Requirement


@dataclasses.dataclass(slots=True, kw_only=True)
class _PromoteState:
    """Request context is fixed at construction. Later fields store phase outputs."""

    # --- (a) request context -------------------------------------------------
    identity_version: IdentityVersion
    inp: ResubmitIdentityPayload
    graph: EngineGraphClient
    sdmx: EngineSdmxClient
    deadline: float | None
    include_option_coverage: bool
    stream_slot_options: bool
    include_observations: bool
    stream_observations: bool
    materialise_graph: GraphReader | None
    materialise_sdmx: MaterialiseSdmxClient | None
    rate_cache: RateTableCache | None = None
    population_memo: OptionsPopulationMemo | None = None
    place_options_pool: PlaceOptionsPool | None = None
    # Shared coverage snapshot for materialise, unit decisions, and observations; required.
    coverage: CoverageSnapshot
    # The composite the Spec is minted as (`ResubmitIdentityPayload.composite`), None when it
    # answers its identity.
    composite: CompositeMint | None = None
    # The years the preview reads rows in (`fetch._build_observations`), None for the years
    # its read plan elected under. A composite's component read sets the years it serves.
    preview_years: frozenset[int] | None = None

    # --- (b) evolving state ----------------------------------------------------
    # Initial display text. The shape phase assigns the verified slug.
    variable_text: str = ""
    # The members the identity elects (`promote_reread._elected_members`).
    stat_var_dcids: list[str] = dataclasses.field(default_factory=list)
    # Constraint properties forced by a named-family election. Empty for any other election
    # and disjoint from the posted bindings.
    measure_elected_properties: frozenset[str] = frozenset()
    # The posted identity's scalar observationAbout anchor dcid (the first confirmed ref).
    entity_dcid: str | None = None
    # Re-read arcs for every elected SV, keyed by dcid.
    confirmed_arcs: dict[str, dict] = dataclasses.field(default_factory=dict)
    # Shared five-tuple, set after arc confirmation; the cast marks its phase-dependent value.
    ft: FiveTuple = dataclasses.field(default=cast(FiveTuple, None))
    # Exact qualifier values seen on the elected family's graph arcs. This
    # retains dangling dcids that read_five_tuple omits from public identity.
    family_measurement_qualifiers: frozenset[str | None] = frozenset()
    # Display slug from the shared five-tuple. Shape identity uses the regenerated structure.
    regenerated_shape_id: str = ""
    # The index family that decides every elected member's membership, or None when the
    # members span families or the graph walk decides them.
    index_family: IndexFamily | None = None
    # Union of every elected SV's constraint map, keyed by property to the
    # set of values asserted across the whole elected set.
    union_constraints: dict[str, set[str]] = dataclasses.field(default_factory=dict)
    # What/how properties some elected member asserts outside the requested values, keyed to
    # the requested values.
    edits: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    # Client-controlled what/how properties posted unbound, tracked as widenings. Election-
    # forced properties stay out; the identity leaves them open, with arcs supplying their
    # elected binding.
    widened_props: set[str] = dataclasses.field(default_factory=set)
    # Every posted-bound what/how property, keyed to its requested values,
    # regardless of whether it turned out to be an edit.
    posted_bound_values: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    # The values of a stored definition's slots that no member includes and the graph does not
    # name, by property. The answer leaves them out (`promote_ground.minted_answer`).
    unread_values: dict[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    # A code requirement (`region.state.Requirement`) on each set of posted values the
    # answer cannot apply: those unbinding removed (`unrealisable.unbind_posted`), the
    # values of an edited posted do not set any elected member includes, and a single edited value no
    # elected member includes (`promote_bindings._phase_build_bindings`). The resubmit
    # refuses on each it leaves unmet (`requirements.settle_posted`). A value of an unedited
    # posted do not set any survivor includes is a requirement no answer is judged on, which departs
    # (`unrealisable.disclose_posted_values`).
    requirements: tuple[Requirement, ...] = ()
    # The judgement of the resubmit's answer (`requirements.settle_posted`), `None` until
    # it is judged. The resubmit emits the departures it leaves at its exit
    # (`requirements.with_requirement_departures`).
    judgement: Judgement | None = None
    # Final `StatVar` set served by this resubmit after any narrowing.
    resolved_stat_var_dcids: list[str] = dataclasses.field(default_factory=list)
    # resolved_stat_var_dcids' confirmed arcs, and from _phase_build_shape on those of
    # every member of the family the mint resolves.
    resolved_arcs: dict[str, dict] = dataclasses.field(default_factory=dict)
    # The mint's member walks for this request, in their resubmit mode, shared by the member
    # election and the shape's role-class election so each distinct query walks once. None
    # without a materialise graph client.
    role_class_walks: RoleClassWalks | None = None
    # Warning list shared with every phase.
    warnings: list[Warning] = dataclasses.field(default_factory=list)
    # First resolved member, anchoring standard_bindings_from_arcs.
    rep_sv: str = ""
    # Resolved-member arcs used by shape reconstruction.
    sv_arc_facts: dict[str, dict] = dataclasses.field(default_factory=dict)
    # Reconstructed from the shared five-tuple and resolved members' arcs.
    shape_draft: ShapeDraft = dataclasses.field(default=cast(ShapeDraft, None))
    # Posted where-set members (destination or observationAbout), read from identity.entities.
    # Counts above the place bound raise in _phase_validate. Accepted values stay intact.
    standard_where_dcids: list[str] = dataclasses.field(default_factory=list)
    # Posted origin refs from identity.entities, normalised by its schema.
    origin_dcids: list[str] = dataclasses.field(default_factory=list)
    # Full posted entity map, retaining roles the resolved shape cannot host for validation.
    identity_entities: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    # Identity's what/how slots adapted once from the elected members' confirmed arcs.
    # Every later phase uses this wire-only view for existing slot helpers.
    posted_slots: list[Slot] = dataclasses.field(default_factory=list)
    # The shape's place context from _phase_where_places: its role entities, wire roles, probe
    # places and any default scope. _phase_materialise settles it on a discovered scope or on
    # the default scope of the statistical variables the answer serves. The cast marks its
    # phase-dependent value.
    place: PlaceContext = dataclasses.field(default=cast(PlaceContext, None))
    # The presence read a default scope comes from. None when the shape binds a place.
    default_presence: ConsultedPresence | None = None
    # where + arc-derived constraint bindings for this resubmit's answer.
    bindings: list[SlotBindingDraft] = dataclasses.field(default_factory=list)
    # Resolved from identity.requested_window. Re-resolves "latest" to the
    # current latest year.
    date_request: DateRequest | None = None
    # Whether the index or the mint's walk settled the family the shape contains, so this
    # resubmit elects among it as the first answer does (`_phase_build_shape`).
    family_settled: bool = False
    # What the mint states of the members the walk settled for this resubmit's identity,
    # `None` when no walk settled them (`MembershipResolution.walked`).
    walked: WalkedMembers | None = None
    # The standard resolver's materialise() outcome for this resubmit.
    mat_result: Materialised | NoDataDraft | MaterialisedCandidates | UnsupportedDraft | None = None
    # Shared timing dict populated by every timed step.
    timing: dict[str, int] = dataclasses.field(default_factory=dict)
    # The posted source-axis constraint's ref dcid(s) (slot or facets.provenance).
    source_dcids: list[str] = dataclasses.field(default_factory=list)
    # The definition plan of the posted definition (`resubmit_request.payload_definition_plan`),
    # whose datasets limit `facet_filter`'s provenance axis. None for a spec1 read.
    definition_plan: DefinitionPlan | None = None
    # _build_observations' facet_filter, built from source_dcids, identity.facets and
    # definition_plan.
    facet_filter: Mapping[str, FacetAxisFilter] | None = None
    # The memoised opposite-role label lookup the materialised warnings were built with
    # (`grounding.memoised_labels`). Grounding restates them through it. It holds the graph
    # client and not this state, which would otherwise refer to itself.
    opposite_labels: Callable[[Sequence[str]], Sequence[str]] | None = None
    # Coverage, the headline and the preview read plan under `facet_filter` and the elected
    # units (`region.facets.filter_answer`). The plan also names the sources, dates each
    # `StatVar` and lists the scope members.
    narrowed_coverage: Coverage = dataclasses.field(default=cast(Coverage, None))
    narrowed_headline: Headline | None = None
    narrowed_plan: ReadPlan | None = None
    # What the elected conversion does to the rows the narrowed plan serves
    # (`convertibility.convertible_answer`): the plan, coverage and headline above already
    # leave out the rows it omits, and the bound-unit gate reports its refusal or warning.
    unit_coverage: UnitCoverage = dataclasses.field(default_factory=UnitCoverage)
    # The plan the bound-unit gate reads (`convertibility.unit_gate`): the filtered plan, less
    # what a `latest` read omits before it takes each `StatVar`'s latest period, until the
    # conversion narrows the answer's plan. None when the gate is never reached.
    unit_gate_plan: ReadPlan | None = None
    # The unit refs a bound unit request's convertibility decision elected,
    # per stat_var (region/convertibility.py's elected_unit_refs).
    # Non-None only when state.elected_unit is itself non-None. Read by
    # _phase_ground_build's facet-narrowing step and by its final
    # facet_refusal gates.
    elected_units: Mapping[str, frozenset[str]] | None = None
    # Grounded Slot objects from _ground_answer's unpack, later rebound by
    # bind_when_slot and _rebind_source_slot.
    slots: list[Slot] = dataclasses.field(default_factory=list)
    # The resolved data-source refs from the same _ground_answer unpack.
    source_refs: list[ProvenanceRef] = dataclasses.field(default_factory=list)
    # The same unpack's label batch, which `facets.answer_facets` reads.
    labels: dict[str, str] = dataclasses.field(default_factory=dict)
    # _ground_answer's warnings, kept separate from `warnings` until the
    # definite return stamps them with spec.spec_id.
    ground_warnings: list[Warning] = dataclasses.field(default_factory=list)
    # The departure facts raised beside warnings this resubmit made (`depart`), each under
    # its warning's key. The resolved region contains them (`resubmit_promote`), and a part
    # keeps one while it keeps the warning.
    departure_facts: dict[WarningKey, DepartureFact] = dataclasses.field(default_factory=dict)
    # Property dcids among `slots`' constraint slots that no resolved
    # `StatVar` asserts, recomputed from resolved_arcs.
    inapplicable_slots: list[str] = dataclasses.field(default_factory=list)
    # Same arc-based source as inapplicable_slots, reporting the
    # present-but-unresolved state directly.
    unresolved_slots: list[str] = dataclasses.field(default_factory=list)
    # The grounded Shape model built from shape_draft and _ground_answer's
    # grounded five-tuple/slot refs. Same not-yet-run placeholder rationale
    # as ft above.
    shape_model: Shape = dataclasses.field(default=cast(Shape, None))
    # The grounded `StatVar` objects built from sv_refs and resolved_arcs.
    stat_vars: list[StatVar] = dataclasses.field(default_factory=list)
    # Entity objects assembled from _ground_answer's grounded entity data.
    entities: list[Entity] = dataclasses.field(default_factory=list)
    # The role -> entity-dcid-list map to probe for observation points.
    obs_entities: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    # The warning for an unplaced observation role, derived after grounding. Kept apart from
    # `warnings` so refusals order it after the ground warnings, as a fresh request does.
    obs_entities_warning: Warning | None = None
    # The role -> entity-dcid-list map coverage probes read (facet_options), with
    # discovered-scope members left out.
    probe_role_entities: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    # probe_role_entities flattened to the single entity list facet_refusal/
    # slot_options coverage expect.
    flat_probe_entities: list[str] = dataclasses.field(default_factory=list)
    # Baseline slot options from grounding, enriched after a definite Spec is confirmed.
    slot_options: list[SlotOptions] = dataclasses.field(default_factory=list)
    # The assembled Spec for this resubmit's answer. No empty Spec exists to
    # default to, and every reader runs after build_spec. Same not-yet-run
    # placeholder rationale as ft above.
    spec: Spec = dataclasses.field(default=cast(Spec, None))
    # Served members' measure partition and siblings, retained for RegionResult and merges.
    measure_partition: MeasurePartition | None = None
    measure_siblings: tuple[MeasurePartition, ...] = ()
    # The related-measures reads started as grounding starts (`related_read`), which
    # finalisation joins and `_resolve_standard_promote` waits for on every exit. None when the
    # answer does not qualify.
    related_read: PendingRelated | None = None
    # Open constraint axes and served-member values, published on RegionResult.
    open_axis_facts: tuple[OpenAxisFact, ...] = ()
    # What `slot_options` was counted from, published on RegionResult for merges.
    option_axis_facts: tuple[OptionServedFact, ...] = ()
    # The served test and served members, published on RegionResult for merges.
    served_filter: RoleServedFilter | None = None
    served_members: tuple[MemberFacts, ...] = ()
    # Open role axes feed both Spec and entity-option construction from one derivation.
    role_axis_facts: tuple[RoleAxisFactInput, ...] = ()
    # Facet axes bound_facet_axes(slots, identity.facets) confirms as bound.
    bound_facet_axes: dict[str, FacetBasis] = dataclasses.field(default_factory=dict)
    # The IdentityUnitRequest basis derived from identity.facets, when a unit
    # request is bound.
    unit_request_basis: dict[str, RequestBasis] | None = None
    # decide_spec_unit's per-stat_var selection map for a bound
    # request-form unit (region/convertibility.py), kept so _phase_finalize
    # can pass it straight to the answer's PreviewRead
    # as `elected=`, steering the preview onto the same facet(s)
    # _phase_ground_build already confirmed convertible. None when no unit
    # request was bound, or role bindings were empty during grounding.
    elected_unit: Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | None = None
    # The eagerly-fetched observations preview, when stream_observations,
    # include_observations, or a bound facet filter with a resolved window
    # requires one.
    fetched_obs: SpecObservations | None = None
    # Raw entity options used by the slot-options relaunch. Populated during finalisation.
    entity_options_raw: list[EntityOptions] | None = None

    def depart(self, warning: Warning, fact: DepartureFact) -> Warning:
        """Record `fact` as the departure `warning` discloses, and return `warning` for the
        caller to place among its warnings."""
        self.departure_facts[warning_key(warning)] = fact
        return warning

    def refusal_warnings(self) -> tuple[Warning, ...]:
        """The warnings a refusal includes, as a fresh request's refusal includes them for the
        same evidence: a refusal has no Spec, so ground warnings stay unstamped, and they
        precede the observation-entities warning."""
        return (
            *self.warnings,
            *self.ground_warnings,
            *((self.obs_entities_warning,) if self.obs_entities_warning is not None else ()),
        )

    def definite_warnings(self, spec_id: str) -> tuple[Warning, ...]:
        """The warnings that precede finalisation of a definite answer, with ground warnings
        stamped with `spec_id`."""
        return (
            *self.warnings,
            *((self.obs_entities_warning,) if self.obs_entities_warning is not None else ()),
            *(w.model_copy(update={"spec_id": spec_id}) for w in self.ground_warnings),
        )
