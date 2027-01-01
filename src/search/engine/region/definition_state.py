"""Per-call state for the definition-read phases, a leaf module so they do not import the driver."""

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
from dfo_apis.search.models.spec.coverage import (
    Coverage,
    Headline,
)
from dfo_apis.search.models.spec.options import (
    SlotOptions,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.entity import (
    Entity,
)
from dfo_apis.search.models.terms.grammar import (
    Slot,
)
from dfo_apis.search.reading.words.dates import DateRequest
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
from search.engine.region.definition_request import DefinitionPayload
from search.engine.region.place_context import PlaceContext
from search.engine.region.result import FacetAxisFilter
from search.engine.spec_build import RoleAxisFactInput

if TYPE_CHECKING:
    # TYPE_CHECKING avoids a runtime import cycle.
    from dfo_apis.search.families.series.member_facts import MemberFacts
    from dfo_apis.search.scope.composite import CompositeMint
    from dfo_apis.stores.specs.definition_plan import DefinitionPlan
    from search.engine.region.option_coverage import RoleServedFilter
    from search.engine.region.related_read import PendingRelated
    from search.engine.region.requirements import Judgement
    from search.engine.region.state import Requirement


@dataclasses.dataclass(slots=True, kw_only=True)
class _DefinitionState:
    identity_version: IdentityVersion
    inp: DefinitionPayload
    graph: EngineGraphClient
    sdmx: EngineSdmxClient
    deadline: float | None
    include_option_coverage: bool
    include_observations: bool
    materialise_graph: GraphReader | None
    materialise_sdmx: MaterialiseSdmxClient | None
    rate_cache: RateTableCache | None = None
    coverage: CoverageSnapshot
    # None when the Spec answers its identity itself.
    composite: CompositeMint | None = None
    # None reads the years the read plan elected under.
    preview_years: frozenset[int] | None = None
    # Its datasets limit the provenance axis of `facet_filter`. None for a spec1 read.
    definition_plan: DefinitionPlan | None = None

    stat_var_dcids: list[str] = dataclasses.field(default_factory=list)
    # Disjoint from the posted bindings.
    measure_elected_properties: frozenset[str] = frozenset()
    entity_dcid: str | None = None
    confirmed_arcs: dict[str, dict] = dataclasses.field(default_factory=dict)
    # The cast marks a phase-dependent value.
    ft: FiveTuple = dataclasses.field(default=cast(FiveTuple, None))
    # Keeps dangling dcids that `read_five_tuple` omits from public identity.
    family_measurement_qualifiers: frozenset[str | None] = frozenset()
    # A display slug. Shape identity uses the regenerated structure.
    regenerated_shape_id: str = ""
    # None when the members span families or the graph walk decides them.
    index_family: IndexFamily | None = None
    union_constraints: dict[str, set[str]] = dataclasses.field(default_factory=dict)
    # What/how properties a member asserts outside the requested values, keyed to those requested
    # values.
    edits: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    # What/how properties posted unbound. Election-forced properties stay out, since the identity
    # leaves them open.
    widened_props: set[str] = dataclasses.field(default_factory=set)
    posted_bound_values: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    # A stored definition's slot values that no member includes and the graph does not name. The
    # answer leaves them out.
    unread_values: dict[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    # Requirements on posted values the answer cannot apply. The resubmit refuses on each unmet one.
    # One from an unedited posted do not set that no survivor includes is not judged, and departs.
    requirements: tuple[Requirement, ...] = ()
    # None until the resubmit's answer is judged.
    judgement: Judgement | None = None
    resolved_stat_var_dcids: list[str] = dataclasses.field(default_factory=list)
    # From `_phase_build_shape` on, includes every member of the family the mint resolves.
    resolved_arcs: dict[str, dict] = dataclasses.field(default_factory=dict)
    # Shared so each distinct member query walks once. None without a materialise graph client.
    role_class_walks: RoleClassWalks | None = None
    warnings: list[Warning] = dataclasses.field(default_factory=list)
    rep_sv: str = ""
    shape_draft: ShapeDraft = dataclasses.field(default=cast(ShapeDraft, None))
    # Read from identity.entities.
    standard_where_dcids: list[str] = dataclasses.field(default_factory=list)
    origin_dcids: list[str] = dataclasses.field(default_factory=list)
    # Keeps roles the resolved shape cannot host, for validation.
    identity_entities: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    # A wire-only view of the identity's what/how slots.
    posted_slots: list[Slot] = dataclasses.field(default_factory=list)
    # The cast marks a phase-dependent value.
    place: PlaceContext = dataclasses.field(default=cast(PlaceContext, None))
    # None when the shape binds a place.
    default_presence: ConsultedPresence | None = None
    bindings: list[SlotBindingDraft] = dataclasses.field(default_factory=list)
    date_request: DateRequest | None = None
    # Whether the index or the mint's walk settled the family, so this resubmit elects among it as
    # the first answer does.
    family_settled: bool = False
    # None when no walk settled the members.
    walked: WalkedMembers | None = None
    mat_result: Materialised | NoDataDraft | MaterialisedCandidates | UnsupportedDraft | None = None
    timing: dict[str, int] = dataclasses.field(default_factory=dict)
    source_dcids: list[str] = dataclasses.field(default_factory=list)
    facet_filter: Mapping[str, FacetAxisFilter] | None = None
    # It keeps the graph client and not this state, which would otherwise refer to itself.
    opposite_labels: Callable[[Sequence[str]], Sequence[str]] | None = None
    # Coverage, headline and preview read plan under `facet_filter` and the elected units.
    narrowed_coverage: Coverage = dataclasses.field(default=cast(Coverage, None))
    narrowed_headline: Headline | None = None
    narrowed_plan: ReadPlan | None = None
    # The coverage and headline above already leave out the rows the conversion omits.
    unit_coverage: UnitCoverage = dataclasses.field(default_factory=UnitCoverage)
    # None when the unit gate is never reached.
    unit_gate_plan: ReadPlan | None = None
    # Per stat_var. Non-None only when `elected_unit` is.
    elected_units: Mapping[str, frozenset[str]] | None = None
    # Kept apart from `warnings` until the definite return stamps them with spec.spec_id.
    ground_warnings: list[Warning] = dataclasses.field(default_factory=list)
    # A part keeps a departure fact while it keeps the warning.
    departure_facts: dict[WarningKey, DepartureFact] = dataclasses.field(default_factory=dict)
    entities: list[Entity] = dataclasses.field(default_factory=list)
    obs_entities: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    # Kept apart from `warnings` so refusals order it after the ground warnings, as a fresh request
    # does.
    obs_entities_warning: Warning | None = None
    # Discovered-scope members are left out.
    probe_role_entities: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    flat_probe_entities: list[str] = dataclasses.field(default_factory=list)
    slot_options: list[SlotOptions] = dataclasses.field(default_factory=list)
    # No empty Spec exists to default to, and every reader runs after build_spec.
    spec: Spec = dataclasses.field(default=cast(Spec, None))
    measure_partition: MeasurePartition | None = None
    measure_siblings: tuple[MeasurePartition, ...] = ()
    # `_read_by_phases` waits for it on every exit. None when the answer does not qualify.
    related_read: PendingRelated | None = None
    open_axis_facts: tuple[OpenAxisFact, ...] = ()
    option_axis_facts: tuple[OptionServedFact, ...] = ()
    served_filter: RoleServedFilter | None = None
    served_members: tuple[MemberFacts, ...] = ()
    role_axis_facts: tuple[RoleAxisFactInput, ...] = ()
    # Per stat_var selection for a bound request-form unit. It steers the preview onto the facets
    # already confirmed convertible. None without a unit request or with empty role bindings.
    elected_unit: Mapping[str, tuple[Mapping[str, FacetSelection], ...]] | None = None

    def depart(self, warning: Warning, fact: DepartureFact) -> Warning:
        self.departure_facts[warning_key(warning)] = fact
        return warning

    def refusal_warnings(self) -> tuple[Warning, ...]:
        """A refusal has no Spec, so ground warnings stay unstamped and precede the
        observation-entities one.
        """
        return (
            *self.warnings,
            *self.ground_warnings,
            *((self.obs_entities_warning,) if self.obs_entities_warning is not None else ()),
        )

    def definite_warnings(self, spec_id: str) -> tuple[Warning, ...]:
        return (
            *self.warnings,
            *((self.obs_entities_warning,) if self.obs_entities_warning is not None else ()),
            *(w.model_copy(update={"spec_id": spec_id}) for w in self.ground_warnings),
        )
