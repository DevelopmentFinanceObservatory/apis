"""Ground answer data and build nearest-real suggestions.

This module depends on leaf helpers and sits below events and option coverage. It also builds
warnings for open role axes.
"""

from __future__ import annotations

import dataclasses
import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Final

from dfo_apis.search.families.series.facts import read_slot_taxonomy
from dfo_apis.search.families.series.member_facts import ArcsMemberFacts, MemberFacts
from dfo_apis.search.families.shape import (
    ShapeDraft,
    SlotKeyDraft,
)
from dfo_apis.search.families.values.bound_values import (
    five_tuple_member_facts,
    shape_population_arcs,
)
from dfo_apis.search.families.values.measure_election import (
    identity_query,
    shape_query,
)
from dfo_apis.search.families.values.measure_families import (
    index_carries_shape,
)
from dfo_apis.search.families.values.slot_drafts import SlotBindingDraft
from dfo_apis.search.families.values.walked_members import (
    WalkedMembers,
)
from dfo_apis.search.models.parts.envelope import (
    Warning,
)
from dfo_apis.search.models.parts.warning_codes import (
    ENTITY_LABEL_UNRESOLVED,
    MEMBERSHIP_UNVERIFIED,
    ROLE_DECLARATION_UNVERIFIED,
    ROLE_SCOPE_DEFAULTED,
)
from dfo_apis.search.models.spec.options import (
    SlotOption,
    SlotOptions,
)
from dfo_apis.search.models.spec.spec import (
    Spec,
)
from dfo_apis.search.models.terms.entity import (
    Entity,
    EntityRoleDirectional,
    EntityRoleSubject,
)
from dfo_apis.search.models.terms.grammar import (
    GraphRef,
    ProvenanceRef,
    RequestedWindow,
    SlotValue,
    TimeWindow,
)
from dfo_apis.search.models.terms.identity import (
    IdentityUnitRequest,
)
from dfo_apis.search.models.terms.vocab import (
    Confidence,
    EntityRoleKey,
)
from dfo_apis.search.reading.model_reads.extracted import DateRequest
from dfo_apis.search.render.observations import provenance_refs
from dfo_apis.search.render.parts.role_scope_warning import (
    NO_ROLE_NAMES,
    AxisRoleNames,
    role_scope_defaulted_base,
    role_scope_defaulted_message,
)
from dfo_apis.search.resolve.facets.filters import answer_facet_dcids, cited_facets
from dfo_apis.search.resolve.places.decisions import detect_set_ref
from dfo_apis.search.resolve.records.refs import (
    _ref_or_miss,
    _refs_present,
    _where_slot_refs,
    provenance_labels,
)
from dfo_apis.search.resolve.records.spec.spec_parts import (
    build_slot,
    inapplicable_property_dcid,
    pair_slot_drafts,
)
from dfo_apis.search.retrieval.clients.graph import EngineGraphClient
from dfo_apis.search.retrieval.plans.coverage import citable_source_ids
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import (
    EngineInputError,
    GroundingMiss,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.model.types import ANY_AXIS, LevelOption
from dfo_data_tools.indexes.code_index.views.members import offers_slot
from dfo_data_tools.indexes.code_index.views.party_kinds import PartySplit, party_split
from dfo_data_tools.platform.runtime.executor import submit_with_context
from dfo_data_tools.platform.vocabulary.declared_roles import roles_by_axis
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
    role_key_axis,
)

if TYPE_CHECKING:
    from dfo_apis.search.retrieval.materialise.results import Materialised
    from dfo_apis.search.retrieval.materialise.role_scope import DiscoveredScope
    from dfo_apis.search.retrieval.plans.plan_kinds import ReadPlan

logger = logging.getLogger(__name__)

# A request runs at most `SEARCH_MAX_VARIABLE_CONCURRENCY` (8) parts at once, and each part
# has one worker for its label read, so 16 workers serve two requests at full fan-out.
_LABEL_WORKERS: Final[int] = 16
_LABEL_POOL: Final = ThreadPoolExecutor(
    max_workers=_LABEL_WORKERS, thread_name_prefix="grounding-labels"
)
"""Threads that run, process-wide, an answer's label reads beside its entity types read
(`_ground_answer_lookup`). A label read still queued when the types read returns is
cancelled and made on the calling thread, so a busy pool costs no more than the reads made
one after the other. The offline engine tests replace it with one that runs each read as it
is submitted (`tests/apis/search/conftest.py`)."""

type EntityRoleBindings = list[tuple[str, EntityRoleKey]]
type EntityRoles = Mapping[str, EntityRoleKey] | EntityRoleBindings


def role_bindings(roles: EntityRoles) -> EntityRoleBindings:
    """Preserve every (dcid, role) pair while accepting legacy maps at seams."""
    if isinstance(roles, Mapping):
        return list(roles.items())
    return roles


# Keep the tuple arity fixed so `ty` checks every unpack against all eleven fields.
GroundedAnswer = tuple[
    dict[str, GraphRef],  # five_tuple_refs
    dict[str, GraphRef],  # role_refs
    list,  # slots (list[Slot])
    list,  # slot_key_models (list[SlotKey])
    list[GraphRef],  # sv_refs
    list,  # entity_objects_data (list[tuple[EntityRoleKey, GraphRef, GraphRef | None]])
    list[ProvenanceRef],  # source_refs
    list[SlotOptions],  # slot_options
    list[str],  # inapplicable_slots (property dcids)
    list[Warning],  # warnings
    dict[str, str],  # labels: the one label batch, which `facets.answer_facets` reads
]


# ---------------------------------------------------------------------------
# Per-variable helper functions
# ---------------------------------------------------------------------------


def reject_reversed_window(window: RequestedWindow | None) -> None:
    """Raise `EngineInputError(code="request_invalid")` when start year exceeds end year.

    This prevents `compute_spec_id` from raising an untranslated `IdentityError`. None,
    `"latest"`, and ranges with at most one bound are unchanged.
    """
    if not isinstance(window, TimeWindow):
        return
    if (
        window.start_year is not None
        and window.end_year is not None
        and window.start_year > window.end_year
    ):
        raise EngineInputError(
            f"requested_window is reversed: start_year {window.start_year} "
            f"> end_year {window.end_year}",
            code="request_invalid",
        )


def requested_window_from_date_request(date_request: DateRequest | None) -> RequestedWindow | None:
    """Map a date request to identity data: `"latest"`, a concrete window, or None.

    The sentinel distinguishes an explicit latest request from no date request. A trailing
    span no answer settled names the calendar years its words cover. Reversed windows raise
    `EngineInputError(code="request_invalid")` before spec construction.
    """
    if date_request is None:
        return None
    window = "latest" if date_request.latest else date_request.window
    reject_reversed_window(window)
    return window


def _grade_confidence(
    *,
    score: float | None,
    has_data: bool,
    available_at_place: bool,
    retrieved: bool = True,
    rival: bool = False,
    sole_reading: bool = False,
) -> Confidence:
    """Grade a reading's confidence. Scores do not set any status (`status_rule`). They reach
    confidence only here.

    Unavailable data is low. A reading with data that is the only admissible reading with
    data where the question asks (`sole_reading`) is high, since the frame admitting one
    reading corroborates it, and so is a client-posted identity (`retrieved=False`) with
    data, which has no retrieval score to assess. Otherwise a weak or missing score is
    medium, and a weak score low beside a structural or nominated rival (`rival`).
    """
    if not available_at_place:
        return "low"
    if has_data and (not retrieved or sole_reading):
        return "high"
    weak = not has_data or score is None or score < settings().weak_score_threshold
    if weak and rival and score is not None:
        return "low"
    if weak:
        return "medium"
    return "high"


def _place_confidence(
    *,
    destination_dcid: str | None,
    available_at_place: bool | None,
    representative_score: float | None,
    candidate: bool = False,
    rival: bool = False,
    sole_reading: bool = False,
    has_data: bool = True,
    retrieved: bool = True,
) -> tuple[bool | None, Confidence | None]:
    """Derive place availability and confidence from one materialised result.

    Without a destination, availability is None. Confidence is also None when `has_data`
    is false. Unavailable data is low; otherwise `_grade_confidence` grades it, with
    `rival` set for a reading the status rule offers beside a structural or nominated rival
    and `sole_reading` for the only admissible reading with data.
    """
    if available_at_place is False and (candidate or destination_dcid is not None):
        return False, "low"
    if destination_dcid is None and not candidate and not has_data:
        return None, None
    # Place-less candidates get relevance confidence even when availability is unknown.
    return (None if destination_dcid is None else True), _grade_confidence(
        score=representative_score,
        has_data=True,
        available_at_place=True,
        retrieved=retrieved,
        rival=rival,
        sole_reading=sole_reading,
    )


def _shape_with_taxonomy(shape: ShapeDraft) -> ShapeDraft:
    """Fill missing slot taxonomy from pre-bind member facts.

    Exact posted sets use their arcs. `index_carries_shape` controls whether slot options
    use level-scoped index menus. `five_tuple_member_facts` reports no index source for an
    exact posted set, so reusing it would flatten a resubmit's "how" menus. The taxonomy
    values come from every index row of the five-tuple, across datasets.
    """
    if shape.slot_taxonomy is not None:
        return shape
    member_facts, _ = five_tuple_member_facts(shape)
    taxonomy = read_slot_taxonomy(slot_keys=shape.slot_keys, member_facts=member_facts)
    return dataclasses.replace(
        shape, slot_taxonomy=taxonomy, slot_taxonomy_index_sourced=index_carries_shape(shape)
    )


def bound_opposite_role_dcids(discovered: DiscoveredScope, roles: EntityRoles) -> list[str]:
    """Return unique dcids bound to the role opposite the discovered axis, in binding order."""
    opposite_role: EntityRoleKey = "origin" if discovered.axis == "destination" else "destination"
    return list(dict.fromkeys(dcid for dcid, role in role_bindings(roles) if role == opposite_role))


def axis_role_names(mat: Materialised) -> AxisRoleNames:
    """The role `mat`'s statistical variables declare on each flow axis, read from the first of them with
    member facts (elected members share one role signature), with the discovered scope's
    role on its axis. Empty where `mat` includes neither."""
    names: dict[str, str] = {}
    facts = mat.member_facts or {}
    member = next((facts[sv] for sv in mat.sv_dcids if sv in facts), None)
    if member is not None:
        try:
            names = {**roles_by_axis(member.read_declared_roles())}
        except ValueError:
            logger.warning("two declared roles share an axis on %s", mat.sv_dcids)
    if mat.discovered_scope is not None:
        names[mat.discovered_scope.axis] = mat.discovered_scope.role_name
    return names


def role_scope_defaulted_warning(axis: EntityRoleKey, message: str) -> Warning:
    """The `role_scope_defaulted` warning on open `axis` stating `message`, including its axis
    in `params`, by which a composite counts the warning it states in place of the table's
    (`scope.composite.CompositeMint.role_scope_warnings`)."""
    return Warning(
        code=ROLE_SCOPE_DEFAULTED, severity="warn", message=message, params={"axis": axis}
    )


def role_scope_defaulted_message_for_axis(
    axis: EntityRoleKey, role_names: AxisRoleNames = NO_ROLE_NAMES
) -> str:
    """Build the unqualified warning for an open axis, named by the noun of the role
    `role_names` uses on it.

    This path has no discovered scope or member count.
    """
    return f"{role_scope_defaulted_base(axis, role_names)}."


def memoised_labels(
    label_of: Callable[[Sequence[str]], Sequence[str]],
) -> Callable[[Sequence[str]], Sequence[str]]:
    """`label_of` reading each list of dcids once, so a warning restated after the facet
    filter (`restate_role_scope_warnings`) does not make any second label request."""
    cache: dict[tuple[str, ...], Sequence[str]] = {}

    def lookup(dcids: Sequence[str]) -> Sequence[str]:
        key = tuple(dcids)
        if key not in cache:
            cache[key] = label_of(dcids)
        return cache[key]

    return lookup


def role_scope_defaulted_warnings(
    mat: Materialised,
    *,
    boundary_roles: EntityRoles,
    label_of: Callable[[Sequence[str]], Sequence[str]],
    unnamed_wholes: Collection[EntityRoleKey] = (),
    members: Sequence[str] | None = None,
    state_count: bool = True,
) -> list[Warning]:
    """Build warnings for each open role axis in `mat`.

    A discovered scope reports how many parties the answer serves (`members`, by default
    `mat.scope_member_dcids`, those of the materialised read plan), leaving out the totals
    the code index declares in the datasets of `mat.sv_dcids` as the role's
    `RoleAxisFact.member_count` does (`dfo_data_tools.indexes.code_index.views.party_kinds.party_split`), naming its residual members
    apart, or with `state_count`
    false every member with data, and any bound opposite-role entities. A second open axis
    adds an unqualified warning. A bound
    destination with an open origin also warns, even when `open_origin_dcids` is empty.
    An axis in `unnamed_wholes` is one a whole population the request names reads as left
    unnamed or lists (`place_assignment.PlaceRoles.unnamed_wholes`), so the request named
    something there and it warns nothing. Return an empty list when no axis warns. `label_of` runs only for
    a discovered scope that warns.
    """
    warnings: list[Warning] = []
    discovered = mat.discovered_scope
    role_names = axis_role_names(mat)
    if discovered is not None:
        if discovered.axis not in unnamed_wholes:
            split = (
                _scope_party_split(
                    mat,
                    members if members is not None else mat.scope_member_dcids,
                    role=discovered.axis,
                )
                if state_count
                else None
            )
            warnings.append(
                role_scope_defaulted_warning(
                    discovered.axis,
                    role_scope_defaulted_message(
                        discovered.axis,
                        member_count=None if split is None else split.member_count,
                        residual_count=0 if split is None else split.residual_count,
                        bound_dcids=bound_opposite_role_dcids(discovered, boundary_roles),
                        label_of=label_of,
                        role_names=role_names,
                    ),
                )
            )
        if mat.also_defaulted_axis is not None and mat.also_defaulted_axis not in unnamed_wholes:
            # Both flow axes were unbound. The axis above is the one
            # discovered, and this companion axis defaulted right alongside it.
            warnings.append(
                role_scope_defaulted_warning(
                    mat.also_defaulted_axis,
                    role_scope_defaulted_message_for_axis(mat.also_defaulted_axis, role_names),
                )
            )
        return warnings
    if mat.open_origin_dcids is not None and "origin" not in unnamed_wholes:
        warnings.append(
            role_scope_defaulted_warning(
                "origin", role_scope_defaulted_message_for_axis("origin", role_names)
            )
        )
    return warnings


def _scope_party_split(
    mat: Materialised, members: Collection[str] | None, *, role: str
) -> PartySplit:
    """`members`, the members of the open `role`, as the warning counts them: split into
    parties and residual members by `dfo_data_tools.indexes.code_index.views.party_kinds.party_split` on the role's axis
    (`role_key_axis`), read in the datasets that publish `mat`'s statistical variables, totals left
    out."""
    index = get_index()
    axis = role_key_axis(role)
    return party_split(
        frozenset(members or ()),
        axis=ANY_AXIS if axis is None else axis,
        parties=index.parties,
        datasets=index.statvar_provenances(mat.sv_dcids),
    )


def restate_role_scope_warnings(
    warnings: list[Warning],
    mat: Materialised,
    *,
    members: Sequence[str] | None,
    boundary_roles: EntityRoles,
    label_of: Callable[[Sequence[str]], Sequence[str]],
    unnamed_wholes: Collection[EntityRoleKey] = (),
    state_count: bool = True,
) -> None:
    """Restate, in place, the discovered-scope warning `interpret_materialised` built for
    `mat` so it counts `members`, the scope the answer lists under the request's facet
    filter (`scope.stated_scope_members`), or with `state_count` false names every member
    with data, for a response whose answers list different scopes. The warning is the
    `role_scope_defaulted` one on the same axis that no Spec is keyed to, found by its code
    and `params` axis (`role_scope_defaulted_warning`), whatever count it states, so a
    response restates it once its candidates are grounded and again once they are
    filtered. One keyed to a flagged match or a suggestion beside the answer speaks for that
    reading and stands. The restated warning keeps its position, and `label_of`, the
    memoised lookup that built it (`memoised_labels`), does not make any new request.

    An empty `members` is an answer that does not list any member on the axis: it covers none, so
    the warning is removed. An axis in `unnamed_wholes` built no warning
    (`role_scope_defaulted_warnings`), so there is none to restate."""
    if (
        mat.discovered_scope is None
        or members is None
        or mat.discovered_scope.axis in unnamed_wholes
    ):
        return
    fresh = role_scope_defaulted_warnings(
        mat,
        boundary_roles=boundary_roles,
        label_of=label_of,
        unnamed_wholes=unnamed_wholes,
        members=members,
        state_count=state_count,
    )
    # The discovered axis's warning leads. A companion axis's warning states no count, so it
    # stands as built.
    restated: Warning | None = fresh[0] if members or not state_count else None
    axis = mat.discovered_scope.axis
    for index, old in enumerate(warnings):
        if (
            old.code == ROLE_SCOPE_DEFAULTED
            and old.spec_id is None
            and (old.params or {}).get("axis") == axis
        ):
            if restated is None:
                del warnings[index]
            else:
                warnings[index] = restated
            break


def carrier_flag_warnings(
    *,
    role_declaration_unverified: bool,
    open_origin_defaulted: bool,
    membership_unverified: bool = False,
    role_names: AxisRoleNames = NO_ROLE_NAMES,
) -> list[Warning]:
    """Build one warning per true carrier flag, the open origin's named by the noun of the
    role `role_names` uses on it.

    Candidate callers fold flags across alternatives before calling. A warning describes
    the answer even when several candidates include the same condition.
    """
    warnings: list[Warning] = []
    if role_declaration_unverified:
        warnings.append(
            Warning(
                code=ROLE_DECLARATION_UNVERIFIED,
                severity="warn",
                message=role_declaration_unverified_message(),
            )
        )
    if open_origin_defaulted:
        # role_scope_defaulted_warnings' bound-destination arm, the same text
        # a definite answer includes for this state. That builder reads the
        # whole Materialised and would re-run its discovered-scope arm's label
        # read for every alternate. This arm needs neither.
        warnings.append(
            role_scope_defaulted_warning(
                "origin", role_scope_defaulted_message_for_axis("origin", role_names)
            )
        )
    if membership_unverified:
        warnings.append(membership_unverified_warning())
    return warnings


def check_breakdown_settled(shape: ShapeDraft, walked: WalkedMembers | None, spec: Spec) -> None:
    """Raise when the walk that settled the members of a shape a breakdown decision narrowed
    (`ShapeDraft.omitted_slots`) settles none for the identity of its Spec: the answer read
    a family a mint of the definition does not serve. A shape whose family no walk settled
    answers under the `membership_unverified` warning."""
    if not shape.omitted_slots or walked is None:
        return
    if not walked.settles(identity_query(spec.definition.identity)):
        raise AssertionError(
            f"the walk of {shape.shape_id!r} settles no members for the identity of "
            f"{spec.spec_id!r}, which leaves out the slots {sorted(shape.omitted_slots)!r}"
        )


def membership_unverified_warning() -> Warning:
    """Describe an answer that reads recalled members the mint's member walk did not settle
    (`walked_members.MembershipAuthority`)."""
    return Warning(
        code=MEMBERSHIP_UNVERIFIED,
        severity="warn",
        message=(
            "the full set of series behind this answer could not be confirmed, so it "
            "uses the series the search found; a dataset made from it may hold "
            "different series."
        ),
    )


def role_declaration_unverified_message() -> str:
    """Describe answers using indexed roles without a completed graph refresh.

    The refresh failed or ran past its deadline.
    """
    return (
        "the graph read confirming which entity roles these members declare "
        "was not completed, so the answer stands on the role declarations "
        "frozen in the packaged code index."
    )


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class _GroundingLookup:
    """Shared lookup results for slot and entity grounding.

    `labels` comes from one graph batch. Slot pairs, source ids, taxonomy evidence, and
    role bindings are precomputed for assembly. Role names have no graph refs.
    """

    labels: dict[str, str]
    slot_pairs: list[tuple[SlotKeyDraft, SlotBindingDraft | None]]
    level_options_by_key: dict[str, tuple[LevelOption, ...]]
    # Constraint values a member the shape stands for or a served member asserts, by
    # `axis:property`.
    evidenced_values: dict[str, set[str]]
    prov_dcids: list[str]
    resolved_role_bindings: EntityRoleBindings
    five_tuple_refs: dict[str, GraphRef]
    role_refs: dict[str, GraphRef]
    # The first type of each bound entity, read beside `labels`.
    node_types: dict[str, str]


def _ground_answer_lookup(
    shape_draft: ShapeDraft,
    bindings: list[SlotBindingDraft],
    sv_dcids: list[str],
    roles: EntityRoles,
    graph: EngineGraphClient,
    plan: ReadPlan | None,
    unit_request: IdentityUnitRequest | None,
    member_facts: Mapping[str, MemberFacts],
    *,
    open_axes: frozenset[RoleAxis],
) -> _GroundingLookup:
    """Batch every graph-label lookup needed by grounding.

    Collect distinct ids across shapes, slots, statistical variables, roles, and options for one
    `node_labels_batch` call. Missing graph labels fall back to code-index labels.
    Sources join no batch: each is named by `refs.provenance_labels`.
    Index-sourced taxonomies offer a bound code's children and its parent, or, for a bound
    root, its children and every other root (`CodeIndex.level_scoped_options`). Unbound
    slots and bound sets offer each root and its children. Deeper levels are excluded from
    the lookup.
    A slot gets an index-sourced menu only when a dataset that can serve the family
    `bindings`, the roles' keys and `open_axes` state publishes a row including its property
    (`dfo_data_tools.indexes.code_index.views.members.offers_slot`), so a table without the slot's code system does not offer any
    menu when it is the one that serves.
    Sources are the citable provenance ids of the facets `plan` serves (`cited_facets`), and
    the methods and units `facets.answer_facets` reports join the batch
    (`facets.answer_facet_dcids`).
    The recall arcs and the `member_facts` of `sv_dcids` evidence bound constraint values.
    """
    five_tuple_dcids = []
    if shape_draft.pop_type_dcid:
        five_tuple_dcids.append(shape_draft.pop_type_dcid)
    if shape_draft.stat_type_dcid:
        five_tuple_dcids.append(shape_draft.stat_type_dcid)
    if shape_draft.meas_prop_dcid:
        five_tuple_dcids.append(shape_draft.meas_prop_dcid)
    if shape_draft.meas_qual_dcid:
        five_tuple_dcids.append(shape_draft.meas_qual_dcid)
    if shape_draft.meas_denom_dcid:
        five_tuple_dcids.append(shape_draft.meas_denom_dcid)

    # Both name collection and slot assembly reuse these pairs.
    slot_pairs = pair_slot_drafts(shape_draft.slot_keys, bindings)

    # Lookup order is irrelevant. Result order comes from the original dcid lists.
    name_dcids: set[str] = set(five_tuple_dcids)
    for slot_draft, b_draft in slot_pairs:
        if slot_draft.property_dcid:
            name_dcids.add(slot_draft.property_dcid)
        if b_draft and b_draft.kind in ("value", "set"):
            name_dcids.update(b_draft.value_dcids)
    name_dcids.update(sv_dcids)
    resolved_role_bindings = role_bindings(roles)
    name_dcids.update(dcid for dcid, _role in resolved_role_bindings)
    level_options_by_key: dict[str, tuple[LevelOption, ...]] = {}
    if shape_draft.slot_taxonomy_index_sourced:
        index = get_index()
        bound_keys = frozenset(role for _dcid, role in resolved_role_bindings)
        query = shape_query(
            shape_draft,
            bindings,
            bound_keys,
            open_role_keys=open_axes - bound_keys,
        )
        for slot_draft, b_draft in slot_pairs:
            prop_dcid = slot_draft.property_dcid
            if prop_dcid is None or not offers_slot(index, query, prop_dcid):
                continue
            # A bound *set* has no single node to scope a menu around. Read it
            # as unbound to use the classification's roots and their children.
            if b_draft and b_draft.kind == "value" and b_draft.value_dcids:
                bound_dcid = b_draft.value_dcids[0]
            else:
                bound_dcid = None
            key = f"{slot_draft.axis}:{prop_dcid}"
            opts = index.level_scoped_options(prop_dcid, bound_dcid)
            level_options_by_key[key] = opts
            name_dcids.update(o.dcid for o in opts)
    else:
        for option_dcids in (shape_draft.slot_taxonomy or {}).values():
            name_dcids.update(option_dcids)

    # Citations keep their first-seen order, and join no batch (`refs.provenance_labels`).
    prov_dcids = citable_source_ids(cited_facets(plan))
    name_dcids.update(answer_facet_dcids(plan, unit_request))

    def read_labels() -> dict[str, str]:
        read = graph.node_labels_batch(list(name_dcids))
        read.update(provenance_labels(prov_dcids, graph, deadline=None))
        return read

    # The entities' types are known before any label returns, so their read runs beside
    # the label read.
    entity_dcids = list(dict.fromkeys(dcid for dcid, _role in resolved_role_bindings))
    if entity_dcids:
        labels_future = submit_with_context(_LABEL_POOL, read_labels)
        entity_types = graph.node_types_batch(entity_dcids)
        labels = read_labels() if labels_future.cancel() else labels_future.result()
    else:
        entity_types = {}
        labels = read_labels()
    node_types = {dcid: types[0] for dcid, types in entity_types.items()}
    # Fill graph label misses from the release's code index.
    code_index = get_index()
    for dcid in name_dcids:
        if dcid in labels:
            continue
        row = code_index.code_by_dcid(dcid)
        if row is not None:
            labels[dcid] = row.label
    population_facts = {
        sv: ArcsMemberFacts(arcs=arcs) for sv, arcs in shape_population_arcs(shape_draft).items()
    }
    served_facts = {sv: member_facts[sv] for sv in sv_dcids if sv in member_facts}
    evidenced_values: dict[str, set[str]] = {}
    for facts in (population_facts, served_facts):
        for key, values in read_slot_taxonomy(
            slot_keys=shape_draft.slot_keys, member_facts=facts
        ).items():
            evidenced_values.setdefault(key, set()).update(values)

    five_tuple_ref_list = _refs_present(five_tuple_dcids, labels)
    five_tuple_refs: dict[str, GraphRef] = {r.ref: r for r in five_tuple_ref_list}

    # Role names are plain strings, so `_build_entity` uses a dcid-echo ref.
    role_refs: dict[str, GraphRef] = {}

    return _GroundingLookup(
        labels=labels,
        slot_pairs=slot_pairs,
        level_options_by_key=level_options_by_key,
        evidenced_values=evidenced_values,
        prov_dcids=prov_dcids,
        resolved_role_bindings=resolved_role_bindings,
        five_tuple_refs=five_tuple_refs,
        role_refs=role_refs,
        node_types=node_types,
    )


def _build_grounded_slots(
    shape_draft: ShapeDraft,
    lookup: _GroundingLookup,
    roles: EntityRoles,
    graph: EngineGraphClient,
    query_entity_text_by_dcid: Mapping[str, str],
) -> tuple[list, list, list[SlotOptions], list[str]]:
    """Build slots, option menus, and inapplicable-property ids from batched lookup data.

    Accepted entity text overrides graph labels for where values. Results follow
    `shape_draft.slot_keys` order.
    """
    labels = lookup.labels
    level_options_by_key = lookup.level_options_by_key

    slots = []
    slot_key_models = []
    slot_options: list[SlotOptions] = []
    inapplicable_slots: list[str] = []
    for slot_draft, b_draft in lookup.slot_pairs:
        prop_dcid = slot_draft.property_dcid
        inapplicable = inapplicable_property_dcid(slot_draft, b_draft)
        if inapplicable is not None:
            inapplicable_slots.append(inapplicable)

        prop_ref: GraphRef | None = None
        if prop_dcid:
            try:
                prop_ref = _ref_or_miss(prop_dcid, labels)
            except GroundingMiss:
                prop_ref = GraphRef(ref=prop_dcid, label=prop_dcid)

        grounded_vals: list[GraphRef] = []
        if b_draft and b_draft.kind in ("value", "set"):
            if slot_draft.axis == "where":
                grounded_vals = _where_slot_refs(b_draft.value_dcids, labels, roles)
                grounded_vals = [
                    GraphRef(ref=ref.ref, label=query_entity_text_by_dcid[ref.ref])
                    if ref.ref in query_entity_text_by_dcid
                    else ref
                    for ref in grounded_vals
                ]
            else:
                # A bound value stays when the graph or code index labels it, or a member the
                # shape stands for or a served member asserts it (shown under its dcid). Any
                # other value is one the model invented.
                evidenced = lookup.evidenced_values.get(f"{slot_draft.axis}:{prop_dcid}", set())
                grounded_vals = [
                    GraphRef(ref=dcid, label=labels.get(dcid, dcid))
                    for dcid in b_draft.value_dcids
                    if dcid in labels or dcid in evidenced
                ]

        # `isPartOf` also models geographic containment, so set detection excludes `where`.
        slot_set_ref: GraphRef | None = None
        if (
            b_draft is not None
            and b_draft.kind == "set"
            and slot_draft.axis in ("what", "how")
            and len(grounded_vals) >= 2
        ):
            slot_set_ref = detect_set_ref(value_dcids=[gv.ref for gv in grounded_vals], graph=graph)

        slot = build_slot(
            slot_draft,
            b_draft,
            grounded_vals,
            property_ref=prop_ref,
            set_ref=slot_set_ref,
        )
        slots.append(slot)
        slot_key_models.append(slot.key)

        # Omit empty menus. Index-sourced taxonomies use level-scoped options.
        if prop_dcid is not None:
            taxonomy_key = f"{slot_draft.axis}:{prop_dcid}"
            value_kind = "entity" if slot_draft.axis == "where" else "enum_value"
            if shape_draft.slot_taxonomy_index_sourced:
                level_opts = level_options_by_key.get(taxonomy_key, ())
                opt_by_dcid = {o.dcid: o for o in level_opts}
                option_refs = _refs_present([o.dcid for o in level_opts], labels)
                if option_refs:
                    slot_options.append(
                        SlotOptions(
                            key=slot.key,
                            options=[
                                SlotOption(
                                    value=SlotValue(ref=ref, value_kind=value_kind),
                                    relation=opt_by_dcid[ref.ref].relation,
                                    member_count=opt_by_dcid[ref.ref].member_count,
                                    parent=opt_by_dcid[ref.ref].parent,
                                )
                                for ref in option_refs
                            ],
                            # The level-scoped index menu is exhaustive.
                            truncated=False,
                            source="observed",
                        )
                    )
            else:
                option_dcids = (shape_draft.slot_taxonomy or {}).get(taxonomy_key, [])
                option_refs = _refs_present(option_dcids, labels) if option_dcids else []
                if option_refs:
                    slot_options.append(
                        SlotOptions(
                            key=slot.key,
                            options=[
                                SlotOption(value=SlotValue(ref=ref, value_kind=value_kind))
                                for ref in option_refs
                            ],
                            truncated=True,
                            source="observed",
                        )
                    )

    return slots, slot_key_models, slot_options, inapplicable_slots


def _ground_entities_and_sources(
    sv_dcids: list[str],
    lookup: _GroundingLookup,
    graph: EngineGraphClient,
    query_entity_text_by_dcid: Mapping[str, str],
) -> tuple[list[GraphRef], list, list[ProvenanceRef], list[Warning]]:
    """Build `StatVar`, entity, and source refs from batched labels. The entities' types are
    read in one batch beside the label lookup (`_ground_answer_lookup`), and the labels of
    the distinct types in one more.

    Every `StatVar` in `sv_dcids` is a member the answer serves, so one with no graph label
    keeps a dcid-echo ref, as a no-data answer's elected members do
    (`state_records._elected_stat_vars`). Dropping it would leave the answer reading a member it
    does not list, and a definite answer whose only member has no label listing none. A
    confirmed entity with no graph label keeps a dcid-echo ref and adds
    `ENTITY_LABEL_UNRESOLVED`. Accepted query text overrides its display label. Identity
    uses the dcid, so entities survive missing labels.
    """
    labels = lookup.labels

    sv_refs = [GraphRef(ref=dcid, label=labels.get(dcid, dcid)) for dcid in sv_dcids]

    node_types = lookup.node_types
    type_dcids = list(dict.fromkeys(node_types.values()))
    type_labels = graph.node_labels_batch(type_dcids) if type_dcids else {}

    entity_objects_data = []
    unresolved_entity_dcids: list[str] = []
    for dcid, role in lookup.resolved_role_bindings:
        try:
            entity_ref = _ref_or_miss(dcid, labels)
        except GroundingMiss:
            entity_ref = GraphRef(ref=dcid, label=dcid)
            unresolved_entity_dcids.append(dcid)
        if query_text := query_entity_text_by_dcid.get(dcid):
            entity_ref = GraphRef(ref=dcid, label=query_text)

        # A type the graph does not give any label keeps a dcid-echo ref.
        node_type = node_types.get(dcid)
        entity_type_ref = (
            GraphRef(ref=node_type, label=type_labels.get(node_type) or node_type)
            if node_type
            else None
        )

        entity_objects_data.append((role, entity_ref, entity_type_ref))

    source_refs = provenance_refs(lookup.prov_dcids, labels)

    warnings: list[Warning] = []
    if unresolved_entity_dcids:
        warnings.append(
            Warning(
                code=ENTITY_LABEL_UNRESOLVED,
                severity="warn",
                message=(
                    "no ->name label found for entity dcid(s) "
                    f"{', '.join(unresolved_entity_dcids)}; presented with a dcid-echo label."
                ),
            )
        )

    return sv_refs, entity_objects_data, source_refs, warnings


def _ground_answer(
    shape_draft: ShapeDraft,
    bindings: list[SlotBindingDraft],
    sv_dcids: list[str],
    roles: EntityRoles,
    graph: EngineGraphClient,
    plan: ReadPlan | None = None,
    query_entity_text_by_dcid: Mapping[str, str] | None = None,
    *,
    unit_request: IdentityUnitRequest | None = None,
    member_facts: Mapping[str, MemberFacts] | None = None,
    open_axes: frozenset[RoleAxis],
) -> GroundedAnswer:
    """Synchronously ground answer refs using one batched label lookup.

    Returns all data needed for model assembly without further blocking graph calls.
    `plan` is the answer's read plan under the request's facet filter
    (`facets.FilteredAnswer.plan`): the source refs are the provenances of the facets it
    serves (`facets.cited_facets`), and none without a plan. The label batch also labels
    the methods and units of those facets and the currency `unit_request`, the request a
    preview converts by, names (`facets.answer_facet_dcids`), and is returned so the caller
    builds `resolved.facets` from it (`facets.answer_facets`) with no further request.
    `query_entity_text_by_dcid` overrides labels for resolver-accepted entity text. It
    changes labels only. `member_facts` are the materialised members' facts
    (`Materialised.member_facts`). Those of `sv_dcids`, the served members, evidence the
    bound constraint values they assert. None before materialise. `open_axes` are the
    flow axes the answer's places leave open (`place_assignment.PlaceRoles.open_axes`).
    """
    query_entity_text_by_dcid = query_entity_text_by_dcid or {}
    lookup = _ground_answer_lookup(
        shape_draft,
        bindings,
        sv_dcids,
        roles,
        graph,
        plan,
        unit_request,
        member_facts or {},
        open_axes=open_axes,
    )
    slots, slot_key_models, slot_options, inapplicable_slots = _build_grounded_slots(
        shape_draft, lookup, roles, graph, query_entity_text_by_dcid
    )
    sv_refs, entity_objects_data, source_refs, warnings = _ground_entities_and_sources(
        sv_dcids, lookup, graph, query_entity_text_by_dcid
    )
    return (
        lookup.five_tuple_refs,
        lookup.role_refs,
        slots,
        slot_key_models,
        sv_refs,
        entity_objects_data,
        source_refs,
        slot_options,
        inapplicable_slots,
        warnings,
        lookup.labels,
    )


def _build_entity(
    role: EntityRoleKey,
    entity_ref: GraphRef,
    entity_type_ref: GraphRef | None,
    role_refs: dict[str, GraphRef],
) -> Entity:
    """Build a grounded Entity from a role key.

    "observationAbout" builds a plain EntityRoleSubject. "origin" and
    "destination" include the role-bearing shape's axis. Declared role
    labels remain presentation data, while identity reads Entity.role.axis.
    """
    if role == "observationAbout":
        return Entity(ref=entity_ref, entity_type=entity_type_ref, role=EntityRoleSubject())
    role_ref = role_refs.get(role, GraphRef(ref=role, label=role))
    return Entity(
        ref=entity_ref,
        entity_type=entity_type_ref,
        role=EntityRoleDirectional(role=role_ref, axis=role),
    )


def build_identity_entities(
    entity_data: list[tuple[EntityRoleKey, GraphRef, GraphRef | None]],
    role_refs: dict[str, GraphRef],
) -> list[Entity]:
    """Build identity entities from grounded refs without additional graph reads."""
    return [
        _build_entity(role, entity_ref, entity_type_ref, role_refs)
        for role, entity_ref, entity_type_ref in entity_data
    ]


# ---------------------------------------------------------------------------
# Axis-relaxation probe for the _suggest_nearest_real no-data path
# ---------------------------------------------------------------------------
