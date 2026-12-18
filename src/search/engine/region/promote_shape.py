"""Reconstruct the resolved group's ShapeDraft from its re-read arc facts."""

from __future__ import annotations

import dataclasses
import json
import logging
from collections.abc import Iterable, Mapping, Sequence

from dfo_apis.search.families.series.facts import (
    FiveTuple,
    group_roles,
    read_constraints,
    read_five_tuple,
)
from dfo_apis.search.families.series.member_facts import parsed_member_facts
from dfo_apis.search.families.shape import (
    STANDARD_SHAPE_LABEL,
    FamilySample,
    ShapeDraft,
    shape_draft_from,
)
from dfo_apis.search.families.values.bound_values import (
    elected_role_class_shape,
)
from dfo_apis.search.families.values.measure_election import (
    identity_query,
)
from dfo_apis.search.families.values.walked_members import (
    matches_query_slots,
    walked_family_label,
)
from dfo_apis.search.models.parts.envelope import Warning
from dfo_apis.search.models.parts.warning_codes import OPTION_COVERAGE_PROBE_FAILED
from dfo_apis.search.retrieval.graph_reads.derive import (
    index_shape_label,
    member_group_class,
    value_labels_of,
)
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.degraded_reads import fail_open_reads
from dfo_apis.search.runtime.errors import (
    EngineInfraError,
    FamilyNotResolvableError,
    MembershipTooBroadError,
    RoleSignatureError,
)
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.members import FamilyQuery, listed_family_arcs
from dfo_data_tools.indexes.origin_catalogue.tables.families import FamilyKey
from dfo_data_tools.indexes.statvar_members.member_groups import candidate_properties
from dfo_data_tools.indexes.statvar_members.reverse import (
    SlotBinding,
    five_tuple_reverse_filters,
)
from dfo_data_tools.indexes.statvar_members.role_elections import five_tuple_arcs_match
from dfo_data_tools.platform.vocabulary.arc_markers import UNRESOLVED_NODE
from search.engine.envelope import now_ms
from search.engine.region.arcs import declared_props_from_arcs
from search.engine.region.grounding import _shape_with_taxonomy, membership_unverified_warning
from search.engine.region.promote_results import _no_data_region, _scope_too_broad_region
from search.engine.region.promote_state import _PromoteState
from search.engine.region.result import RegionResult

logger = logging.getLogger(__name__)


def _five_tuple_members(
    arcs_by_dcid: Mapping[str, dict[str, tuple[str, ...]] | None],
    *,
    ft: FiveTuple,
    measurement_qualifiers: frozenset[str | None],
) -> dict[str, dict[str, tuple[str, ...]]]:
    """Return the sampled statistical variables of the exact five-tuple.

    Reverse-filter results need client confirmation for `populationType`, `statType`,
    `measurementQualifier`, and `measurementDenominator` (`five_tuple_arcs_match`)."""
    return {
        dcid: arcs
        for dcid, arcs in arcs_by_dcid.items()
        if arcs is not None
        and any(
            five_tuple_arcs_match(
                arcs,
                population_type=ft.pop_type_dcid or None,
                measured_property=ft.meas_prop_dcid or None,
                stat_type=ft.stat_type_dcid or None,
                measurement_qualifier=measurement_qualifier,
                measurement_denominator=ft.meas_denom_dcid,
                denominator_unresolved=ft.meas_denom_unresolved,
            )
            for measurement_qualifier in measurement_qualifiers
        )
    }


def _axis_values(axis: str, members: Iterable[Mapping[str, tuple[str, ...]]]) -> list[str]:
    """The resolved values `members` give `axis`, in member order, where `constraintProperties`
    names it."""
    return list(
        dict.fromkeys(
            value
            for arcs in members
            if axis in arcs.get("constraintProperties", ())
            for value in arcs.get(axis, ())
            if value != UNRESOLVED_NODE
        )
    )


def _bound_axis_values(axis: str, sample: FamilySample, query: FamilyQuery) -> list[str]:
    """The values of the bound slot `axis` in `sample` that a variable includes together with
    `query`'s other bound slots. The sample has arcs for `query`'s slots alone, so a variable
    naming any other constraint property is left out by name."""
    slots: dict[str, SlotBinding] = {**query.slots, axis: ("unbound",)}
    return _axis_values(
        axis,
        (
            arcs
            for arcs in sample.arcs.values()
            if slots.keys() >= set(arcs.get("constraintProperties", ()))
            and matches_query_slots(parsed_member_facts(arcs), slots)
        ),
    )


def _reads_slot_taxonomy(shape: ShapeDraft) -> bool:
    """Whether grounding builds `shape`'s slot options from its slot taxonomy. A shape the
    code index includes (`slot_taxonomy_index_sourced`) takes level-scoped index menus
    instead, so nothing reads its taxonomy."""
    return not shape.slot_taxonomy_index_sourced


def _family_axis_sample(state: _PromoteState, axes: Sequence[str]) -> FamilySample:
    """Sample the members of the shape's five-tuple family, with their arcs for `axes`.

    A five-tuple the code index lists is read whole from the index (`listed_family_arcs`), as
    the mint elects it. Any other takes one `node_subjects` read of at most
    `resubmit_axis_sample` variables, without place scoping, and one `node_arcs_many` read.
    The batch read follows `nextToken` and EngineGraphClient's batch read does not. A failed
    read raises. A missing materialise client raises `EngineInfraError`."""
    query = identity_query(state.inp.identity)
    listed = listed_family_arcs(get_index(), query)
    if listed is not None:
        return FamilySample(arcs=listed, whole=True)
    if state.materialise_graph is None:
        raise EngineInfraError(
            "materialise graph client not initialised; cannot confirm "
            f"posted identity's declared axes {list(axes)!r} against "
            "this shape's own five-tuple family"
        )
    logger.info(
        "promote family axis sample %s",
        json.dumps(
            {"family_lead": state.ft.meas_prop_dcid, "axes": list(axes)},
            separators=(",", ":"),
        ),
    )
    page = state.materialise_graph.node_subjects(
        state.ft.meas_prop_dcid,
        property="measuredProperty",
        filters=five_tuple_reverse_filters(
            population_type=state.ft.pop_type_dcid,
            stat_type=state.ft.stat_type_dcid,
            measurement_qualifier=state.ft.meas_qual_dcid,
            measurement_denominator=state.ft.meas_denom_dcid,
        ),
        max_results=settings().resubmit_axis_sample,
        deadline=state.deadline,
    )
    read = state.materialise_graph.node_arcs_many(
        page.dcids, properties=candidate_properties(query.slots)
    )
    return FamilySample(
        arcs=_five_tuple_members(
            read, ft=state.ft, measurement_qualifiers=state.family_measurement_qualifiers
        ),
        whole=not page.truncated and all(read.get(dcid) is not None for dcid in page.dcids),
    )


def _bound_axis_sample(state: _PromoteState, axes: Sequence[str]) -> FamilySample | None:
    """The family sample that widens the menus of the bound slots `axes`, or None when it
    cannot be read. A lost read adds the `option_coverage_probe_failed` warning, which keeps
    the answer out of every cache and marks a page built from it partial."""
    sample = None
    with fail_open_reads(
        "bound slot options",
        budget_s=settings().fail_open_read_budget_s,
        about={"shape_id": state.regenerated_shape_id, "axes": list(axes)},
    ):
        sample = _family_axis_sample(state, axes)
    if sample is None:
        state.warnings.append(
            Warning(
                code=OPTION_COVERAGE_PROBE_FAILED,
                severity="warn",
                message=(
                    "the other options of this answer's bound slots could not be read; each "
                    "lists the bound value alone."
                ),
            )
        )
    return sample


def _phase_build_shape(state: _PromoteState) -> RegionResult | None:
    """Rebuild the ShapeDraft from resolved members' arcs.

    Fold constraints across resolved statistical variables, limited to posted slot properties. Preserve
    every posted key. Axes outside resolved declarations stay unbound. Build the shape with
    observed-union taxonomy. For a shape whose slot taxonomy grounding reads, one the code
    index does not include (`_reads_slot_taxonomy`), one family sample
    (`_family_axis_sample`) gives those axes the values the family includes, and each bound
    slot the values a variable includes together with the other bound slots. A failed sample
    fails the request when an axis is outside resolved declarations, and otherwise leaves the
    bound slots their own values (`_bound_axis_sample`). The sample is skipped when
    `measuredProperty` is absent. Role sets the election cannot order return
    `no_data(role_signature_incompatible)`. The shape has the family the mint resolves (`elected_role_class_shape`), whose arcs join `resolved_arcs`. A family
    the mint's walk does not settle stays as elected, under a warning."""
    t0 = now_ms()
    try:
        # This phase's warnings join those earlier phases raised, and a no_data return
        # includes them all.
        warnings = state.warnings

        # Use the first resolved member as representative. Build shape facts from the full
        # resolved set. This draft is needed before place expansion to identify role shapes.
        state.rep_sv = state.resolved_stat_var_dcids[0]

        # Union constraints across resolved members. A representative may omit an axis the
        # shape declares. Preserve first-seen order.
        #
        # Declared keys come from the posted identity. Other member constraints remain open
        # axes.
        identity_slots = state.inp.identity.slots
        posted_slot_props = {identity_slot.property for identity_slot in identity_slots}
        prop_observed_values: dict[str, list[str]] = {}
        for sv in state.resolved_stat_var_dcids:
            sv_c = read_constraints(state.resolved_arcs[sv])
            for prop, val in sv_c.items():
                if prop not in posted_slot_props:
                    continue
                prop_observed_values.setdefault(prop, []).append(val)

        # Keep every posted slot in the shape and its identity hash. Confirm axes absent
        # from resolved members against the family. Their samples feed slot taxonomy separately
        # because `sv_arc_facts` stays scoped to resolved members.
        declared_props = declared_props_from_arcs(
            sv_dcids=state.resolved_stat_var_dcids, arcs_by_sv=state.resolved_arcs
        )
        unconfirmed_axes: list[str] = []
        for identity_slot in identity_slots:
            prop = identity_slot.property
            if prop in declared_props or prop in unconfirmed_axes:
                continue
            unconfirmed_axes.append(prop)

        # Preserve unbound slots in the identity hash. Resolved-member values stay empty for
        # axes those members do not assert.
        for identity_slot in identity_slots:
            prop_observed_values.setdefault(identity_slot.property, [])

        constraint_props = list(prop_observed_values.keys())

        # The family the catalogue's tables contain, keyed as derive keys the representative's
        # group, names a shape the index does not decide (`walked_family_label`).
        held = None
        if state.index_family is None:
            rep_arcs = state.resolved_arcs[state.rep_sv]
            five_tuple = read_five_tuple(rep_arcs)
            role_bearing, _family = member_group_class(state.rep_sv, five_tuple, rep_arcs)
            held = current_catalogue().held_family(FamilyKey(*five_tuple, role_bearing))

        # Read slot-property labels from the graph, with the population type's when the
        # index family labels the shape, and with the population type's and the shared
        # values' when a family without a total may read as them.
        label_dcids = constraint_props.copy()
        if state.index_family is not None:
            label_dcids.append(state.ft.pop_type_dcid)
        elif held is not None and held.total_name is None:
            label_dcids.extend(
                dcid
                for dcid in (state.ft.pop_type_dcid, *held.shared, *held.shared.values())
                if dcid not in label_dcids
            )
        # The same read labels the resolved members' constraint values, which open axes and
        # residence readings label from (`ShapeDraft.value_labels`).
        member_values = list(
            dict.fromkeys(
                value
                for sv in state.resolved_stat_var_dcids
                for value in read_constraints(state.resolved_arcs[sv]).values()
                if value not in label_dcids
            )
        )
        label_dcids.extend(member_values)
        prop_label_map = state.graph.node_labels_batch(label_dcids) if label_dcids else {}
        prop_labels = {p: prop_label_map.get(p, p) for p in constraint_props}

        sv_arc_facts = state.sv_arc_facts = {
            sv: state.resolved_arcs[sv] for sv in state.resolved_stat_var_dcids
        }

        # A five-tuple omits observationProperties, so the role class is elected separately.
        query = identity_query(state.inp.identity)
        walks = state.role_class_walks
        try:
            roles = group_roles(sv_arc_facts)
        except RoleSignatureError:
            return _no_data_region(
                state.variable_text, "role_signature_incompatible", warnings=tuple(warnings)
            )

        # Label a shape as derive does: an index shape by its family's rows, any other by
        # its family (`walked_family_label`), the representative's name first among the
        # resolved members', with the standard label as fallback. The shape id includes
        # identity. `_shape_with_taxonomy` supplies slot options.
        pop_type = state.ft.pop_type_dcid
        if state.index_family is not None:
            shape_label = index_shape_label(
                state.index_family, population_type_label=prop_label_map.get(pop_type, pop_type)
            )
        else:
            shape_label = (
                walked_family_label(
                    sv_arc_facts,
                    held=held,
                    population_type_label=prop_label_map.get(pop_type),
                    prop_labels=prop_label_map,
                    value_labels=prop_label_map,
                )
                or STANDARD_SHAPE_LABEL
            )

        state.shape_draft = _shape_with_taxonomy(
            shape_draft_from(
                shape_id=state.regenerated_shape_id,
                label=shape_label,
                pop_type_dcid=state.ft.pop_type_dcid,
                meas_prop_dcid=state.ft.meas_prop_dcid,
                stat_type_dcid=state.ft.stat_type_dcid,
                meas_qual_dcid=state.ft.meas_qual_dcid,
                meas_denom_dcid=state.ft.meas_denom_dcid,
                meas_denom_unresolved=state.ft.meas_denom_unresolved,
                constraint_props=constraint_props,
                prop_labels=prop_labels,
                prop_observed_values=prop_observed_values,
                sv_arc_facts=sv_arc_facts,
                value_labels=value_labels_of(member_values, prop_label_map),
                # These arcs form the complete elected family.
                sv_arc_facts_complete=True,
                declared_roles=roles.declared,
                optional_roles=roles.optional,
                # The identity elected these members, so no recall or phrase score applies.
                recalled=False,
                representative_score=None,
                retrieved=False,
            )
        )

        # Grounding reads slot taxonomy only for a shape the code index does not include, so
        # only such a shape pays for the family sample. The resolved members include a bound
        # slot's own value alone, so its other options come from the sample as well.
        bound_axes = [
            identity_slot.property
            for identity_slot in identity_slots
            if identity_slot.binding.state in ("value", "set")
            and identity_slot.property not in unconfirmed_axes
        ]
        sample: FamilySample | None = None
        if state.ft.meas_prop_dcid and _reads_slot_taxonomy(state.shape_draft):
            if unconfirmed_axes:
                sample = _family_axis_sample(state, [*unconfirmed_axes, *bound_axes])
            elif bound_axes and state.materialise_graph is not None:
                sample = _bound_axis_sample(state, bound_axes)

        # The mint serves the antichain-minimal members of the family its walk resolves, so
        # the shape has that family.
        try:
            served = elected_role_class_shape(
                state.shape_draft,
                query,
                walks=walks,
                arcs_graph=state.graph,
                deadline=state.deadline,
            )
        except RoleSignatureError:
            return _no_data_region(
                state.variable_text, "role_signature_incompatible", warnings=tuple(warnings)
            )
        except FamilyNotResolvableError:
            return _no_data_region(
                state.variable_text, "variable_not_resolved", warnings=tuple(warnings)
            )
        except MembershipTooBroadError as exc:
            return _scope_too_broad_region(
                state.variable_text, state.inp.identity, str(exc), warnings=tuple(warnings)
            )
        if not served.authority.settled:
            warnings.append(membership_unverified_warning())
        state.shape_draft = served.value
        state.family_settled = served.authority.settled
        state.walked = served.walked
        state.resolved_arcs = {**(served.value.sv_arc_facts or {}), **state.resolved_arcs}

        # Merge the family sample into slot taxonomy. A bound slot's own values stay in its
        # menu whether or not the sample includes them.
        if sample is not None:
            taxonomy = dict(state.shape_draft.slot_taxonomy or {})
            for slot_key in state.shape_draft.slot_keys:
                prop, key = slot_key.property_dcid, f"{slot_key.axis}:{slot_key.property_dcid}"
                if prop in unconfirmed_axes:
                    if values := _axis_values(prop, sample.arcs.values()):
                        taxonomy[key] = values
                elif prop in bound_axes:
                    values = _bound_axis_values(prop, sample, query)
                    own = [value for value in taxonomy.get(key, []) if value not in values]
                    taxonomy[key] = own + values
            state.shape_draft = dataclasses.replace(
                state.shape_draft, slot_taxonomy=taxonomy, family_sample=sample
            )

        return None
    finally:
        state.timing["shape"] = now_ms() - t0
