"""Reconstruct the resolved group's ShapeDraft from its re-read arc facts."""

from __future__ import annotations

import dataclasses
import heapq
import json
import logging
from collections.abc import Mapping, Sequence

from dfo_apis.search.families.series.facts import (
    FiveTuple,
    group_roles,
    read_constraints,
    read_five_tuple,
)
from dfo_apis.search.families.shape import STANDARD_SHAPE_LABEL, ShapeDraft, shape_draft_from
from dfo_apis.search.families.values.bound_values import (
    elected_role_class_shape,
)
from dfo_apis.search.families.values.measure_election import (
    identity_query,
)
from dfo_apis.search.families.values.walked_members import (
    walked_family_label,
)
from dfo_apis.search.retrieval.graph_reads.derive import (
    index_shape_label,
    member_group_class,
    value_labels_of,
)
from dfo_apis.search.runtime.config import settings
from dfo_apis.search.runtime.errors import (
    EngineInfraError,
    FamilyNotResolvableError,
    MembershipTooBroadError,
    RoleSignatureError,
)
from dfo_data_tools.indexes.binding.catalogue import current_catalogue
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.indexes.code_index.views.members import five_tuple_row_index
from dfo_data_tools.indexes.origin_catalogue.tables.families import FamilyKey
from dfo_data_tools.indexes.statvar_members.logged import logged_five_tuple
from dfo_data_tools.indexes.statvar_members.reverse import five_tuple_reverse_filters
from dfo_data_tools.indexes.statvar_members.role_elections import five_tuple_arcs_match
from dfo_data_tools.materialise.reads.graph import GraphReader
from dfo_data_tools.platform.vocabulary.arc_markers import UNRESOLVED_NODE
from search.engine.envelope import now_ms
from search.engine.region.arcs import declared_props_from_arcs
from search.engine.region.bound_options import counts_bound_options, read_bound_options
from search.engine.region.grounding import _shape_with_taxonomy, membership_unverified_warning
from search.engine.region.promote_results import _no_data_region, _scope_too_broad_region
from search.engine.region.promote_state import _PromoteState
from search.engine.region.result import RegionResult

logger = logging.getLogger(__name__)


def _confirm_axes_against_family(
    axes: Sequence[str],
    arcs_by_dcid: Mapping[str, dict[str, tuple[str, ...]] | None],
    *,
    ft: FiveTuple,
    measurement_qualifiers: frozenset[str | None],
) -> dict[str, list[str]]:
    """Return sampled values for axes declared by exact-family members.

    Reverse-filter results need client confirmation for `populationType`, `statType`,
    `measurementQualifier`, and `measurementDenominator`; `five_tuple_arcs_match` checks them.
    The query fixes `measuredProperty`.
    An axis is confirmed when `constraintProperties` names it, even if its values are
    unresolved. Return resolved values in graph order, excluding `UNRESOLVED_NODE`. Samples
    span the shape family without place scoping and may be incomplete when the subject page
    is truncated."""
    confirmed: dict[str, list[str]] = {}
    for arcs in arcs_by_dcid.values():
        if arcs is None:
            continue
        if not any(
            five_tuple_arcs_match(
                arcs,
                population_type=ft.population_type or None,
                measured_property=None,
                stat_type=ft.stat_type or None,
                measurement_qualifier=measurement_qualifier,
                measurement_denominator=ft.measurement_denominator,
                denominator_unresolved=ft.denominator_unresolved,
            )
            for measurement_qualifier in measurement_qualifiers
        ):
            continue
        constraint_names = arcs.get("constraintProperties", ())
        for axis in axes:
            if axis not in constraint_names:
                continue
            values = confirmed.setdefault(axis, [])
            for value in arcs.get(axis, ()):
                if value != UNRESOLVED_NODE and value not in values:
                    values.append(value)
    return confirmed


def _reads_slot_taxonomy(shape: ShapeDraft) -> bool:
    """Whether grounding builds `shape`'s slot options from its slot taxonomy. A shape the
    code index includes (`slot_taxonomy_index_sourced`) takes level-scoped index menus
    instead, so nothing reads its taxonomy."""
    return not shape.slot_taxonomy_index_sourced


def _listed_family_page(ft: FiveTuple, *, max_results: int) -> tuple[str, ...] | None:
    """The first `max_results` dcids of `ft`'s family read from the code index, in the dcid
    order the graph returns them, or None when the index does not list the five-tuple whole.

    Only a five-tuple with a listed row is whole: the export refuses unless every `StatVar`
    of it is an index row or a listed row (`_verify_listed_five_tuples` in
    `code_index/exchange/export.py`). A five-tuple with index rows alone can have variables
    the index leaves out.

    The rows are those `five_tuple_reverse_filters` selects: a qualifier or denominator `ft`
    lacks is not filtered on, so variables that state one take a place on the page too."""
    index = get_index()
    listed = index.listed_by_five_tuple
    if ft not in listed:
        return None
    rows = five_tuple_row_index(index).rows

    def selected(five_tuple: FiveTuple) -> bool:
        return five_tuple.measured_property == ft.measured_property and all(
            asked is None or asked == held
            for asked, held in (
                (ft.population_type, five_tuple.population_type),
                (ft.stat_type, five_tuple.stat_type),
                (ft.measurement_qualifier, five_tuple.measurement_qualifier),
                (ft.measurement_denominator, five_tuple.measurement_denominator),
            )
        )

    return tuple(
        heapq.nsmallest(
            max_results,
            (
                row.dcid
                for five_tuple in {*rows, *listed}
                if selected(five_tuple)
                for row in (*rows.get(five_tuple, ()), *listed.get(five_tuple, ()))
            ),
        )
    )


def _family_page(state: _PromoteState, graph: GraphReader) -> tuple[str, ...]:
    """The first `resubmit_axis_sample` dcids of the shape's five-tuple family, from the code
    index when it lists the five-tuple whole (`_listed_family_page`) and from one
    `node_subjects` read otherwise. The graph has no page size, so that read returns the
    whole family: on the dev graph 20,069 variables in 16 to 21 s for nominal financial
    flows."""
    max_results = settings().resubmit_axis_sample
    listed = _listed_family_page(state.ft, max_results=max_results)
    if listed is not None:
        return listed
    return graph.node_subjects(
        (state.ft.measured_property or ""),
        property="measuredProperty",
        filters=five_tuple_reverse_filters(
            population_type=(state.ft.population_type or ""),
            stat_type=(state.ft.stat_type or ""),
            measurement_qualifier=state.ft.measurement_qualifier,
            measurement_denominator=state.ft.measurement_denominator,
        ),
        max_results=max_results,
        deadline=state.deadline,
    ).dcids


def _family_axis_sample(state: _PromoteState, axes: Sequence[str]) -> dict[str, list[str]]:
    """Sample the values of `axes` across the shape's five-tuple family with one
    `node_arcs_many` read of its first variables (`_family_page`), returning the confirmed
    non-empty ones (`_confirm_axes_against_family`). The batch read follows `nextToken` and
    EngineGraphClient's batch read does not. A failed read fails the request, so it waits up
    to the request deadline. A missing materialise client raises `EngineInfraError`."""
    if state.materialise_graph is None:
        raise EngineInfraError(
            "materialise graph client not initialised; cannot confirm "
            f"posted identity's {len(axes)} declared axes against "
            "this shape's own five-tuple family"
        )
    logger.info(
        "promote family axis sample %s",
        json.dumps(
            {
                "family_lead": logged_five_tuple(state.ft).measured_property or "",
                "unconfirmed_axes": len(axes),
            },
            separators=(",", ":"),
        ),
    )
    family_arcs = state.materialise_graph.node_arcs_many(
        _family_page(state, state.materialise_graph),
        properties=(
            "constraintProperties",
            "populationType",
            "statType",
            "measurementQualifier",
            "measurementDenominator",
            *axes,
        ),
    )
    confirmed = _confirm_axes_against_family(
        axes,
        family_arcs,
        ft=state.ft,
        measurement_qualifiers=state.family_measurement_qualifiers,
    )
    return {prop: values for prop, values in confirmed.items() if values}


def _phase_build_shape(state: _PromoteState) -> RegionResult | None:
    """Rebuild the ShapeDraft from resolved members' arcs.

    Fold constraints across resolved statistical variables, limited to posted slot properties. Preserve
    every posted key. Axes outside resolved declarations stay unbound. Build the shape with
    observed-union taxonomy. For a shape whose slot taxonomy grounding reads, one the code
    index does not include (`_reads_slot_taxonomy`), those axes receive the values a family
    sample confirms (`_family_axis_sample`). The sample is skipped when `measuredProperty` is
    absent. When the answer counts its options inside a block that counts bound options
    (`bound_options.counting_bound_options`), each bound slot of such a shape also receives
    the values the family includes beside the other bound slots (`read_bound_options`). Role
    sets the election cannot order return `no_data(role_signature_incompatible)`.
    The shape has the family the mint resolves (`elected_role_class_shape`), whose arcs join `resolved_arcs`. A family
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
            held = current_catalogue().held_family(FamilyKey.from_shape(five_tuple, role_bearing))

        # Read slot-property labels from the graph, with the population type's when the
        # index family labels the shape, and with the population type's and the shared
        # values' when a family without a total may read as them.
        label_dcids = constraint_props.copy()
        if state.index_family is not None:
            label_dcids.append(state.ft.population_type or "")
        elif held is not None and held.total_name is None:
            label_dcids.extend(
                dcid
                for dcid in ((state.ft.population_type or ""), *held.shared, *held.shared.values())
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
        pop_type = state.ft.population_type or ""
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
                pop_type_dcid=(state.ft.population_type or ""),
                meas_prop_dcid=(state.ft.measured_property or ""),
                stat_type_dcid=(state.ft.stat_type or ""),
                meas_qual_dcid=state.ft.measurement_qualifier,
                meas_denom_dcid=state.ft.measurement_denominator,
                meas_denom_unresolved=state.ft.denominator_unresolved,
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
        # only such a shape pays for the family sample of its unconfirmed axes.
        axis_taxonomy_additions: dict[str, list[str]] = {}
        if (
            unconfirmed_axes
            and state.ft.measured_property
            and _reads_slot_taxonomy(state.shape_draft)
        ):
            axis_taxonomy_additions = _family_axis_sample(state, unconfirmed_axes)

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

        # Merge family samples for axes absent from the resolved members into slot taxonomy.
        if axis_taxonomy_additions:
            merged_taxonomy = dict(state.shape_draft.slot_taxonomy or {})
            for slot_key in state.shape_draft.slot_keys:
                values = axis_taxonomy_additions.get(slot_key.property_dcid or "")
                if values:
                    merged_taxonomy[f"{slot_key.axis}:{slot_key.property_dcid}"] = values
            state.shape_draft = dataclasses.replace(
                state.shape_draft, slot_taxonomy=merged_taxonomy
            )

        # The resolved members include only the value a slot is bound to. Its other values
        # take further reads, so only an answer that counts its options, inside a block that
        # counts bound options (`counting_bound_options`), asks for them.
        counts_options = counts_bound_options() and (
            state.include_option_coverage or state.stream_slot_options
        )
        bound_axes = [
            identity_slot.property
            for identity_slot in identity_slots
            if identity_slot.binding.state in ("value", "set")
        ]
        if (
            counts_options
            and bound_axes
            and walks is not None
            and state.ft.measured_property
            and _reads_slot_taxonomy(state.shape_draft)
        ):
            offered = read_bound_options(state, query, bound_axes, walks)
            taxonomy = dict(state.shape_draft.slot_taxonomy or {})
            for slot_key in state.shape_draft.slot_keys:
                if found := offered.get(slot_key.property_dcid or ""):
                    key = f"{slot_key.axis}:{slot_key.property_dcid}"
                    resolved = [value for value in taxonomy.get(key, []) if value not in found]
                    taxonomy[key] = [*resolved, *found]
            state.shape_draft = dataclasses.replace(
                state.shape_draft, slot_taxonomy=taxonomy, bound_option_members=offered
            )

        return None
    finally:
        state.timing["shape"] = now_ms() - t0
