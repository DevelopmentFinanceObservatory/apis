"""Merge grounded regions that share a shape.

The merge itself does not make any LLM read. The caller injects the two graph readers a merge can
need: `set_ref_for` names a merged value set, and `facet_options_for` judges the merged spec's
facet options over its merged `FacetProbe`. A merged answer's preview reads its merged
identity, a composite's components, the merged read plan where the merge rebuilds it, or else
one resubmit, through the request clients the caller passes (`preview_reads`): a streamed
merge launches it as a trailing task, and a buffered one reads it in the calling thread
(`_with_merged_preview`).
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from typing import TYPE_CHECKING

from dfo_apis.search.families.values.measure_election import (
    OptionServedFact,
)
from dfo_apis.search.families.values.measure_families import (
    MeasurePartition,
    OpenAxisFact,
)
from dfo_apis.search.models.parts.warning_codes import (
    DEFLATOR_PROJECTED,
    ELECTED_SHAPE_NO_DATA,
    STATED_CHOICE_NOT_APPLIED,
    UN_SYSTEM_UNAVAILABLE,
)
from dfo_apis.search.models.spec.coverage import (
    YearsWithData,
)
from dfo_apis.search.models.spec.spec_id import identity_spec_id
from dfo_apis.search.models.terms.grammar import (
    TimeWindow,
)
from dfo_apis.search.reading.model_reads.extracted import DateRequest
from dfo_apis.search.resolve.facets.un_system import member_labels
from dfo_apis.search.resolve.grounding.observations.dispatch import (
    PreviewRead,
    _attach_observations,
)
from dfo_apis.search.resolve.options.coverage import (
    measure_served_counter,
    merged_served_filter,
)
from dfo_apis.search.resolve.parts.merged_parts import (
    FacetOptionsReader,
    ScopeReader,
    _binds_composite,
    _bound_facet_axes,
    _build_merged_slots,
    _check_merge_gates,
    _identity_entity_bucket_diff,
    _merge_facet_options,
    _merge_resolved_facets,
    _merge_shape,
    _merge_slot_flags,
    _merge_stat_vars,
    _merged_walked,
    _merged_window,
    _MergedCounts,
    _read_members,
    _RefuseMerge,
    _resolve_diff_key,
    _slot_key_t,
    _union_entities,
    _union_equivalent_readings,
    _union_identity_entities,
    _union_open_axis_facts,
    _union_query_qualifiers,
    _union_role_axis_facts,
    _union_slot_options,
    _union_sources,
    fold_key,
)
from dfo_apis.search.resolve.places.wholes.whole_totals import (
    official_donors_facts,
    whole_total_unpublished_facts,
)
from dfo_apis.search.resolve.records.envelope import now_ms
from dfo_apis.search.resolve.records.facet_probe import FacetProbe
from dfo_apis.search.resolve.records.spec.spec_build import (
    answer_identity,
    build_spec,
)
from dfo_apis.search.resolve.records.spec.spec_parts import (
    RoleAxisFactInput,
    spec_named_groups,
)
from dfo_apis.search.retrieval.materialise.merged_plan import merged_read_plan
from dfo_apis.search.retrieval.plans.coverage import answer_coverage, answer_headline
from dfo_apis.search.retrieval.plans.held_back import merged_held_back
from dfo_apis.search.retrieval.plans.read_plan import opted_in
from dfo_apis.search.retrieval.units.conversion import with_unit_conversion
from dfo_apis.search.runtime.degraded_reads import recording_degraded_reads
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.platform.runtime.request_deadline import bounded_deadline, request_deadline

if TYPE_CHECKING:
    from dfo_apis.search.families.series.member_facts import MemberFacts
    from dfo_apis.search.models.parts.envelope import (
        Warning,
    )
    from dfo_apis.search.models.spec.observations import (
        SpecObservations,
    )
    from dfo_apis.search.models.spec.spec import (
        Spec,
    )
    from dfo_apis.search.models.terms.grammar import (
        GraphRef,
        RequestedWindow,
    )
    from dfo_apis.search.models.terms.identity import (
        BaseIdentity,
    )
    from dfo_apis.search.resolve.answer.composite_answer import (
        ComponentReads,
        CompositeRelaunch,
        IdentityPreview,
        PlanPreview,
    )
    from dfo_apis.search.resolve.options.coverage import RoleServedFilter
    from dfo_apis.search.resolve.records.result import RegionResult
    from dfo_apis.search.retrieval.plans.plan_kinds import ReadPlan
    from dfo_apis.search.scope.composite import CompositeMint


def collapse_same_shape(
    definite: list[RegionResult],
    *,
    set_ref_for: Callable[[list[str]], GraphRef | None] | None = None,
    facet_options_for: FacetOptionsReader | None = None,
    scope_for: ScopeReader | None = None,
    preview_reads: ComponentReads | None = None,
) -> tuple[list[RegionResult], list[tuple[str | None, int]]]:
    """Merge definite regions with the same fold key (`fold_key`) when their identities
    align.

    A multi-member group must share its window, scope, identity facets,
    ``unit_lexicon_version``, ``declaration_version``, and request-bound facet
    values. Unbound resolved facets may vary.
    Slot comparison treats an absent slot like ``BindingUnbound``.

    The group merges in either case:
    - No binding differs and at least one unbound slot appears in only some
      members. Union the slot rosters without adding a ``BindingSet``.
    - Exactly one slot differs, every member binds it to a value or, off the where axis,
      a set (a value reads as a set of one), different sets are disjoint, the union has
      at least two distinct refs, and entity buckets meet the
      dimensionality rule. The refs drop each one nested under another
      (`_simplify_merged_union`), and one ref left binds a value.

    A member answering a dataset_resubmit's posted identity (`RegionResult.posted_identity`)
    refuses a merge that would drop one of its codes under another member's, since a posted
    Spec answers the figure its identity names (`_build_merged_slots`).

    A ``where`` difference may widen one identity-entity bucket. Roster-only
    and other slot merges require identical buckets. Otherwise the merge would
    claim combinations no member resolved. Differing resolved facets merge as
    ``per_series`` when members select different values. Failed gates, exact duplicates, or
    multiple differing slots keep the first region and return the rest as
    ``SAME_SHAPE_MULTISLOT`` residuals.

    Merges rebuild the spec id and slot filters, union slot and entity options, judge
    facet options over the merged spec (`_merge_facet_options`), preserve shared
    identity facets, and set ``earliest_index`` to the group's minimum. A merged region
    states the scope ``scope_for`` builds over the merged identity, none without it, and a
    group whose scope compiles to another identity does not merge (`_collapse_group`). A group
    of composite answers merges into the composite over the merged identity, minted from the
    members' facets (`_merged_composite`), and refuses without ``preview_reads``, the
    request's clients. Where its members preview, a merged region previews the read of its
    merged identity through ``preview_reads`` (`_with_merged_preview`). The merged regions
    whose members embed their previews read theirs together in the calling thread
    (`_read_merged_previews`). Returns
    effective regions and residual ``(variable_text, earliest_index)`` pairs.
    ``variable_text`` may be ``None`` for dataset-resubmit entries.
    """
    if not definite:
        return [], []

    groups: dict[tuple, list[RegionResult]] = {}
    for r in definite:
        groups.setdefault(fold_key(r), []).append(r)

    effective: list[RegionResult] = []
    residual_texts: list[tuple[str | None, int]] = []
    # The merged regions whose members embed their previews, which read theirs here.
    buffered: list[RegionResult] = []
    for group in groups.values():
        group_effective, group_residual = _collapse_group(
            group, set_ref_for, facet_options_for, scope_for, preview_reads
        )
        merged = group_effective[0]
        if merged is not group[0] and any(r.spec.resolved.observations is not None for r in group):
            buffered.append(merged)
        effective.extend(group_effective)
        residual_texts.extend(group_residual)
    if buffered:
        read = dict(zip(map(id, buffered), _read_merged_previews(buffered), strict=True))
        effective = [read.get(id(r), r) for r in effective]
    return effective, residual_texts


def _collapse_group(
    group: list[RegionResult],
    set_ref_for: Callable[[list[str]], GraphRef | None] | None,
    facet_options_for: FacetOptionsReader | None,
    scope_for: ScopeReader | None,
    preview_reads: ComponentReads | None,
) -> tuple[list[RegionResult], list[tuple[str | None, int]]]:
    """Merge one group; keep the first member and residualise the rest on refusal, so each
    member answers its Spec. A group of composite answers, which merges into the
    composite over the merged identity (`_with_merged_preview`), refuses without
    `preview_reads`. The merged region states the scope `scope_for` decides over its
    identity, none without it, and carries that decision (`RegionResult.scope_decision`). It
    carries none of its members' `stated_choice_not_applied` warnings: each part of the group
    states the rows of that scope its own words stated and their warnings
    (`conjoin._merged_part_scope`, `conjoin._merged_stated_warnings`).

    A group whose merged scope compiles to another identity refuses, and the whole group
    answers apart: the members' entries would label the merged answer with a choice it does
    not serve, as bilateral ODA folded with DAC1's total, whose union keeps the total alone
    (`_simplify_merged_union`), would label the total bilateral."""
    if len(group) == 1:
        return [group[0]], []
    try:
        if preview_reads is None and _binds_composite(group[0].spec):
            raise _RefuseMerge
        merged_region = _merge_group(group, set_ref_for, facet_options_for, preview_reads)
        decision = scope_for(merged_region, group) if scope_for is not None else None
        scope = None if decision is None else decision.scope
        if scope is not None and scope.compiled.spec_id != merged_region.spec.spec_id:
            raise _RefuseMerge
    except _RefuseMerge:
        residual = [(r.variable_text, r.earliest_index) for r in group[1:]]
        return [group[0]], residual
    return [dataclasses.replace(merged_region, scope_choices=scope, scope_decision=decision)], []


def _with_merged_held_back(spec: Spec, group: list[RegionResult]) -> Spec:
    """`spec`, the merged answer of `group` with no merged read plan, stating the runs its
    members state (`Coverage.held_back`), merged per kind and source and each served as the
    merged identity's window serves it (`held_back.merged_held_back`). The result combines
    runs across member reads the same way a composite combines its components' runs."""
    stated = [held for region in group for held in region.spec.resolved.coverage.held_back or ()]
    if not stated:
        return spec
    held = merged_held_back(spec.definition.identity.requested_window, stated)
    coverage = spec.resolved.coverage.model_copy(update={"held_back": held})
    return spec.model_copy(
        update={"resolved": spec.resolved.model_copy(update={"coverage": coverage})}
    )


def _merged_counts(
    group: list[RegionResult],
    base_spec: Spec,
    *,
    window: RequestedWindow | None,
    diff_key: tuple[str, str | None] | None,
    reads: ComponentReads | None,
) -> _MergedCounts | None:
    """The read plan a resolve of the merged identity builds, rebuilt in memory from the
    plans of `group`, the members whose codes that identity keeps (`_read_members`), and the
    coverage and headline a single answer states from its plan
    (`coverage.answer_coverage` in the members' `RegionResult.coverage_form`,
    `coverage.answer_headline`), so `build_spec` states the merged answer's download from it
    too. With identical slots, members have one identity. Use the base's plan alone.

    A member's plan narrowed to its twin cluster's currency (`facets.cluster_currency_filter`)
    is narrowed as the merged one is: that narrowing binds the identity's unit to the units it
    keeps (`facets.cluster_currency_binding`), the merge gate requires the same identity
    facet binding for every member, and a resolve of the merged identity keeps a facet by that
    binding, which keeps exactly the facets each member's narrowing kept.

    The plans are read under `window`, the merged answer's (`_merged_window`), whose opt-in
    each states (`read_plan.opted_in`).

    The result is None, and the merged spec states the coverage, excluded runs, unserved
    entities and members, data years and continuation the members state (`_merge_coverage`,
    `_with_merged_held_back`, `_merged_unserved`) and no download, where

    - `reads`, the request's clients, is absent;
    - the merge is a composite, which states its components' download and years
      (`_merged_composite`).
    - a member's plan was narrowed to the units a unit request elected over that member's
      group (`RegionResult.units_elected`), which a resolve of the merged identity elects over
      the merged group.
    - a member has no single plan, or the members state coverage in different forms;
    - `merged_read_plan` cannot rebuild the plan without a read."""
    if (
        reads is None
        or _binds_composite(base_spec)
        or any(region.units_elected for region in group)
    ):
        return None
    forms = {region.coverage_form for region in group}
    if len(forms) != 1 or any(len(region.served_plans) != 1 for region in group):
        return None
    (form,) = forms
    if form is None:
        return None
    read = group if diff_key is not None else group[:1]
    coverage_index = reads.coverage.index
    # Each member's plan includes every excluded kind its request may opt into and states
    # the opt-in its runs settle, so it states the merged window's alike.
    include = (window.include or ()) if isinstance(window, TimeWindow) else ()
    plan = merged_read_plan(
        [opted_in(region.served_plans[0], include) for region in read],
        coverage_index=coverage_index,
    )
    if plan is None:
        return None
    date_request = (
        None
        if window is None
        else DateRequest(window=None, latest=True)
        if window == "latest"
        else DateRequest(window=window, latest=False)
    )
    return _MergedCounts(
        plan=plan,
        coverage=answer_coverage(plan, form),
        headline=answer_headline(plan, coverage_index, date_request=date_request),
        coverage_index=coverage_index,
    )


def _merged_preview_read(group: list[RegionResult], plan: ReadPlan) -> PreviewRead | None:
    """What a read of the merged answer's read plan `plan` (`_merged_counts`) previews, built
    from what each member of `group` previews (`RegionResult.preview_read`): the members'
    statistical variables and member facts unioned, and their entities unioned by role, each in group
    order. The preview reads the variables `plan` serves from that union
    (`fetch._build_observations`). The facet filter, the places a scope-defaulted bulk read
    names, the request-form unit and the elected unit selections apply to the whole merged
    identity, so the members must agree on each. The result is None where a member has no
    preview read, the members name different roles, or they disagree on any of those four."""
    reads = [region.preview_read for region in group]
    if any(read is None for read in reads):
        return None
    first, *rest = (read for read in reads if read is not None)
    if any(
        set(read.obs_entities) != set(first.obs_entities)
        or read.facet_filter != first.facet_filter
        or read.bulk_places != first.bulk_places
        or read.unit_request != first.unit_request
        or read.elected != first.elected
        for read in rest
    ):
        return None
    every = (first, *rest)
    member_facts = {
        dcid: facts for read in every for dcid, facts in (read.member_facts or {}).items()
    }
    return PreviewRead(
        sv_dcids=tuple(dict.fromkeys(sv for read in every for sv in read.sv_dcids)),
        obs_entities={
            role: list(dict.fromkeys(dcid for read in every for dcid in read.obs_entities[role]))
            for role in first.obs_entities
        },
        plan=plan,
        facet_filter=first.facet_filter,
        bulk_places=first.bulk_places,
        member_facts=member_facts or None,
        unit_request=first.unit_request,
        elected=first.elected,
        years=None,
    )


def _merge_coverage(group: list[RegionResult], base_spec: Spec):
    """Downgrade exact coverage because its count covers only the base member, for a merge
    whose plan `_merged_counts` does not rebuild.

    Preserve positive ``has_data`` from any member. This pure merge cannot
    recount observations over the union.
    """
    from dfo_apis.search.models.spec.coverage import CoverageBare, CoverageBreadth

    base_cov = base_spec.resolved.coverage
    if base_cov.kind != "exact":
        return base_cov
    merged_has_data = any(r.spec.resolved.coverage.has_data for r in group)
    if base_cov.dimensions:
        return CoverageBreadth(
            has_data=merged_has_data, dimensions=base_cov.dimensions, window=base_cov.window
        )
    return CoverageBare(has_data=merged_has_data, window=base_cov.window)


def _merge_slot_filter_properties(
    group: list[RegionResult],
) -> tuple[frozenset[str], frozenset[str], frozenset[str], frozenset[str]]:
    """Union slot-filter properties by provenance across the group: the text-recognised,
    the grouped, the measure-elected and the defaulted.

    Query-recognised properties outrank measure elections, which outrank
    defaults. Subtraction keeps each property in one set, as ``build_spec``
    requires. A property every member that names it binds by a sector concept's declared
    grouping is grouped on the merge, and text-recognised too, as ``build_spec`` requires.
    A slot filter states one provenance, so a property one member grouped and another
    named by its code ("health and education") is only text-recognised, which applies to
    every value it binds.
    """
    grouped_somewhere = frozenset(
        sf.key.property.ref
        for r in group
        for sf in r.spec.resolved.trace.slot_filters
        if sf.provenance == "declared_grouping" and sf.key.property is not None
    )
    named_somewhere = frozenset(
        sf.key.property.ref
        for r in group
        for sf in r.spec.resolved.trace.slot_filters
        if sf.provenance == "text_recognized" and sf.key.property is not None
    )
    grouped = grouped_somewhere - named_somewhere
    text_recognized = grouped_somewhere | named_somewhere
    measure_elected = (
        frozenset(
            sf.key.property.ref
            for r in group
            for sf in r.spec.resolved.trace.slot_filters
            if sf.provenance == "measure_elected" and sf.key.property is not None
        )
        - text_recognized
    )
    defaulted = (
        frozenset(
            sf.key.property.ref
            for r in group
            for sf in r.spec.resolved.trace.slot_filters
            if sf.provenance == "declared_default" and sf.key.property is not None
        )
        - text_recognized
        - measure_elected
    )
    return text_recognized, grouped, measure_elected, defaulted


def _merge_measure_partition(
    group: list[RegionResult],
) -> tuple[MeasurePartition | None, tuple[MeasurePartition, ...]]:
    """Keep the partition only when every member agrees on its values.

    ``build_spec`` re-mints siblings against the merged identity.
    """
    partition_values = {
        r.measure_partition.values if r.measure_partition is not None else None for r in group
    }
    if len(partition_values) == 1 and group[0].measure_partition is not None:
        return group[0].measure_partition, group[0].measure_siblings
    return None, ()


def _dedupe_merged_warnings(warnings: Sequence[Warning]) -> tuple[Warning, ...]:
    """Keep one warning per (code, severity, message, spec_id), in first-seen key order.

    Members' ``elected_shape_no_data`` warnings share a key but name their readings,
    so the kept warning's ``no_data`` and ``elected`` become the first-seen unions.
    """
    merged: dict[tuple[str, str, str, str | None], Warning] = {}
    for w in warnings:
        key = (w.code, w.severity, w.message, w.spec_id)
        kept = merged.get(key)
        if kept is None or w.code != ELECTED_SHAPE_NO_DATA:
            merged[key] = w
            continue
        merged[key] = kept.model_copy(
            update={
                "params": {
                    name: list(dict.fromkeys([*_labels(kept, name), *_labels(w, name)]))
                    for name in ("no_data", "elected")
                }
            }
        )
    return tuple(merged.values())


def _labels(warning: Warning, name: str) -> list[str]:
    """The shape labels an ``elected_shape_no_data`` warning lists under ``name``."""
    value = (warning.params or {}).get(name)
    return value if isinstance(value, list) else []


def _finalize_merged_region(
    group: list[RegionResult],
    merged_spec: Spec,
    *,
    preview_reads: ComponentReads | None,
    preview_read: PreviewRead | None,
    facet_probe: FacetProbe | None,
    facet_warning: Warning | None,
    measure_partition: MeasurePartition | None,
    measure_siblings: tuple[MeasurePartition, ...],
    open_axis_facts: tuple[OpenAxisFact, ...],
    option_axis_facts: tuple[OptionServedFact, ...],
    role_axis_facts: Sequence[RoleAxisFactInput],
    served_filter: RoleServedFilter | None,
    served_members: tuple[MemberFacts, ...],
    served_plans: tuple[ReadPlan, ...],
    composite: CompositeMint | None = None,
) -> RegionResult:
    """Assemble the merged region and preserve group-wide trace data.

    Copy the agreed lexicon and declaration versions from the base spec.
    Clear pending option tasks so enrichment can relaunch them for the new
    spec id, and retain place-option relaunch state. Remap group warnings to the merged spec
    id so they remain attached to their result, and add the facet-options read's warning.
    A member's `stated_choice_not_applied` warning is dropped. Each part of the group states
    its own from the merged scope (`conjoin._merged_stated_warnings`), so each has its
    `dropped_entries` row there.
    The merged region is one answer, so a warning several members raise appears once. Its
    preview is a read of the merged identity, of `preview_read` where the merge rebuilt its
    read plan (`_with_merged_preview`). `composite` is the composite `merged_spec` was
    minted as (`_merged_composite`), None where the merge minted none.
    """
    base_resolved = group[0].spec.resolved
    merged_spec = merged_spec.model_copy(
        update={
            "resolved": merged_spec.resolved.stating_unit_lexicon_version(
                base_resolved.unit_lexicon_version
            ).stating_declaration_version(base_resolved.declaration_version)
        }
    )

    group_spec_ids = {r.spec.spec_id for r in group}
    remapped = (
        w.model_copy(update={"spec_id": merged_spec.spec_id}) if w.spec_id in group_spec_ids else w
        for r in group
        for w in r.warnings
        if not (w.code == STATED_CHOICE_NOT_APPLIED and w.spec_id in group_spec_ids)
    )
    facet_warnings = (facet_warning,) if facet_warning is not None else ()
    # The merged answer is one part whose `asked` records every member's question, so a
    # side or whole population any member named reads as named, with the parties every
    # member's text named, and its unpublished
    # wholes are read against the merged Spec, as a rebuilt part reads them
    # (`asked.restored_question`).
    whole_named = {
        text: tuple(dict.fromkeys(party for r in group for party in r.whole_named.get(text, ())))
        for text in dict.fromkeys(text for r in group for text in r.whole_named)
    }
    withheld = frozenset(
        donor for r in group for donor in r.withheld_donors.get(r.spec.spec_id, ())
    )
    unpublished = [
        *whole_total_unpublished_facts(merged_spec, whole_named),
        *official_donors_facts(merged_spec, withheld=withheld, whole_named=whole_named),
    ]
    merged = dataclasses.replace(
        group[0],
        variable_text=" and ".join(r.variable_text for r in group if r.variable_text),
        specs=(merged_spec,),
        warnings=_dedupe_merged_warnings((*remapped, *facet_warnings)),
        timing_by_step=dict(group[0].timing_by_step),
        earliest_index=min(r.earliest_index for r in group),
        slot_options_task=None,
        place_options_task=None,
        facet_probe=facet_probe,
        # Any member may admit a phrase that suppresses a request-wide warning.
        admitted_qualifier_phrases=frozenset(
            p for r in group for p in r.admitted_qualifier_phrases
        ),
        every_member_axes=frozenset(axis for r in group for axis in r.every_member_axes),
        entity_refs=_merged_entity_refs(group),
        whole_named=whole_named,
        unpublished_whole_facts=({merged_spec.spec_id: tuple(unpublished)} if unpublished else {}),
        withheld_donors={merged_spec.spec_id: withheld} if withheld else {},
        # The merged answer states every member's notes, so its `asked` records each word.
        noted_words=tuple(dict.fromkeys(word for r in group for word in r.noted_words)),
        noted_warnings=_dedupe_merged_warnings([w for r in group for w in r.noted_warnings]),
        # A fact survives with its warning, so every member's facts retain.
        departure_facts={key: fact for r in group for key, fact in r.departure_facts.items()},
        measure_partition=measure_partition,
        measure_siblings=measure_siblings,
        open_axis_facts=open_axis_facts,
        option_axis_facts=option_axis_facts,
        role_axis_facts=tuple(role_axis_facts),
        served_filter=served_filter,
        served_members=served_members,
        served_plans=served_plans,
    )
    return _with_merged_preview(
        merged, group, reads=preview_reads, preview_read=preview_read, composite=composite
    )


def _merged_entity_refs(group: Sequence[RegionResult]) -> dict[str, tuple[str, ...]]:
    """The places each entity text of any member of `group` binds
    (`RegionResult.entity_refs`), a text two members share binding the places of both."""
    refs: dict[str, dict[str, None]] = {}
    for region in group:
        for text, dcids in region.entity_refs.items():
            refs.setdefault(text, {}).update(dict.fromkeys(dcids))
    return {text: tuple(dcids) for text, dcids in refs.items()}


def _with_merged_preview(
    merged: RegionResult,
    group: list[RegionResult],
    *,
    reads: ComponentReads | None,
    preview_read: PreviewRead | None,
    composite: CompositeMint | None = None,
) -> RegionResult:
    """`merged`, the region `group` merged into, with the relaunch that previews it when the
    members preview. The shared composite binding (`_binds_composite`) chooses the relaunch.
    A group of composite answers
    merges into the composite over the merged identity, minted as `composite`
    (`_merged_composite`), whose `CompositeRelaunch` reads the components it serves to the
    later of the deadline of `reads` and the latest any member's reads ran to
    (`RegionResult.reads_deadline`), and whose `role_scope_defaulted` warnings count the
    composite's parties (`CompositeMint.role_scope_warnings`). Its trailing slot and place
    options read the one table the merge resolved, so it includes none. With `preview_read`,
    what a read of the merged read plan the merge rebuilt previews
    (`_merged_preview_read`), any other merge reads that, as one answer reads its preview,
    and states it as its `preview_read` (`composite_answer.PlanPreview`), so its preview and
    its download come from one plan. Without it, it previews by one resubmit of its identity
    (`composite_answer.IdentityPreview`). Each reads through `reads`, the request's clients.
    Replace member preview warnings with the merged preview's warnings.
    Where the members do not preview, the merged region reads no preview.

    Where the members stream their previews, `enrichment._reconcile_after_collapse` launches
    the relaunch and cancels the members' tasks. Where they embed them,
    `collapse_same_shape` reads it (`_read_merged_previews`).

    Raises `ValueError` when the members are composite answers or preview and `reads` is
    None: every door that combines previewing regions passes its clients, and
    `_collapse_group` refuses a composite group without them."""
    streamed = any(r.observations_relaunch is not None for r in group)
    embedded = any(r.spec.resolved.observations is not None for r in group)
    previews = streamed or embedded
    binds = _binds_composite(group[0].spec)
    unread = dataclasses.replace(
        merged, observations_task=None, observations_relaunch=None, preview_read=None
    )
    if not previews and not binds:
        return unread
    if reads is None:
        raise ValueError(
            "a merge of composite or previewing regions needs the request's preview reads"
        )
    # composite_answer reads through resubmit, which imports conjoin, which imports this module.
    from dfo_apis.search.resolve.answer.composite_answer import (
        PREVIEW_WARNING_CODES,
        CompositeRelaunch,
        IdentityPreview,
        PlanPreview,
    )

    # The codes only a preview read raises, without `un_system_unavailable`, which a member's
    # resolve can raise too.
    member_codes = (PREVIEW_WARNING_CODES - {UN_SYSTEM_UNAVAILABLE}) | {DEFLATOR_PROJECTED}
    warnings = tuple(w for w in merged.warnings if w.code not in member_codes)
    unread = dataclasses.replace(unread, warnings=warnings)
    if not binds and preview_read is not None:
        return dataclasses.replace(
            unread,
            preview_read=preview_read,
            observations_relaunch=PlanPreview(
                preview=preview_read,
                reads=reads,
                variable_labels=member_labels((merged.spec,)),
            ),
        )
    if not binds:
        return dataclasses.replace(
            unread, observations_relaunch=IdentityPreview(spec=merged.spec, reads=reads)
        )
    deadlines = [
        deadline
        for deadline in (reads.deadline, *(r.reads_deadline for r in group))
        if deadline is not None
    ]
    if deadlines:
        reads = dataclasses.replace(reads, deadline=max(deadlines))
    if composite is not None:
        warnings = composite.role_scope_warnings(warnings, merged.spec)
    relaunch = CompositeRelaunch(
        spec=merged.spec, reads=reads, served=None if composite is None else composite.served
    )
    return dataclasses.replace(
        unread,
        warnings=warnings,
        slot_options_relaunch=None,
        place_options_relaunch=None,
        observations_relaunch=relaunch if previews else None,
    )


_COMBINE_TAIL_S = 0.25
"""How long before the deadline of the reads' clients (`ComponentReads.deadline`, the bound
the door awaits the combine under) the merged reads end, leaving the combine time to embed
them and build the response in memory."""


def _read_merged_previews(pending: Sequence[RegionResult]) -> list[RegionResult]:
    """Each of `pending`, merged regions whose members embedded their previews, embedding the
    preview its relaunch reads (`_with_merged_preview`), as one answer's buffered preview is
    (`dispatch._attach_observations`), with its relaunch dropped.

    The reads run together on an event loop in the calling thread, a worker
    thread off the request's loop (`combine_regions`), without taking a permit from the request
    semaphore, which belongs to the request's loop. The loop's tasks copy the thread's
    context, so the request deadline, the catalogue and the bound below reach every read.
    A merged preview is its answer's preview, a full observation read, so like a single
    answer's buffered preview it reads to the deadline without using the fail-open budget: the
    latest read deadline (`ComponentReads.deadline`) less `_COMBINE_TAIL_S`,
    so the reads end before the door's bound on the combine. A read still running at that
    bound is cut: it previews its omission (`cut_merged_preview`) and notes a degraded
    read, as does a read that swallowed one, so no cache stores its region. Abandoned
    worker threads run on, and the loop does not wait for them. The reads are timed as the
    `merged_preview` step. A code fault in a read propagates."""
    from dfo_apis.search.resolve.answer.composite_answer import (
        CompositeRelaunch,
        IdentityPreview,
        PlanPreview,
        cut_merged_preview,
    )

    started = now_ms()
    relaunches: list[CompositeRelaunch | IdentityPreview | PlanPreview] = []
    for region in pending:
        relaunch = region.observations_relaunch
        assert isinstance(relaunch, CompositeRelaunch | IdentityPreview | PlanPreview)
        relaunches.append(relaunch)
    # A composite's reads run to its latest member's (`_with_merged_preview`), which may pass
    # the deadline in the request's client configuration.
    deadlines = [r.reads.deadline for r in relaunches if r.reads.deadline is not None]
    bound = bounded_deadline(max(deadlines) - _COMBINE_TAIL_S if deadlines else None)
    with request_deadline(bound) if bound is not None else nullcontext():
        bounded = [
            dataclasses.replace(relaunch, reads=dataclasses.replace(relaunch.reads, deadline=bound))
            for relaunch in relaunches
        ]
        outcomes = _run_together(bounded, deadline=bound)
    elapsed = now_ms() - started
    read: list[RegionResult] = []
    for region, outcome in zip(pending, outcomes, strict=True):
        if outcome is None:
            observations, raised = cut_merged_preview()
            degraded = True
        else:
            observations, raised, degraded = outcome
        spec = region.spec
        warnings = list(region.warnings)
        keyed = (w.model_copy(update={"spec_id": spec.spec_id}) for w in raised)
        warnings.extend(w for w in keyed if w not in warnings)
        spec = _attach_observations(spec, (observations, None), warnings)
        read.append(
            dataclasses.replace(
                region,
                specs=(spec,),
                warnings=tuple(warnings),
                degraded=region.degraded or degraded,
                observations_relaunch=None,
                timing_by_step={**region.timing_by_step, "merged_preview": elapsed},
            )
        )
    return read


type _MergedRead = tuple[SpecObservations, tuple[Warning, ...], bool]


def _run_together(
    relaunches: Sequence[CompositeRelaunch | IdentityPreview | PlanPreview],
    *,
    deadline: float | None,
) -> list[_MergedRead | None]:
    """Each of `relaunches` read (`read`), with whether it swallowed a read, all together on
    a new event loop run in the calling thread until `deadline` (to the end with none), and
    None for a read still running then, which is cancelled. The loop is closed without
    waiting for the worker threads its reads started, so a stalled thread has nothing past
    `deadline`."""

    async def one(relaunch: CompositeRelaunch | IdentityPreview | PlanPreview) -> _MergedRead:
        with recording_degraded_reads() as lost:
            observations, raised = await relaunch.read(semaphore=None)
        return observations, raised, lost.degraded

    async def every() -> list[_MergedRead | None]:
        tasks = [asyncio.ensure_future(one(relaunch)) for relaunch in relaunches]
        timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
        _done, running = await asyncio.wait(tasks, timeout=timeout)
        for task in running:
            task.cancel()
        await asyncio.gather(*running, return_exceptions=True)
        return [None if task in running else task.result() for task in tasks]

    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(every())
    finally:
        # Shuts the loop's default executor down without joining its threads.
        loop.close()


def _merged_unserved(group: list[RegionResult], merged_spec: Spec) -> tuple[tuple[str, str], ...]:
    """The merged Spec's `unserved_entities`: the `(role, dcid)` pairs some member's read
    plan serves no point at (`ResolvedSpec.unserved_entities`) and no member serves, in the
    merged Spec's entity order. A member serves its listed role entities except those it
    lists as unserved. A place served by any member on a role is served by the merge."""
    unserved = {pair for region in group for pair in region.spec.resolved.unserved_entities}
    served = {
        (entity.role, entity.ref)
        for region in group
        for entity in region.spec.resolved.entities
        if (entity.role, entity.ref) not in region.spec.resolved.unserved_entities
    }
    return tuple(
        (entity.role, entity.ref)
        for entity in merged_spec.resolved.entities
        if (entity.role, entity.ref) in unserved - served
    )


def _merged_unserved_members(group: list[RegionResult]) -> tuple[GraphRef, ...]:
    """The merged Spec's `unserved_members`: refs from `ResolvedSpec.unserved_members`
    that no answer in the group serves, in group order, once each."""
    served = {
        member.ref.ref
        for region in group
        for member in region.spec.resolved.members
        if member.ref.ref not in {ref.ref for ref in region.spec.resolved.unserved_members}
    }
    named: dict[str, GraphRef] = {}
    for region in group:
        for ref in region.spec.resolved.unserved_members:
            if ref.ref not in served:
                named.setdefault(ref.ref, ref)
    return tuple(named.values())


def _merged_data_years(group: list[RegionResult]) -> tuple[int, int] | None:
    """The merged Spec's `data_years`: the earliest first and latest last year over the
    members' spans (`ResolvedSpec.data_years`), or `None` if none states a span."""
    spans = [years for region in group if (years := region.spec.resolved.data_years)]
    if not spans:
        return None
    return min(first for first, _last in spans), max(last for _first, last in spans)


def _merged_years_with_data(group: list[RegionResult]) -> YearsWithData | None:
    """The merged Spec's `years_with_data`: the union of the years the members state, with
    the gaps recomputed over the union, `None` when any member states none (a member's
    absent years may hold data its siblings lack). The union's gaps are unknown when any
    member's are."""
    stated = [region.spec.resolved.years_with_data for region in group]
    if any(years is None for years in stated):
        return None
    held: set[int] = set()
    known = True
    for years in stated:
        assert years is not None
        known = known and years.gaps_known
        held |= set(range(years.start_year, years.end_year + 1)) - set(years.gap_years or ())
    start, end = min(held), max(held)
    if not known:
        return YearsWithData(start_year=start, end_year=end, gaps_known=False)
    gaps = [year for year in range(start, end + 1) if year not in held]
    return YearsWithData(start_year=start, end_year=end, gap_years=gaps or None)


def _merged_composite(
    identity: BaseIdentity, member: Spec, *, reads: ComponentReads | None
) -> CompositeMint:
    """The composite a merge of composite answers mints its Spec as
    (`spec_build.build_spec(composite=)`): `identity`, the merged table identity, binding
    `member`'s facets, the composite provenance among them, which the merge gate has every
    member to, with the components it serves read through `reads`, the request's clients
    (`composite_answer.composite_served`). The merge rebuilds its Spec from its members'
    slots, which bind no composite, so the identity it mints is the table identity over
    every member's entities. Each member was read within the composite's population, so
    the mint reads none.

    Raises `ValueError` where `reads` is None: `_collapse_group` refuses a composite group
    without them."""
    if reads is None:
        raise ValueError("a merge of composite answers needs the request's preview reads")
    # composite_answer reads through resubmit, which imports conjoin, which imports this module.
    from dfo_apis.search.resolve.answer.composite_answer import composite_served
    from dfo_apis.search.scope.composite import CompositeMint
    from dfo_apis.search.scope.tables import ScopeFacts

    composite = identity.model_copy(update={"facets": member.definition.identity.facets})
    return CompositeMint(
        identity=composite,
        spec_id=identity_spec_id(composite),
        served=tuple(composite_served(composite, reads=reads)),
        facts=ScopeFacts(index=get_index(), coverage=reads.coverage),
        catalogue=reads.catalogue,
    )


def _merge_group(
    group: list[RegionResult],
    set_ref_for: Callable[[list[str]], GraphRef | None] | None,
    facet_options_for: FacetOptionsReader | None,
    preview_reads: ComponentReads | None,
) -> RegionResult:
    """Merge a group of at least two regions or raise ``_RefuseMerge``."""
    base_spec = group[0].spec
    _check_merge_gates(group, base_spec)

    base_slots = {_slot_key_t(s): s for s in base_spec.resolved.slots}
    diff_key = _resolve_diff_key(group, base_slots)

    # Identity slots omit where, so entity differences need a separate gate.
    # Only a where merge may widen one entity bucket. Other merges require none.
    diff_buckets = _identity_entity_bucket_diff(group)
    is_where = diff_key is not None and diff_key[0] == "where"
    merge_allowed = len(diff_buckets) <= 1 if is_where else len(diff_buckets) == 0
    if not merge_allowed:
        raise _RefuseMerge

    merged_slots = _build_merged_slots(group, base_spec, base_slots, diff_key, set_ref_for)
    merged_slot_options, option_axis_facts = _union_slot_options(group, merged_slots)
    all_stat_vars, stat_vars_member_count, stat_vars_member_count_exact = _merge_stat_vars(
        group, is_where, diff_key
    )
    merged_shape = _merge_shape(group, base_spec, is_where)
    inapplicable_slots, unresolved_slots = _merge_slot_flags(group, merged_slots)
    read_members = _read_members(group, merged_slots, diff_key)
    # The members share the years they ask for and opt in to the kinds any of them does.
    requested_window = _merged_window(group)
    counted = (
        None
        if read_members is None
        else _merged_counts(
            read_members,
            base_spec,
            window=requested_window,
            diff_key=diff_key,
            reads=preview_reads,
        )
    )
    text_recognized, grouped, measure_elected, defaulted = _merge_slot_filter_properties(group)
    measure_partition, measure_siblings = _merge_measure_partition(group)
    open_axis_facts = _union_open_axis_facts(group)
    role_axis_facts, entity_options = _union_role_axis_facts(group)
    bound_facet_axes = _bound_facet_axes(group)
    served_filter = merged_served_filter([r.served_filter for r in group])
    served_members = tuple(member for r in group for member in r.served_members)
    served_plans = tuple(plan for r in group for plan in r.served_plans)

    entities = _union_entities(group)
    # Identity slots omit where. Its entity buckets define the merged identity.
    # Use each member's hashed buckets, not its displayed entity projection.
    identity_entities = _union_identity_entities(group)
    # The merge gate requires all members to use the base's open roles.
    open_roles = base_spec.definition.identity.open_roles or ()
    # Shared identity facets pass through. build_spec derives provenance from merged slots.
    facet_bindings = base_spec.definition.identity.facets
    facets = _merge_resolved_facets(group, bound_facet_axes)
    resolved_sources = _union_sources(group)
    plan = counted.plan if counted is not None else None
    # A member's group survives on a role the merge leaves unchanged.
    named_groups = [named for region in group for named in spec_named_groups(region.spec)]
    answer = answer_identity(
        merged_shape,
        merged_slots,
        all_stat_vars,
        entities,
        identity_entities=identity_entities,
        open_roles=open_roles,
        requested_window=requested_window,
        facet_bindings=facet_bindings,
        facets=facets,
        resolved_sources=resolved_sources,
        plan=plan,
        pin_scope=None,
        named_groups=named_groups,
    )
    composite = (
        _merged_composite(answer.identity, base_spec, reads=preview_reads)
        if _binds_composite(base_spec)
        else None
    )
    headline = counted.headline if counted is not None else None
    if composite is not None and headline is None:
        # The composite's headline names the request's window, which the gate has every
        # member to.
        headline = base_spec.resolved.headline

    merged_spec = build_spec(
        composite=composite,
        answer=answer,
        shape=merged_shape,
        slots=merged_slots,
        stat_vars=all_stat_vars,
        stat_vars_member_count=stat_vars_member_count,
        stat_vars_member_count_exact=stat_vars_member_count_exact,
        walked=_merged_walked(group),
        entities=entities,
        identity_entities=identity_entities,
        open_roles=open_roles,
        requested_window=requested_window,
        coverage=counted.coverage if counted is not None else _merge_coverage(group, base_spec),
        headline=headline,
        plan=plan,
        coverage_index=counted.coverage_index if counted is not None else None,
        resolved_sources=resolved_sources,
        slot_options=merged_slot_options,
        entity_options=entity_options,
        scope=base_spec.resolved.scope,
        inapplicable_slots=inapplicable_slots,
        unresolved_slots=unresolved_slots,
        facet_bindings=facet_bindings,
        facets=facets,
        facet_options=[],
        equivalent_readings=_union_equivalent_readings(group),
        text_recognized_properties=text_recognized,
        grouped_properties=grouped,
        query_qualifiers=_union_query_qualifiers(group),
        # Every member comes from one leg, which applied one default reading.
        default_reading=base_spec.resolved.trace.default_reading,
        measure_elected_properties=measure_elected,
        defaulted_properties=defaulted,
        measure_partition=measure_partition,
        measure_siblings=measure_siblings,
        open_axis_facts=open_axis_facts,
        role_axis_facts=role_axis_facts,
        named_groups=named_groups,
        # The merged identity's alternatives read every member's entities.
        measure_served_rows=measure_served_counter(served_filter),
    )
    merged_spec = with_unit_conversion(merged_spec, members=served_members, plans=served_plans)
    if counted is None:
        # With no merged plan, `build_spec` states none of these, so they come from the
        # members. A rebuilt plan states them as its download counts them. A composite
        # states the years its components serve.
        resolved = (
            merged_spec.resolved.stating_unserved(_merged_unserved(group, merged_spec))
            .stating_unserved_members(_merged_unserved_members(group))
            .stating_continued(any(region.spec.resolved.continued for region in group))
        )
        if composite is None:
            resolved = resolved.stating_data_years(_merged_data_years(group)).model_copy(
                update={"years_with_data": _merged_years_with_data(group)}
            )
        merged_spec = _with_merged_held_back(
            merged_spec.model_copy(update={"resolved": resolved}), group
        )

    merged_spec, merged_probe, facet_warning = _merge_facet_options(
        group, merged_spec, facet_options_for
    )
    return _finalize_merged_region(
        group,
        merged_spec,
        composite=composite,
        preview_reads=preview_reads,
        preview_read=None if counted is None else _merged_preview_read(group, counted.plan),
        facet_probe=merged_probe,
        facet_warning=facet_warning,
        measure_partition=measure_partition,
        measure_siblings=measure_siblings,
        open_axis_facts=open_axis_facts,
        option_axis_facts=option_axis_facts,
        role_axis_facts=role_axis_facts,
        served_filter=served_filter,
        served_members=served_members,
        served_plans=served_plans,
    )
